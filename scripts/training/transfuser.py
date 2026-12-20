"""One-device TransFuser training, validation and navtest PDMS using the pinned NAVSIM v1.1."""
import argparse
import csv
import hashlib
import json
import lzma
import math
import os
import pickle
import platform
import subprocess
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from safetensors import safe_open
from torch.utils.data import DataLoader, DistributedSampler

import navsim
from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from scripts.selection.protocol import PLAN, validation_subset
from scripts.training.data import CONFIG, ROOT, RawScenes, TokenCache, cache_data, select, write_json


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment(args):
    kit = Path(os.environ["NAVSIM_DEVKIT_ROOT"])
    if Path(navsim.__file__).resolve().parent != kit / "navsim" or not torch.cuda.is_available():
        raise RuntimeError("Expected the NAVSIM v1.1 devkit and one visible PPU. Use run.sh.")
    weights = Path(os.environ["SAE_RESNET34_WEIGHTS"])
    expected = json.loads((ROOT / ".transfer/done/resnet34.a1_in1k-model.safetensors").read_text())
    if fingerprint(weights) != expected["lfs"]["sha256"]:
        raise ValueError("ResNet weights differ from the downloaded manifest")
    env = {"python": sys.executable, "version": platform.python_version(),
           "packages": {p: version(p) for p in ("torch", "torchvision", "timm", "hydra-core",
                         "pytorch-lightning", "numpy", "shapely", "geopandas", "scipy", "pyogrio")},
           "device": torch.cuda.get_device_name(), "resnet_sha256": expected["lfs"]["sha256"],
           "args": vars(args), "argv": sys.argv,
           "files": {str(p): fingerprint(p) for p in
                     [*sorted(Path("scripts/training").glob("*.py")), Path("scripts/training/run.sh"),
                      Path("configs/selection.json"), Path("scripts/selection/protocol.py"),
                      Path("configs/requirements-ppu.txt"), Path("configs/ppu-wheels.sha256"),
                      CONFIG / "pdm_scoring/default_scoring_parameters.yaml",
                      CONFIG / "training/default_train_val_test_log_split.yaml",
                      *[CONFIG / f"common/train_test_split/scene_filter/{s}.yaml" for s in ("navtrain", "navtest")]]}}
    for key, sha in [("NAVSIM_DEVKIT_ROOT", "3e8291bfa89ff247231e0227778840cd0a036896"),
                     ("NUPLAN_DEVKIT_ROOT", "ce3c323af01c0d7ec5672f7832ef53f9c679aab0")]:
        env[key] = subprocess.check_output(["git", "-C", os.environ[key], "rev-parse", "HEAD"], text=True).strip()
        if env[key] != sha:
            raise RuntimeError(f"Unexpected {key} commit")
    if args.checkpoint:
        env["checkpoint_sha256"] = fingerprint(args.checkpoint)
    write_json(args.output / "environment.json", env)
    print(json.dumps(env, default=str), flush=True)
    config = TransfuserConfig(image_architecture=f"local-dir:{weights.parent}")
    agent = TransfuserAgent(config, lr=args.lr)
    with safe_open(weights, framework="pt") as f:
        if not torch.equal(agent._transfuser_model._backbone.image_encoder.conv1.weight, f.get_tensor("conv1.weight")):
            raise ValueError("Pretrained visual backbone not loaded")
    return agent


class Audit(pl.Callback):
    """Track actual updates, including the optimizer state restored by Lightning."""
    def __init__(self, run_id):
        self.run_id = run_id
        self.batches = 0
        self.examples = 0
        self.updated = False

    def on_save_checkpoint(self, trainer, module, checkpoint):
        checkpoint["sae_run_id"] = self.run_id

    def on_load_checkpoint(self, trainer, module, checkpoint):
        if checkpoint["sae_run_id"] != self.run_id:
            raise ValueError("Resume requires the same train/val tokens and training settings")

    def on_train_start(self, trainer, module):
        self.start_step = trainer.global_step
        self.param = next(module.agent._transfuser_model._trajectory_head.parameters())
        self.before = self.param.detach().clone()
        if self.start_step and not trainer.optimizers[0].state:
            raise RuntimeError("Adam state not restored")
        print("start step", self.start_step, "Adam entries", len(trainer.optimizers[0].state), flush=True)

    def on_train_epoch_start(self, trainer, module):
        sampler = trainer.train_dataloader.sampler
        sampler.set_epoch(trainer.current_epoch)
        print("epoch", trainer.current_epoch, "first row", next(iter(sampler)), flush=True)

    def on_before_optimizer_step(self, trainer, module, optimizer):
        if not self.updated:
            self.grad_norm = self.param.grad.float().norm().item()
            if not math.isfinite(self.grad_norm):
                raise FloatingPointError("nonfinite trajectory gradient")

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        loss = float(outputs["loss"].detach())
        if not math.isfinite(loss):
            raise FloatingPointError(f"Bad loss at {trainer.global_step}")
        self.batches += 1
        self.examples += len(batch[0]["camera_feature"])
        if not self.updated:
            self.delta = (self.param.detach() - self.before).abs().max().item()
            self.updated = math.isfinite(self.delta) and self.delta > 0
        if self.batches == 1 or self.batches % 10 == 0:
            print(f"epoch={trainer.current_epoch} step={trainer.global_step} loss={loss:.5f}", flush=True)


def train(args, agent):
    out = args.output
    subsets = [select("train", args.train_size, args.train_tokens), select("val", args.val_size)]
    if set(r[0] for r in subsets[0]) & set(r[0] for r in subsets[1]):
        raise ValueError("Train/validation log overlap")
    spec = {"train": subsets[0], "val": subsets[1], "seed": args.seed, "batch": args.batch_size,
            "lr": args.lr, "precision": args.precision}
    write_json(out / "split.json", spec)
    datasets = [TokenCache(rows, args.cache / "transfuser-v1.1", agent) for rows in subsets]
    cache = cache_data(datasets, args.workers)
    write_json(out / "cache.json", cache)
    print("cache", cache, flush=True)
    if args.action == "cache":
        return
    # One replica. Derive shuffling from seed + epoch, including after a restart.
    train_order = DistributedSampler(datasets[0], num_replicas=1, rank=0, seed=args.seed)
    loaders = [DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                          sampler=train_order if idx == 0 else None, pin_memory=True, persistent_workers=args.workers > 0)
               for idx, ds in enumerate(datasets)]
    audit = Audit(fingerprint(out / "split.json"))
    ckpt = ModelCheckpoint(dirpath=out / "checkpoints", save_last=True, save_top_k=0, every_n_epochs=1)
    model = AgentLightningModule(agent)
    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=args.epochs,
                         max_steps=args.max_steps, precision=args.precision,
                         callbacks=[audit, ckpt], enable_progress_bar=False,
                         logger=CSVLogger(str(out), name="metrics", version=0),
                         default_root_dir=str(out), num_sanity_val_steps=0, log_every_n_steps=1)
    torch.cuda.reset_peak_memory_stats()
    t = perf_counter()
    trainer.fit(model, *loaders, ckpt_path=str(args.checkpoint) if args.checkpoint else None)
    torch.cuda.synchronize()
    elapsed = perf_counter() - t
    if not audit.updated or trainer.global_step <= audit.start_step:
        raise RuntimeError("No verified optimizer update")
    if args.max_steps == -1 and audit.examples != (trainer.global_step - audit.start_step) // len(loaders[0]) * len(datasets[0]):
        raise RuntimeError("Incomplete epoch")
    if args.max_steps == -1 and trainer.global_step != args.epochs * len(loaders[0]):
        raise RuntimeError("Unexpected total optimizer step count")
    path = Path(ckpt.last_model_path)
    check = torch.load(path, map_location="cpu", weights_only=False)
    if check["global_step"] != trainer.global_step or not check["optimizer_states"][0]["state"]:
        raise RuntimeError("Invalid last checkpoint")
    result = {"checkpoint": path, "checkpoint_sha256": fingerprint(path), "epoch": check["epoch"],
              "start_step": audit.start_step, "step": trainer.global_step, "samples": audit.examples,
              "batches": audit.batches, "first_update_max_abs": audit.delta, "grad_norm": audit.grad_norm,
              "loss": {k: float(v) for k, v in trainer.callback_metrics.items() if k.endswith("_epoch")},
              "fit_seconds": elapsed, "samples_per_second": audit.examples / elapsed,
              "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20}
    if args.max_steps == -1 and "val/loss_epoch" not in result["loss"]:
        raise RuntimeError("Validation did not run")
    write_json(out / "train.json", result)
    print(json.dumps(result, default=str))


def evaluate(args, agent):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    AgentLightningModule(agent).load_state_dict(checkpoint["state_dict"], strict=True)
    agent.eval().cuda()
    cfg = OmegaConf.load(CONFIG / "pdm_scoring/default_scoring_parameters.yaml")
    simulator = hydra.utils.instantiate(cfg.simulator)
    scorer = hydra.utils.instantiate(cfg.scorer)
    is_val = args.action == "val-pdms"
    label = "navtrain_val" if is_val else "navtest"
    metric_dir = "metric-v1.1-val" if is_val else "metric-v1.1"
    processor = MetricCacheProcessor(args.cache / metric_dir, force_feature_computation=False)
    raw = RawScenes("trainval" if is_val else "test")
    rows = validation_subset(select("val", 0), args.val_size) if is_val else select("test", args.test_size)
    cohort_hash = hashlib.sha256("".join(r[2]+"\n" for r in rows).encode()).hexdigest()
    if is_val and args.val_size == PLAN["val_pdms_size"]:
        if PLAN["val_pdms_sha256"] != cohort_hash:
            raise ValueError("Validation cohort differs from the audited split")
    print(f"{label}: {len(rows)} samples, sha256={cohort_hash}", flush=True)
    results = []
    for row in rows:
        scene = raw.load(row)
        scenario = NavSimScenario(scene, map_root=os.environ["NUPLAN_MAPS_ROOT"], map_version="nuplan-maps-v1.0")
        path = processor.compute_metric_cache(scenario).file_name
        with lzma.open(path, "rb") as stream:
            metric = pickle.load(stream)
        feats = agent.get_feature_builders()[0].compute_features(scene.get_agent_input())
        with torch.no_grad():
            pred = agent({k: v[None].cuda() for k, v in feats.items()})["trajectory"][0].cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError(row)
        score = pdm_score(metric, Trajectory(pred), simulator.proposal_sampling, simulator, scorer)
        results.append({"token": row[2], "city": scene.scene_metadata.map_name,
                        **{k: float(v) for k, v in asdict(score).items()}})
        print(row[2], results[-1]["score"], flush=True)
    if not all(0 <= r["score"] <= 1 for r in results):
        raise FloatingPointError("Invalid PDMS")
    with (args.output / f"{label}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    by_city = {}
    for name in sorted({r["city"] for r in results}):
        scores = [r["score"] for r in results if r["city"] == name]
        by_city[name] = {"count": len(scores), "pdms": float(np.mean(scores))}
    summary = {"split": label, "count": len(results), "step": checkpoint["global_step"],
               "cohort_sha256": cohort_hash, "by_city": by_city,
               "checkpoint_sha256": fingerprint(args.checkpoint), "pdms": np.mean([r["score"] for r in results])}
    write_json(args.output / "pdms.json", summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "cache", "train", "eval", "val-pdms"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT / "exp/cache")
    parser.add_argument("--checkpoint", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--train-tokens", type=Path)
    choice.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--val-size", type=int)
    parser.add_argument("--test-size", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--precision", choices=["32-true", "16-mixed", "bf16-mixed"], default="32-true")
    args = parser.parse_args()
    if (args.action == "eval" and args.val_size is not None) or (args.action == "val-pdms" and args.test_size is not None):
        parser.error("Use --test-size for eval and --val-size for val-pdms")
    if args.val_size is None:
        args.val_size = PLAN["val_pdms_size"] if args.action == "val-pdms" else 64
    if args.test_size is None:
        args.test_size = 8
    if args.max_steps < -1 or args.max_steps == 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("invalid steps or learning rate")
    if args.action in ("eval", "val-pdms") and not args.checkpoint:
        parser.error("PDMS scoring requires --checkpoint")
    if min(args.train_size, args.val_size, args.test_size, args.workers) < 0 or min(args.epochs, args.batch_size) < 1:
        parser.error("invalid sizes")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use an empty output directory, including when resuming")
    args.output.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(args.seed, workers=True)
    agent = environment(args)
    if args.action in ("eval", "val-pdms"):
        evaluate(args, agent)
    elif args.action == "check":
        from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
        from navsim.evaluate.pdm_score import pdm_score
        row = select("train", 1)[0]
        scene = RawScenes("trainval").load(row)
        feats = agent.get_feature_builders()[0].compute_features(scene.get_agent_input())
        targets = agent.get_target_builders()[0].compute_targets(scene)
        with torch.no_grad():
            pred = agent.eval().cuda()({k: v[None].cuda() for k, v in feats.items()})
            loss = agent.compute_loss({}, {k: v[None].cuda() for k, v in targets.items()}, pred)
        if pred["trajectory"].shape != (1, 8, 3) or not all(torch.isfinite(v).all() for v in pred.values()):
            raise RuntimeError("Invalid TransFuser forward")
        write_json(args.output / "check.json", {"token": row[2], "loss": float(loss),
                  "shapes": {k: list(v.shape) for k, v in pred.items()}})
    else:
        train(args, agent)


if __name__ == "__main__":
    main()
