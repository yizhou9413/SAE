"""Check the v2 TransFuser backbone or LTF inputs on real navhard synthetic views."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import torch
import yaml


def main():
    project = Path(__file__).resolve().parents[2]
    root = project.parents[2] / "dataset/gac_sim/users/zhouyi/SAE"
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("OPENSCENE_DATA_ROOT", root)))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--navhard-views", type=int, default=0, help="Check LTF forward on N synthetic views")
    args = parser.parse_args()
    if args.navhard_views < 0:
        parser.error("--navhard-views must be non-negative")
    sys.path[:0] = [str(project / "navsim"), str(project / "nuplan-devkit")]
    root = args.data_root.resolve()
    os.environ["NUPLAN_MAPS_ROOT"] = str(root / "maps")
    from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.common.dataclasses import Scene

    weights = root / "weights/resnet34.a1_in1k"
    config = TransfuserConfig(image_architecture=f"local-dir:{weights}", latent=bool(args.navhard_views))
    agent = TransfuserAgent(config, lr=1e-4).eval().to(args.device)
    sensors = agent.get_sensor_config()
    report = dict(device=args.device, parameters=sum(p.numel() for p in agent.parameters()),
                  sensor_config=vars(sensors), resnet_weight=str(weights / "model.safetensors"))
    if args.navhard_views:
        hard = root / "navhard_two_stage"
        spec = yaml.safe_load((root / ".transfer/navhard_two_stage.yaml").read_text())
        allowed = set(spec["reactive_synthetic_initial_tokens"])
        tested = []
        with (hard / "synthetic_scenes_attributes.csv").open() as stream:
            for row in csv.DictReader(stream):
                path = hard / "synthetic_scene_pickles" / (row["synthetic_scene_token"] + ".pkl")
                scene = Scene.load_from_disk(path, hard / "sensor_blobs", sensors)
                token = scene.scene_metadata.initial_token
                if token not in allowed or any(f.lidar.lidar_pc is not None for f in scene.frames):
                    raise RuntimeError(token)
                feats = agent.get_feature_builders()[0].compute_features(scene.get_agent_input())
                if set(feats) != {"camera_feature", "status_feature"}:
                    raise ValueError(feats.keys())
                with torch.no_grad():
                    pred = agent({k: v[None].to(args.device) for k, v in feats.items()})["trajectory"]
                if pred.shape != (1, 8, 3) or not torch.isfinite(pred).all():
                    raise ValueError(token)
                tested.append(token)
                if len(tested) == args.navhard_views:
                    break
        if len(set(tested)) != args.navhard_views:
            raise RuntimeError("Not enough distinct synthetic views")
        report.update(ltf_initial_tokens=tested, trajectory_shape=list(pred.shape), trained=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
