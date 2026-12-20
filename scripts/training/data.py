"""Deterministic subsets of NAVSIM v1.1 and reusable token-addressed caches."""
import json
import os
import pickle
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from navsim.common.dataclasses import Scene, SensorConfig
from navsim.planning.training.dataset import dump_feature_target_to_pickle, load_feature_target_from_pickle

ROOT = Path(os.environ["OPENSCENE_DATA_ROOT"])
CONFIG = Path(os.environ["NAVSIM_DEVKIT_ROOT"]) / "navsim/planning/script/config"


def read_yaml(path):
    return yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def write_json(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    tmp.replace(path)


def select(split, limit, token_file=None):
    """Iterate logs in stable order, reproduce the official 4+10 frame filter."""
    name = "navtest" if split == "test" else "navtrain"
    folder = "test" if split == "test" else "trainval"
    spec = read_yaml(CONFIG / f"common/train_test_split/scene_filter/{name}.yaml")
    official = read_yaml(CONFIG / "training/default_train_val_test_log_split.yaml")
    logs = sorted(set(spec["log_names"]) & set(official[split + "_logs"]))
    allowed = set(spec["tokens"])
    if token_file:
        tokens = Path(token_file).read_text().split()
        if not tokens or len(set(tokens)) != len(tokens) or not set(tokens) <= allowed:
            raise ValueError("Empty, duplicated or non-navtrain token list")
        allowed = set(tokens)
        limit = len(tokens)
    if spec["num_history_frames"] != 4 or spec["num_future_frames"] != 10 or spec["frame_interval"] != 1:
        raise ValueError("Unexpected NAVSIM split parameters")
    rows = []
    for log in logs:
        with (ROOT / "navsim_logs" / folder / (log + ".pkl")).open("rb") as stream:
            frames = pickle.load(stream)
        for i in range(3, len(frames) - 10):
            f = frames[i]
            if f["token"] in allowed and (f["roadblock_ids"] or not spec["has_route"]):
                if f["log_name"] != log:
                    raise ValueError(log)
                rows.append((log, i, f["token"]))
                if len(rows) == limit:
                    break
        if len(rows) == limit:
            break
    if not rows or (limit and len(rows) != limit) or len({r[2] for r in rows}) != len(rows):
        raise ValueError(f"{split}: expected {limit} eligible unique tokens, got {len(rows)}")
    # These counts refer to the pinned devkit and complete, verified data.
    expected = {"train": 85109, "val": 18179, "test": 12146}
    if limit == 0 and len(rows) != expected[split]:
        raise ValueError(f"Expected {expected[split]} {split} scenes, got {len(rows)}")
    return rows


class RawScenes:
    def __init__(self, folder):
        self.folder = folder
        self.log = None
        self.sensors = SensorConfig.build_no_sensors()
        self.sensors.cam_f0 = self.sensors.cam_l0 = self.sensors.cam_r0 = self.sensors.lidar_pc = [3]

    def load(self, row):
        log, i, token = row
        if self.log != log:
            with (ROOT / "navsim_logs" / self.folder / (log + ".pkl")).open("rb") as stream:
                self.frames = pickle.load(stream)
            self.log = log
        if self.frames[i]["token"] != token:
            raise ValueError(f"Unexpected scene at {log}:{i}")
        return Scene.from_scene_dict_list(self.frames[i-3:i+11], ROOT / "sensor_blobs" / self.folder,
                                          4, 10, self.sensors)


class TokenCache(Dataset):
    def __init__(self, rows, cache, agent):
        self.rows = rows
        self.cache = cache
        self.builders = agent.get_feature_builders() + agent.get_target_builders()
        self.raw = RawScenes("trainval")

    def __len__(self):
        return len(self.rows)

    def paths(self, idx):
        log, _, token = self.rows[idx]
        return [self.cache / log / token / (b.get_unique_name() + ".gz") for b in self.builders]

    def __getitem__(self, idx):
        return tuple(load_feature_target_from_pickle(p) for p in self.paths(idx))


class CacheWriter(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        ds = self.dataset
        paths = ds.paths(idx)
        missing = not all(p.is_file() and p.stat().st_size for p in paths)
        if missing:
            scene = ds.raw.load(ds.rows[idx])
            inputs, labels = ds.builders
            values = inputs.compute_features(scene.get_agent_input()), labels.compute_targets(scene)
            for p, tensors in zip(paths, values, strict=True):
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(f".{uuid4().hex}.part")
                try:
                    dump_feature_target_to_pickle(tmp, tensors)
                    tmp.replace(p)
                finally:
                    tmp.unlink(missing_ok=True)
        return sum(p.stat().st_size for p in paths), int(missing)


def cache_data(datasets, workers):
    """Keep CPU preprocessing in workers. Only send cache statistics back."""
    cv2.setNumThreads(1)
    t = perf_counter()
    combined = torch.utils.data.ConcatDataset([CacheWriter(ds) for ds in datasets])
    size = built = seen = 0
    for sizes, created in DataLoader(combined, batch_size=8, num_workers=workers):
        size += int(sizes.sum())
        built += int(created.sum())
        seen += len(created)
        if seen % 128 == 0 or seen == len(combined):
            print(f"cache {seen}/{len(combined)} in {perf_counter()-t:.1f}s", flush=True)
    return dict(bytes=size, built=built, count=seen, seconds=perf_counter()-t)
