"""Check NAVSIM sensor paths, maps and weights against the saved split lists."""

import csv
import json
import pickle
import sqlite3
import sys
from pathlib import Path

import yaml
from PIL import Image
from safetensors import safe_open

root = Path(sys.argv[1]).resolve()
state = root / ".transfer"
result = {}
maps = list((root / "maps").glob("*/*/map.gpkg"))
assert len(maps) == 4 and (root / "maps/nuplan-maps-v1.0.json").is_file()
for path in maps:
    with sqlite3.connect(path.as_uri() + "?mode=ro") as db:
        assert db.execute("select count(*) from gpkg_contents").fetchone()[0] > 0
result["maps"] = len(maps)
for name in ("resnet34.a1_in1k", "dinov2-large"):
    folder = root / "weights" / name
    json.loads((folder / "config.json").read_text())
    with safe_open(folder / "model.safetensors", framework="numpy") as model:
        result[name] = len(model.keys())
        assert result[name] > 100
assert len(list((state / "done").iterdir())) == 73

def check_files(folder, names, sample=False):
    for name in names:
        path = folder / name
        assert path.is_file() and path.stat().st_size > 0, path
        if sample and path.suffix == ".jpg":
            with Image.open(path) as image:
                image.load()
        if sample and path.suffix == ".pcd":
            with path.open("rb") as stream:
                assert b"DATA " in stream.read(1024), path

for split in ("navtrain", "navtest", "navhard_two_stage"):
    spec = yaml.safe_load((state / (split + ".yaml")).read_text())
    pending = set(spec["tokens"])
    subset = "trainval" if split == "navtrain" else "test"
    sensors = root / "sensor_blobs" / subset
    checked = 0
    for log in spec["log_names"]:
        with (root / "navsim_logs" / subset / (log + ".pkl")).open("rb") as stream:
            frames = pickle.load(stream)
        for frame in frames:
            if frame["token"] not in pending:
                continue
            names = [cam["data_path"] for cam in frame["cams"].values()] + [frame["lidar_path"]]
            assert len(names) == 9
            check_files(sensors, names, checked == 0)
            pending.remove(frame["token"])
            checked += 1
    assert not pending, (split, len(pending), sorted(pending)[:3])
    result[split] = checked
    print(split, checked, flush=True)

hard = root / "navhard_two_stage"
pending = set(spec["reactive_synthetic_initial_tokens"])
lidar_count = 0
with (hard / "synthetic_scenes_attributes.csv").open() as stream:
    for row in csv.DictReader(stream):
        token = row["synthetic_scene_token"]
        with (hard / "synthetic_scene_pickles" / (token + ".pkl")).open("rb") as stream:
            metadata = pickle.load(stream)["scene_metadata"]
        assert metadata["scene_token"] == token
        initial = metadata["initial_token"]
        assert initial in pending, initial
        paths = [value for key, value in row.items() if key.startswith("frame_") and key.endswith("_path") and value]
        assert len(paths) == 36, (token, len(paths))
        cameras = [path for path in paths if path.lower().endswith(".jpg")]
        lidar = [path for path in paths if path.lower().endswith(".pcd")]
        assert len(cameras) == 32 and len(lidar) == 4
        check_files(hard / "sensor_blobs", cameras)
        lidar_count += sum((hard / "sensor_blobs" / path).is_file() for path in lidar)
        pending.remove(initial)
assert not pending, (len(pending), sorted(pending)[:3])
result["synthetic"] = len(spec["reactive_synthetic_initial_tokens"])
result["synthetic_lidar_files"] = lidar_count
result["synthetic_lidar_complete"] = lidar_count == 4 * result["synthetic"]
if not result["synthetic_lidar_complete"]:
    print("WARNING: synthetic LiDAR incomplete. Use a camera-only agent for navhard.")
(state / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
print(result)
