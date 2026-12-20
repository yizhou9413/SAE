"""Verify a full behavior cache and compare it with NAVSIM reference poses."""
import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import yaml

from navsim.common.dataclasses import Scene, SensorConfig


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_matrix(a, source, matrix):
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = json.loads(matrix.with_suffix(".json").read_text())
    with np.load(matrix, allow_pickle=False) as data:
        for key in ("tokens", "train_mask", "val_mask", "dedup_mask"):
            np.testing.assert_array_equal(a[key], data[key])
        x, names, active = data["x"], data["names"].tolist(), data["active_columns"]
        check(digest == data["source_sha256"].item() == report["source_sha256"], "stale matrix")
    check(x.shape == (len(a["tokens"]), len(names)) and len(names) == len(set(names)), "matrix columns")
    check(np.isfinite(x).all(), "nonfinite SAE input")
    train = a["train_mask"]
    check(report["fit_rows"] == int(train.sum()), "training count")
    np.testing.assert_array_equal(active, np.ptp(x[train], axis=0) > 0)
    check(active.dtype == bool and report["active_columns"] == int(active.sum()), "constant columns")
    check(report["constant_columns"] == np.asarray(names)[~active].tolist(), "constant column names")
    for name, values in zip(names, x.T, strict=True):
        if name not in report["stats"]:
            check(((values == 0) | (values == 1)).all(), f"non-binary {name}")
            continue
        # Padding is zero. Centering and unit variance on valid rows imply
        # zero sum and squared norm equal to the count of valid training rows.
        v = values[train].astype(np.float64)
        info = report["stats"][name]
        np.testing.assert_allclose(v.mean(), 0, atol=1e-6, err_msg=name)
        np.testing.assert_allclose(np.square(v).sum(), info["valid_train"] if info["std"] > 1e-8 else 0,
                                   rtol=1e-6, err_msg=name)
    # Independently reconstruct a skewed feature including its missing-value convention.
    valid = a["lead_mask"][:, 2]
    ttc = np.log1p(a["lead_features"][:, 2])
    fit = ttc[valid & train].astype(np.float64)
    ttc_column = x[:, names.index("lead.log1p_ttc_s")]
    np.testing.assert_allclose(ttc_column[valid], (ttc[valid]-fit.mean())/fit.std(), atol=1e-6)
    check(not ttc_column[~valid].any(), "missing TTC")
    return {"shape": list(x.shape), "active_columns": int(active.sum()), "continuous": len(report["stats"]), "fit_rows": int(train.sum()),
            "source_sha256": digest}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--visual", type=Path, help="Optional aligned prefix of the visual cache")
    parser.add_argument("--matrix", type=Path, help="Optional prepared SAE inputs")
    args = parser.parse_args()
    root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    with np.load(args.path, allow_pickle=False) as cache:
        a = dict(cache)
    schema = json.loads(a["schema"].item())
    check(schema["version"] == 2 and schema["split"] == "navtrain", "expected full navtrain v2")
    n, steps, k = len(a["tokens"]), schema["horizon_steps"], schema["num_agents"]
    spec = yaml.load((root / ".transfer/navtrain.yaml").read_bytes(),
                     Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    check(n == len(spec["tokens"]) and set(a["tokens"]) == set(spec["tokens"]), "wrong token set")
    check(a["ego_features"].shape == (n, steps, 8) and a["agent_features"].shape == (n, k, 9),
          "unexpected shapes")
    for name, values in a.items():
        if values.dtype.kind == "f":
            check(np.isfinite(values).all(), name)
    check((a["train_mask"] ^ a["val_mask"]).all() and not a["test_mask"].any(), "role overlap")
    check(not (set(a["log_names"][a["train_mask"]]) & set(a["log_names"][a["val_mask"]])), "log overlap")
    for role in ("train", "val"):
        for suffix in ("", ".dedup"):
            keep = a[role + "_mask"].copy()
            if suffix:
                keep &= a["dedup_mask"]
            expected = args.path.with_suffix(f".{role}{suffix}.tokens.txt").read_text().split()
            check(a["tokens"][keep].tolist() == expected, f"{role}{suffix} manifest")
    idx = a["dedup_mask"]
    same_log = a["log_names"][idx][1:] == a["log_names"][idx][:-1]
    check(np.all(np.diff(a["timestamp_us"][idx])[same_log] >= round(schema["dedup_seconds"] * 1e6)),
          "dedup interval")
    check(np.all(a["agent_mask"] == (a["agent_type_ids"] > 0)), "padding type")
    check(np.all(~a["agent_future_mask"] | (a["agent_mask"][:, :, None] & a["ego_mask"][:, None, :])),
          "future labels without agent/ego")
    valid = a["agent_velocity_mask"]
    relative = a["agent_features"][:, :, 2:4] - a["ego_state"][:, None, :2]
    np.testing.assert_allclose(a["agent_features"][:, :, 6:8][valid], relative[valid], atol=1e-5)
    ttc = a["lead_mask"][:, 2]
    lead = a["lead_features"][ttc]
    np.testing.assert_allclose(lead[:, 2], lead[:, 0] / lead[:, 1], rtol=1e-5, atol=1e-6)
    report = {"count": n, "train": int(a["train_mask"].sum()), "ttc_valid": int(ttc.sum())}
    for role in ("train", "val"):
        m = a[role + "_mask"]
        report[role + "_quality"] = {
            "frames": int(m.sum()), "ttc_valid": int(ttc[m].sum()),
            "partial_or_missing_future": int((~a["ego_mask"][m].all(axis=1)).sum()),
            "no_valid_future": int((~a["ego_mask"][m].any(axis=1)).sum()),
            "agent_type_counts": {name: int((a["agent_type_ids"][m] == label).sum())
                                  for name, label in schema["agent_types"].items()}}
    if args.visual:
        with np.load(args.visual, allow_pickle=False) as visual:
            for key in ("tokens", "log_names", "frame_indices"):
                np.testing.assert_array_equal(a[key][:len(visual[key])], visual[key])
            report["aligned_visual_prefix"] = len(visual["tokens"])

    if args.matrix:
        report["matrix"] = check_matrix(a, args.path, args.matrix)
    # Sample every part of the cache, plus every log with a broken future chain.
    selected = np.union1d(np.linspace(0, n-1, 128, dtype=int), np.flatnonzero(~a["ego_mask"].all(1)))
    prev = None
    errors, gaps = [], {}
    for row in selected:
        log = a["log_names"][row]
        if prev != log:
            with (root / "navsim_logs/trainval" / (log + ".pkl")).open("rb") as stream:
                frames = pickle.load(stream)
            by_token = {f["token"]: j for j, f in enumerate(frames)}
            prev = log
        i = by_token[a["tokens"][row]]
        size = int(a["ego_mask"][row].sum())
        if size < steps:
            left, right = frames[i+size:i+size+2]
            seconds = (right["timestamp"] - left["timestamp"]) / 1e6
            check(left["sample_next"] != right["token"] or abs(seconds-0.5) > 0.1, "unexpected break")
            key = str(round(seconds, 1))
            gaps[key] = gaps.get(key, 0) + 1
        if size:
            scene = Scene.from_scene_dict_list(frames[i-3:i+11], None, 4, 10, SensorConfig.build_no_sensors())
            truth = scene.get_future_trajectory(steps).poses[:size]
            pred = a["ego_features"][row, :size, :3]
            np.testing.assert_allclose(pred, truth, atol=1e-5)
            errors.append(np.abs(pred - truth).max(axis=0))
    report.update(gap_seconds=gaps, reference_rows=len(errors),
                  max_abs_xy_yaw=np.max(errors, axis=0).tolist())
    text = json.dumps(report, indent=2, allow_nan=False)
    args.path.with_suffix(".verified.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
