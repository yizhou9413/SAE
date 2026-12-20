"""Prepare a masked, train-standardized behavior matrix for offline SAE fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def standardize(values, valid, train):
    """Fit each continuous column on valid training observations only."""
    fit = train & valid
    if not fit.any():
        raise ValueError("Continuous feature has no valid training observations")
    observed = values[fit].astype(np.float64)
    mean, std = observed.mean(), observed.std()
    # Constant columns contain no training signal. Keep their output at zero.
    out = np.zeros(len(values), np.float32)
    if std > 1e-8:
        out[valid] = (values[valid].astype(np.float64) - mean) / std
    return out, {"valid_train": len(observed), "mean": float(mean), "std": float(std)}


def vectorize(a):
    schema = json.loads(a["schema"].item())
    train = a["train_mask"]
    if (schema["version"] != 2 or schema["split"] != "navtrain" or a["test_mask"].any()
            or not np.all(train ^ a["val_mask"]) or not train.any()):
        raise ValueError("Expected a behavior v2 train/validation split without test rows")
    if set(a["log_names"][train]) & set(a["log_names"][~train]):
        raise ValueError("Train/validation log overlap")
    names, columns, stats = [], [], {}
    all_rows = np.ones(len(train), bool)

    def add(name, values, mask=None):
        if mask is not None:
            values, stats[name] = standardize(values, mask, train)
        columns.append(np.asarray(values, dtype=np.float32))
        names.append(name)

    for j, name in enumerate(schema["ego_state"]):
        add("ego.now." + name, a["ego_state"][:, j], all_rows)
    for t in range(schema["horizon_steps"]):
        prefix = f"ego.t{t+1}."
        valid = a["ego_mask"][:, t]
        curve = a["curvature_mask"][:, t]
        add(prefix + "valid", valid)
        add(prefix + "curvature_valid", curve)
        for j, name in enumerate(schema["ego_features"]):
            x = a["ego_features"][:, t, j]
            if name == "heading_rad":
                add(prefix + "sin_heading", np.sin(x), valid)
                add(prefix + "cos_heading", np.cos(x), valid)
            else:
                add(prefix + name, x, curve if name == "curvature_inv_m" else valid)

    for j, name in enumerate(schema["lead_features"]):
        valid = a["lead_mask"][:, j]
        add(f"lead.{name}.valid", valid)
        x = a["lead_features"][:, j]
        if name in ("ttc_s", "bumper_gap_m"):
            add(f"lead.log1p_{name}", np.log1p(x), valid)
        else:
            add("lead." + name, x, valid)
    for j, name in enumerate(schema["static_counts"]):
        add("static.log1p_" + name, np.log1p(a["static_counts"][:, j]), all_rows)

    for k in range(schema["num_agents"]):
        prefix = f"agent{k+1}."
        valid = a["agent_mask"][:, k]
        velocity = a["agent_velocity_mask"][:, k]
        add(prefix + "present", valid)
        add(prefix + "velocity_valid", velocity)
        for name, label in schema["agent_types"].items():
            add(prefix + name, a["agent_type_ids"][:, k] == label)
        for j, name in enumerate(schema["agent_features"]):
            x = a["agent_features"][:, k, j]
            # Absolute velocities can be recovered from ego and relative velocity.
            if name in ("vx_mps", "vy_mps"):
                continue
            if name == "heading_rad":
                add(prefix + "sin_heading", np.sin(x), valid)
                add(prefix + "cos_heading", np.cos(x), valid)
            else:
                add(prefix + name, x, velocity if name.startswith("relative_") else valid)
        for t in range(schema["horizon_steps"]):
            future = a["agent_future_mask"][:, k, t]
            add(prefix + f"t{t+1}.valid", future)
            # Current-frame displacements avoid repeating the initial position at each step.
            for j, axis in enumerate("xy"):
                delta = a["agent_future_xy"][:, k, t, j] - a["agent_features"][:, k, j]
                add(prefix + f"t{t+1}.d{axis}_m", delta, future)
    x = np.stack(columns, axis=1)
    if not np.isfinite(x).all() or len(set(names)) != len(names):
        raise ValueError("Invalid matrix or duplicate column names")
    return x, names, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    src, dst = args.input, args.output
    if dst.suffix != ".npz" or dst.resolve() == src.resolve():
        parser.error("Use a different .npz output file")
    with src.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            a = dict(data)
    x, names, stats = vectorize(a)
    # Preserve the full schema, but exclude constant columns when fitting the SAE.
    active = np.ptp(x[a["train_mask"]], axis=0) > 0
    report = {"source_sha256": digest, "active_columns": int(active.sum()),
              "constant_columns": np.asarray(names)[~active].tolist(), "shape": list(x.shape), "fit_rows": int(a["train_mask"].sum()),
              "continuous": len(stats), "binary": len(names) - len(stats)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, x=x, active_columns=active, names=np.asarray(names), source_sha256=np.asarray(digest),
                            **{key: a[key] for key in ("tokens", "train_mask", "val_mask", "dedup_mask")})
    dst.with_suffix(".tmp").replace(dst)
    dst.with_suffix(".json").write_text(json.dumps(dict(report, stats=stats), indent=2, allow_nan=False) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
