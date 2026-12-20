"""Offline NAVSIM behavior descriptors for data selection. Never feed future labels to the planner."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

DYNAMIC = {"vehicle": 1, "pedestrian": 2, "bicycle": 3, "motorcycle": 4}
STATIC = ("traffic_cone", "barrier", "czone_sign", "generic_object")
EGO = ("x_m", "y_m", "heading_rad", "speed_mps", "ax_mps2", "ay_mps2", "yaw_rate_radps", "curvature_inv_m")
STATE = ("vx_mps", "vy_mps", "ax_mps2", "ay_mps2")
AGENT = ("x_m", "y_m", "vx_mps", "vy_mps", "length_m", "width_m", "relative_vx_mps", "relative_vy_mps", "heading_rad")
LEAD = ("bumper_gap_m", "closing_speed_mps", "ttc_s")
ROLE_FILE = Path(__file__).resolve().parents[2] / "navsim-v1/navsim/planning/script/config/training/default_train_val_test_log_split.yaml"
STEP_US = 500_000
TOLERANCE_US = 100_000
FRONT_M = 4.049  # Pacifica rear axle to front, nuplan.common.actor_state.vehicle_parameters
CORRIDOR_M = 1.8
STATIC_RADIUS_M = 30.
MIN_ARC_M = 0.25


def pose(frame):
    # Match pyquaternion.Quaternion.yaw_pitch_roll[0] used by NAVSIM.
    q = np.asarray(frame["ego2global_rotation"], dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    yaw = math.atan2(2 * (w*z - x*y), 1 - 2 * (y*y + z*z))
    return np.asarray(frame["ego2global_translation"][:2], dtype=np.float64), yaw


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def wrap(x):
    return math.atan2(math.sin(x), math.cos(x))


def nearest_lead(boxes, velocities, names, state):
    """Straight-corridor same-direction proxy over ALL vehicles, independent of agent K."""
    result = np.zeros(3, np.float32)
    valid = np.zeros(3, bool)
    candidates = np.flatnonzero((names == "vehicle") & (boxes[:, 0] > 0) &
                                (np.abs(boxes[:, 1]) <= CORRIDOR_M) &
                                (np.cos(boxes[:, 6]) >= math.cos(math.pi/4)))
    if len(candidates):
        i = candidates[np.argmin(boxes[candidates, 0])]
        x, _, _, length, width, _, theta = boxes[i]
        half_extent = (length * abs(math.cos(theta)) + width * abs(math.sin(theta))) / 2
        gap = max(0., x - FRONT_M - half_extent)
        result[0], valid[0] = gap, True
        if np.isfinite(velocities[i, 0]):
            closing = state[0] - velocities[i, 0]
            result[1], valid[1] = closing, True
            if closing > 0.1:
                result[2], valid[2] = gap / closing, True
    return result, valid


def describe(frames, index, poses, steps, k):
    frame = frames[index]
    center, yaw = poses[index]
    to_current = rotation(yaw)
    state = np.asarray(frame["ego_dynamic_state"], dtype=np.float64)
    ann = frame["anns"]
    boxes = np.asarray(ann["gt_boxes"], dtype=np.float64).reshape(-1, 7)
    vel = np.asarray(ann["gt_velocity_3d"], dtype=np.float64).reshape(-1, 3)
    names = np.asarray(ann["gt_names"], dtype=str)
    tracks = ann["track_tokens"]
    if not (len(boxes) == len(names) == len(vel) == len(tracks)) or not np.isfinite(boxes).all():
        raise ValueError(f"Bad annotation {frame['token']}")
    dist = np.linalg.norm(boxes[:, :2], axis=1)
    dynamic = [i for i, name in enumerate(names) if name in DYNAMIC]
    chosen = sorted(dynamic, key=lambda i: (dist[i], tracks[i]))[:k]
    static = Counter(names[dist <= STATIC_RADIUS_M])
    agents = np.zeros((k, len(AGENT)), np.float32)
    types = np.zeros(k, np.int8)
    agent_vel_ok = np.zeros(k, bool)
    slots = {}
    for slot, i in enumerate(chosen):
        types[slot] = DYNAMIC[names[i]]
        agents[slot, [0, 1, 4, 5, 8]] = boxes[i, [0, 1, 3, 4, 6]]
        if np.isfinite(vel[i, :2]).all():
            agents[slot, 2:4] = vel[i, :2]
            agents[slot, 6:8] = vel[i, :2] - state[:2]
            agent_vel_ok[slot] = True
        if tracks[i]:
            if tracks[i] in slots:
                raise ValueError(f"Duplicate track {frame['token']}")
            slots[tracks[i]] = slot
    lead, lead_mask = nearest_lead(boxes, vel, names, state)

    ego = np.zeros((steps, len(EGO)), np.float32)
    dt = np.zeros(steps, np.float32)
    curvature_ok = np.zeros(steps, bool)
    future_xy = np.zeros((k, steps, 2), np.float32)
    future_ok = np.zeros((k, steps), bool)
    for j in range(steps):
        t = index + j + 1
        if t >= len(frames):
            break
        prev, nxt = frames[t-1:t+1]
        delta = int(nxt["timestamp"]) - int(prev["timestamp"])
        if (prev["sample_next"] != nxt["token"] or nxt["log_name"] != frame["log_name"]
                or abs(delta - STEP_US) > TOLERANCE_US):
            break
        dt[j] = delta / 1e6
        pos, theta = poses[t]
        old_pos, old_theta = poses[t-1]
        xy = (pos - center) @ to_current
        vx, vy, ax, ay = nxt["ego_dynamic_state"]
        angle = wrap(theta - old_theta)
        arc = np.linalg.norm(pos - old_pos)
        curvature_ok[j] = arc >= MIN_ARC_M
        ego[j] = (*xy, wrap(theta - yaw), math.hypot(vx, vy), ax, ay, angle / dt[j],
                  angle / arc if curvature_ok[j] else 0.)
        # Object coordinates use the pose at the observation time. Express every center
        # in the current ego frame so a parked car stays still as ego rotates.
        other = nxt["anns"]
        hits = [(slots[track], i) for i, track in enumerate(other["track_tokens"]) if track in slots]
        if hits:
            idx, src = map(list, zip(*hits))
            future_xy[idx, j] = other["gt_boxes"][src, :2] @ rotation(theta - yaw).T + xy
            future_ok[idx, j] = True
    return dict(tokens=frame["token"], log_names=frame["log_name"], frame_indices=frame["frame_idx"],
                timestamp_us=frame["timestamp"], ego_features=ego, ego_mask=dt > 0, dt_seconds=dt,
                curvature_mask=curvature_ok, ego_state=state.astype(np.float32),
                agent_features=agents, agent_mask=types > 0, agent_type_ids=types,
                agent_velocity_mask=agent_vel_ok, agent_future_xy=future_xy, agent_future_mask=future_ok,
                lead_features=lead, lead_mask=lead_mask,
                static_counts=np.array([static[name] for name in STATIC], dtype=np.int32))


def deduplicate(logs, times, seconds):
    """Chronological minimum-gap selection in each log, preserving original array order."""
    mask = np.zeros(len(times), bool)
    last = {}
    gap = round(seconds * 1e6)
    for i in np.lexsort((times, logs)):
        log, now = logs[i], int(times[i])
        if log not in last or now - last[log] >= gap:
            mask[i] = True
            last[log] = now
    return mask


def init_worker(tokens, steps, agents, stride):
    global _tokens, _steps, _agents, _stride
    _tokens, _steps, _agents, _stride = tokens, steps, agents, stride


def one_log(path):
    with path.open("rb") as stream:
        frames = pickle.load(stream)
    poses = [pose(frame) for frame in frames]
    rows = []
    for i, frame in enumerate(frames):
        if frame["token"] not in _tokens or frame["frame_idx"] % _stride:
            continue
        if frame["log_name"] != path.stem:
            raise ValueError(path)
        rows.append(describe(frames, i, poses, _steps, _agents))
    if not rows:
        return {}
    return {key: np.asarray([r[key] for r in rows]) for key in rows[0]}


def read_yaml(path):
    return yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def extract(args):
    root = args.data_root
    spec = read_yaml(root / ".transfer" / (args.split + ".yaml"))
    tokens = set(spec["tokens"])
    if not tokens or len(tokens) != len(spec["tokens"]) or not spec["log_names"]:
        raise ValueError("Empty or duplicate official split")
    folder = "trainval" if args.split == "navtrain" else "test"
    paths = [root / "navsim_logs" / folder / (log + ".pkl") for log in sorted(spec["log_names"])]
    opts = (tokens, args.horizon_steps, args.num_agents, args.dedup_stride)
    chunks = []
    count = 0
    with mp.Pool(args.workers, initializer=init_worker, initargs=opts) as pool:
        for i, chunk in enumerate(pool.imap(one_log, paths), start=1):
            if chunk:
                chunks.append(chunk)
                count += len(chunk["tokens"])
            if i % 100 == 0 or i == len(paths):
                print(f"logs {i}/{len(paths)}  tokens {count}", flush=True)
            if args.max_frames and count >= args.max_frames:
                break
    if not chunks:
        raise ValueError("No eligible rows")
    a = {k: np.concatenate([c[k] for c in chunks])[:args.max_frames] for k in chunks[0]}
    actual = set(a["tokens"])
    if len(actual) != len(a["tokens"]) or (not args.max_frames and args.dedup_stride == 1 and actual != tokens):
        raise ValueError("Duplicate or incomplete split")
    for k, v in a.items():
        if v.dtype.kind == 'f' and not np.isfinite(v).all():
            raise ValueError(f"{k} has nonfinite data")
    roles = read_yaml(ROLE_FILE)
    for role in ("train", "val", "test"):
        a[role + "_mask"] = np.isin(a["log_names"], roles[role + "_logs"])
    if not np.all(sum(a[r + "_mask"].astype(int) for r in ("train", "val", "test")) == 1):
        raise ValueError("Unclassified or overlapping log roles")
    if not np.all(a["test_mask"] == (args.split == "navtest")):
        raise ValueError("Unexpected test data")
    a["dedup_mask"] = deduplicate(a["log_names"], a["timestamp_us"], args.dedup_seconds)
    return a


def stats(x, mask):
    values = x[mask]
    if not len(values):
        return {"n": 0}
    return dict(n=len(values), mean=float(values.mean(dtype=np.float64)),
                p01_p50_p99=np.quantile(values, [0.01, 0.5, 0.99]).tolist())


def save(args, a):
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    schema = dict(version=2, split=args.split, horizon_steps=args.horizon_steps, num_agents=args.num_agents,
                  interval_seconds=0.5, tolerance_seconds=TOLERANCE_US / 1e6, ego_state=STATE, ego_features=EGO,
                  agent_features=AGENT, agent_types=DYNAMIC, agent_future_xy="current ego SE2 (m)",
                  static_counts=STATIC, static_radius_m=STATIC_RADIUS_M, lead_features=LEAD,
                  front_m=FRONT_M, corridor_half_width_m=CORRIDOR_M, min_arc_m=MIN_ARC_M,
                  dedup_stride=args.dedup_stride, dedup_seconds=args.dedup_seconds)
    report = dict(**schema, num_frames=len(a["tokens"]), logs=len(set(a["log_names"])),
                  complete_ego=int(a["ego_mask"].all(axis=1).sum()),
                  valid_agent_steps=int(a["agent_future_mask"].sum()),
                  agent_slots=int(a["agent_mask"].sum()),
                  missing_velocities=int((a["agent_mask"] & ~a["agent_velocity_mask"]).sum()))
    em = a["ego_mask"]
    report["summary"] = {name: stats(a["ego_features"][:, :, j], a["curvature_mask"] if j == 7 else em)
                         for j, name in enumerate(EGO)}
    report["summary"].update({name: stats(a["lead_features"][:, j], a["lead_mask"][:, j])
                              for j, name in enumerate(LEAD)})
    with out.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **a, schema=np.asarray(json.dumps(schema)))
    out.with_suffix(".tmp").replace(out)
    for role in ("train", "val", "test"):
        mask = a[role + "_mask"]
        if mask.any():
            for suffix, selected in [("", mask), (".dedup", mask & a["dedup_mask"])]:
                key = role + suffix
                out.with_suffix(f".{key}.tokens.txt").write_text("".join(t + "\n" for t in a["tokens"][selected]))
                report[key] = int(selected.sum())
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if isinstance(v, int)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=["navtrain", "navtest"], default="navtrain")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon-steps", type=int, default=8)
    parser.add_argument("--num-agents", type=int, default=8)
    parser.add_argument("--dedup-seconds", type=float, default=2.)
    parser.add_argument("--dedup-stride", type=int, default=1, help="Legacy frame_idx prefilter only")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.horizon_steps, args.num_agents, args.dedup_stride, args.workers) < 1 or args.dedup_seconds < 0:
        parser.error("Invalid count or time interval")
    if args.output.suffix != ".npz" or (args.max_frames is not None and args.max_frames < 1):
        parser.error("Provide .npz output and a positive limit")
    save(args, extract(args))
