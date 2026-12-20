"""Count pools and audit log independence. No seed draws or token files."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import pickle

import numpy as np

from scripts.features.extract_behavior import ROLE_FILE, read_yaml
from scripts.selection.protocol import (CONFIG, PLAN, budget_count, pool_mask,
                                        training_pools, validation_subset)

# Approximate city centers for an E4 feasibility check only (degrees east positive).
CENTERS = {"us-nv-las-vegas-strip": (36.1, -115.17), "us-ma-boston": (42.36, -71.06),
           "us-pa-pittsburgh-hazelwood": (40.41, -79.94), "sg-one-north": (1.3, 103.79)}


def log_info(path):
    with path.open("rb") as f:
        frames = pickle.load(f)
    meta = {(r["log_name"], r["map_location"], r["log_token"]) for r in frames}
    if len(meta) != 1 or next(iter(meta))[0] != path.stem:
        raise ValueError(f"Inconsistent metadata in {path}")
    return next(iter(meta))


def solar_altitude(times, lat, lon):
    """NOAA fractional-year approximation in UTC (all logs from non-leap 2021)."""
    utc = times.astype("datetime64[us]")
    days = utc.astype("datetime64[D]")
    doy0 = (days - utc.astype("datetime64[Y]").astype("datetime64[D]")).astype(int)
    minutes = (times % 86_400_000_000) / 60_000_000
    g = (2 * np.pi / 365) * (doy0 + minutes / 1440 - 0.5)
    eq = 229.18 * (0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g)
                   - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    dec = (0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g) - 0.006758*np.cos(2*g)
           + 0.000907*np.sin(2*g) - 0.002697*np.cos(3*g) + 0.00148*np.sin(3*g))
    h = np.deg2rad((minutes + eq + 4*lon) / 4 - 180)
    phi = np.deg2rad(lat)
    return np.rad2deg(np.arcsin(np.sin(phi)*np.sin(dec) + np.cos(phi)*np.cos(dec)*np.cos(h)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ["OPENSCENE_DATA_ROOT"]))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.data_root
    source = root / "exp/features/behavior_v2.npz"
    with np.load(source, allow_pickle=False) as f:
        logs, times, tokens = f["log_names"], f["timestamp_us"], f["tokens"]
        train, val, old = f["train_mask"], f["val_mask"], f["dedup_mask"]
    role_file = read_yaml(ROLE_FILE)
    spec = read_yaml(ROLE_FILE.parents[1] / "common/train_test_split/scene_filter/navtrain.yaml")
    if (not np.all(train ^ val) or len(tokens) != len(set(tokens)) or set(tokens) != set(spec["tokens"])
            or len(tokens) != PLAN["train_size"] + PLAN["val_size"]):
        raise ValueError("Expected official full navtrain")
    for role, mask in [("train", train), ("val", val)]:
        if not np.array_equal(mask, np.isin(logs, role_file[role+"_logs"])):
            raise ValueError(f"Wrong {role} logs")
    paths = [root / "navsim_logs/trainval" / (log+".pkl") for log in sorted(set(logs))]
    with ProcessPoolExecutor(args.workers) as pool:
        meta = {log: (city, raw) for log, city, raw in pool.map(log_info, paths, chunksize=4)}
    city = np.asarray([meta[log][0] for log in logs])
    altitude = np.zeros(len(logs), dtype=np.float64)
    for name in np.unique(city):
        m = city == name
        altitude[m] = solar_altitude(times[m], *CENTERS[name])
    night = altitude <= -6

    def describe(mask):
        return {"rows": int(mask.sum()), "logs": len(set(logs[mask])),
                "cities": dict(Counter(city[mask])), "night_proxy": int(night[mask].sum()),
                "night_proxy_logs": len(set(logs[mask & night])),
                "solar_min_deg": float(altitude[mask].min()),
                "below_horizon": int((altitude[mask] < 0).sum()),
                "below_horizon_logs": len(set(logs[mask & (altitude < 0)])),
                "below_horizon_recordings": len({s.rsplit("_", 2)[0] for s in logs[mask & (altitude < 0)]}),
                "below_horizon_cities": dict(Counter(city[mask & (altitude < 0)])),
                "low_sun_0_to_10": int(((altitude[mask] >= 0) & (altitude[mask] < 10)).sum())}

    overlaps = {}
    for name, key in [("log_name", str), ("log_token", lambda s: meta[s][1]),
                      ("recording_prefix", lambda s: s.rsplit("_", 2)[0])]:
        a, b = ({key(s) for s in set(logs[m])} for m in (train, val))
        overlaps[name] = len(a & b)
    if any(overlaps.values()):
        raise ValueError(overlaps)
    report = {"config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
              "tolerance_us": PLAN["tolerance_us"], "train_val_overlap": overlaps,
              "train": describe(train), "val": describe(val), "intervals": [], "budgets": []}
    for gap in (0.5, 1, 1.5, 2):
        record = {"gap_s": gap}
        for role, mask in [("train", train), ("val", val)]:
            l, t = logs[mask], times[mask]
            strict = pool_mask(l, t, gap)
            if gap == 2 and not np.array_equal(strict, old[mask]):
                raise ValueError("Original 2s rule changed")
            adjusted = pool_mask(l, t, gap, PLAN["tolerance_us"])
            delta = np.diff(t[adjusted])[l[adjusted][:-1] == l[adjusted][1:]]
            if delta.min() < gap * 1e6 - PLAN["tolerance_us"]:
                raise ValueError("Minimum gap violation")
            record[role] = {"strict": int(strict.sum()), "adjusted": int(adjusted.sum()),
                            "min_adjusted_gap_us": int(delta.min())}
        report["intervals"].append(record)
    pools = training_pools(logs, times, train)
    common = np.logical_and.reduce(list(pools.values()))
    seed_size = PLAN["seed_size"]
    if common.sum() < seed_size:
        raise ValueError("Infeasible common seed")
    report["seed_eligible"] = describe(common)
    for b in PLAN["budgets"]:
        m = pools[b["percent"]]
        target = budget_count(PLAN["train_size"], b["percent"])
        item = dict(b, **describe(m), target=target, add=target-seed_size,
                    candidates=int(m.sum())-seed_size, pool_ratio=int(m.sum()) / target,
                    residual_ratio=(int(m.sum())-seed_size)/(target-seed_size))
        report["budgets"].append(item)
    # Only aggregate counts and an identity digest are persisted for validation.
    rows = [(logs[i], i, tokens[i]) for i in np.flatnonzero(val)]
    subset = validation_subset(rows, PLAN["val_pdms_size"])
    m = np.zeros(len(logs), bool)
    m[[r[1] for r in subset]] = True
    report["val_pdms"] = describe(m)
    report["val_pdms"]["sha256"] = hashlib.sha256("".join(t+"\n" for t in tokens[m]).encode()).hexdigest()
    if report["val_pdms"]["sha256"] != PLAN["val_pdms_sha256"]:
        raise ValueError("Validation cohort has changed")
    out = root / "exp/validation/selection_audit.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    out.write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
