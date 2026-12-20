"""Common time pools and two controls. This module never writes manifests."""
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.features.extract_behavior import deduplicate

CONFIG = Path(__file__).resolve().parents[2] / "configs/selection.json"
PLAN = json.loads(CONFIG.read_text())


def budget_count(n, percent):
    return (n * percent + 50) // 100


def pool_mask(logs, times_us, gap_s, tolerance_us=0):
    """Work only on rows of one split. Allow a fixed sensor timestamp tolerance."""
    if len(logs) != len(times_us) or not 0 <= tolerance_us < round(gap_s * 1e6):
        raise ValueError("Bad interval or mismatched rows")
    return deduplicate(logs, times_us, gap_s - tolerance_us / 1e6)


def training_pools(logs, times_us, train_mask, plan=PLAN):
    """Global row masks, shared by all methods before any scoring or random draw."""
    idx = np.flatnonzero(train_mask)
    if len(idx) != plan["train_size"]:
        raise ValueError("Unexpected training count")
    pools = {}
    for b in plan["budgets"]:
        percent = b["percent"]
        target = budget_count(len(idx), percent)
        keep = pool_mask(logs[idx], times_us[idx], b["gap_s"], plan["tolerance_us"])
        n = int(keep.sum())
        # One row of slack for rounding half of an odd number upward.
        if n != b["pool_size"] or n + 1 < 2 * target or target <= plan["seed_size"]:
            raise ValueError(f"Revisit pool or budget at {percent}%")
        pools[percent] = np.zeros(len(logs), dtype=bool)
        pools[percent][idx] = keep
    return pools


def shared_seed(pools, seed, size=PLAN["seed_size"]):
    """Draw once per replicate, from the intersection so every pool contains it."""
    common = np.logical_and.reduce(list(pools.values()))
    eligible = np.flatnonzero(common)
    if not 0 < size <= len(eligible):
        raise ValueError("Insufficient common seed candidates")
    mask = np.zeros_like(common, dtype=bool)
    rng = np.random.default_rng([seed, 0])
    mask[rng.choice(eligible, size, replace=False)] = True
    return mask


def proportional_counts(counts, total):
    """Largest remainder allocation, breaking ties in the caller's sorted log order."""
    counts = np.asarray(counts, dtype=np.int64)
    n = int(counts.sum())
    if np.any(counts < 0) or total < 0 or total > n:
        raise ValueError("Not enough available rows")
    if total == 0:
        return np.zeros_like(counts)
    quotas, remainders = np.divmod(counts * total, n)
    quotas[np.argsort(-remainders, kind="stable")[:total-int(quotas.sum())]] += 1
    return quotas


def uniform_times(sorted_times, count):
    """Nearest observations to evenly spaced time-bin centers, without replacement."""
    n = len(sorted_times)
    if count < 0 or count > n or np.any(np.diff(sorted_times) < 0):
        raise ValueError("Invalid time sample")
    if not count:
        return np.empty(0, dtype=int)
    offsets = sorted_times - sorted_times[0]
    centers = (np.arange(count) + 0.5) * (offsets[-1] / count)
    right = np.searchsorted(offsets, centers).clip(0, n-1)
    left = np.maximum(right-1, 0)
    closest = np.where(centers-offsets[left] <= offsets[right]-centers, left, right)
    # Leave room for all subsequent samples even across gaps in a partial log.
    order = np.arange(count)
    return order + np.maximum.accumulate(np.clip(closest-order, 0, n-count))


def baseline(method, pool, seed_mask, total, logs, times_us, seed):
    """Both controls share the seed. Only their choice of additional rows differs."""
    if pool.dtype != bool or seed_mask.dtype != bool or (seed_mask & ~pool).any():
        raise ValueError("Expected a seed inside the common pool")
    remaining = np.flatnonzero(pool & ~seed_mask)
    need = total - int(seed_mask.sum())
    if not 0 <= need <= len(remaining):
        raise ValueError("Infeasible budget")
    selected = seed_mask.copy()
    if method == "pool_random":
        selected[np.random.default_rng([seed, 1]).choice(remaining, need, replace=False)] = True
    elif method == "uniform_time":
        rows = remaining[np.lexsort((remaining, times_us[remaining], logs[remaining]))]
        _, starts, counts = np.unique(logs[rows], return_index=True, return_counts=True)
        for start, n, q in zip(starts, counts, proportional_counts(counts, need), strict=True):
            group = rows[start:start+n]
            selected[group[uniform_times(times_us[group], q)]] = True
    else:
        raise ValueError(method)
    if selected.sum() != total or (selected & ~pool).any():
        raise RuntimeError("Budget or common pool violation")
    return selected


def validation_subset(rows, n, seed=PLAN["val_pdms_seed"]):
    """Deterministic log-proportional sampling of official validation rows (log, i, token)."""
    if n == 0 or n == len(rows):
        return list(rows)
    groups = {}
    for row in rows:
        groups.setdefault(row[0], []).append(row)
    keys = sorted(groups)
    counts = proportional_counts([len(groups[k]) for k in keys], n)
    def key(row):
        return hashlib.sha256(f"{seed}/{row[2]}".encode()).digest()
    chosen = [row for log, q in zip(keys, counts, strict=True)
              for row in sorted(groups[log], key=key)[:q]]
    return sorted(chosen)
