"""Verify the real result and output of one DLC attempt, using only the stdlib."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(directory, local=False):
    out = directory if local else directory / "output"
    if not local:
        status = read(directory / "status.json")
        require(status["result"] == "succeed" and status["exit_code"] == status["tee_exit_code"] == 0,
                f"Failed attempt: {status}")
        require((directory / "run.log").stat().st_size > 0, "Missing logs")
    env = read(out / "environment.json")
    args = env["args"]
    action = args["action"]
    require(action in {"check", "cache", "train", "eval", "val-pdms"}, "Unrecognized action")
    require(Path(args["output"]).resolve() == out.resolve(), "Attempt/output mismatch")
    summary = {"action": action, "output": str(out), "device": env["device"]}
    if action == "check":
        check = read(out / "check.json")
        require(check["shapes"]["trajectory"] == [1, 8, 3] and math.isfinite(check["loss"]),
                "Invalid forward or loss")
        summary.update(token=check["token"], loss=check["loss"])
    elif action in {"eval", "val-pdms"}:
        label = "navtrain_val" if action == "val-pdms" else "navtest"
        report = read(out / "pdms.json")
        require(report["checkpoint_sha256"] == env["checkpoint_sha256"], "Checkpoint mismatch")
        with (out / f"{label}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        n = (args["val_size"] or 18179) if action == "val-pdms" else (args["test_size"] or 12146)
        if "cohort_sha256" in report or action == "val-pdms":
            digest = hashlib.sha256("".join(row["token"]+"\n" for row in rows).encode()).hexdigest()
            require(digest == report["cohort_sha256"], "Wrong PDMS cohort")
        require(report["split"] == label and n == report["count"] == len(rows)
                == len({r["token"] for r in rows}), "Incomplete or duplicated evaluation")
        scores = [float(row["score"]) for row in rows]
        require(all(0 <= v <= 1 for v in scores) and math.isclose(sum(scores) / n, report["pdms"]),
                "Invalid PDMS summary")
        summary.update(report)
    else:
        spec, cache = read(out / "split.json"), read(out / "cache.json")
        train, val = spec["train"], spec["val"]
        n = len(train) + len(val)
        require(train and val and n == len({r[2] for r in train + val}) == cache["count"]
                and cache["bytes"] > 0 and 0 <= cache["built"] <= n, "Invalid cache counts or tokens")
        require(not {r[0] for r in train}.intersection(r[0] for r in val), "Log overlap")
        require(len(val) == (args["val_size"] or 18179), "Validation count")
        if not args["train_tokens"]:
            require(len(train) == (args["train_size"] or 85109), "Training count")
        summary.update(train=len(train), val=len(val), new_cache=cache["built"],
                       split_sha256=sha256(out / "split.json"))
        if action == "train":
            fit = read(out / "train.json")
            steps = fit["step"] - fit["start_step"]
            require(fit["batches"] == steps > 0 and fit["first_update_max_abs"] > 0
                    and math.isfinite(fit["grad_norm"]), "No valid update")
            require(all(math.isfinite(x) for x in fit["loss"].values()), "Nonfinite epoch loss")
            epoch_steps = math.ceil(len(train) / args["batch_size"])
            target = args["epochs"] * epoch_steps
            if args["max_steps"] > 0:
                target = min(target, args["max_steps"])
            require(fit["step"] == target, "Wrong step count")
            if args["max_steps"] == -1:
                require(fit["samples"] * epoch_steps == steps * len(train), "Partial epoch")
                require({"val/loss_epoch", "train/loss_epoch"} <= fit["loss"].keys(), "Missing epoch metrics")
            require((out / "metrics/version_0/metrics.csv").stat().st_size > 0, "No Lightning metrics")
            ckpt = out / "checkpoints/last.ckpt"
            require(sha256(ckpt) == fit["checkpoint_sha256"], "Checkpoint damaged or replaced")
            summary.update(step=fit["step"], checkpoint=str(ckpt), loss=fit["loss"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="DLC attempt directory, or a local --output with --local")
    parser.add_argument("--local", action="store_true", help="Only for DSW tests without the DLC wrapper")
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.local), indent=2, allow_nan=False))
