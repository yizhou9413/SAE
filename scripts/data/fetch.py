"""Resume direct downloads using the pinned manifests in the dataset directory."""

import concurrent.futures
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

root = Path(sys.argv[1]).resolve()
work = root / ".transfer"
done = work / "done"
done.mkdir(exist_ok=True)

def verify(path, item):
    if not path.exists() or path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as stream:
        if "lfs" in item:
            return hashlib.file_digest(stream, "sha256").hexdigest() == item["lfs"]["sha256"]
        return hashlib.sha1(f"blob {item['size']}\0".encode() + stream.read()).hexdigest() == item["blobId"]

def fetch(job):
    repo, item = job
    name = item["rfilename"]
    target = root / "weights" / repo.split("/")[-1] / name
    archive = repo.startswith("datasets/")
    label = Path(name).name if archive else target.parent.name + "-" + name
    marker = done / label
    if marker.exists() and (archive or verify(target, item)):
        return
    tmp = work / (label + ".part")
    url = f"https://hf-mirror.com/{repo}/resolve/main/{name}"
    for attempt in range(12):
        if tmp.exists() and tmp.stat().st_size >= item["size"]:
            if verify(tmp, item):
                break
            tmp.unlink()
        result = subprocess.run(["curl", "-q", "--noproxy", "*", "-fsSL", "--connect-timeout", "20",
                                 "--speed-limit", "8192", "--speed-time", "90", "-C", "-",
                                 "-o", str(tmp), url])
        if result.returncode == 0 and verify(tmp, item):
            break
        if result.returncode == 33:
            tmp.unlink(missing_ok=True)
        print("retry", label, attempt, flush=True)
        time.sleep(min(60, 2**attempt))
    else:
        raise RuntimeError(label)
    if archive:
        if "navhard" in name:
            directory, opts = root, []
        else:
            directory = root / ("navsim_logs" if "metadata" in name else "sensor_blobs")
            opts = ["--strip-components=2"]
        subprocess.run(["tar", "--no-same-owner", "--no-same-permissions", "-xzf", str(tmp),
                        "-C", str(directory)] + opts, check=True)
        tmp.unlink()
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp.replace(target)
    marker.write_text(json.dumps(item))
    print("verified", label, flush=True)

jobs = []
for repo in ("timm/resnet34.a1_in1k", "facebook/dinov2-large", "datasets/OpenDriveLab/OpenScene"):
    db = json.loads((work / (repo.split("/")[-1] + ".json")).read_text())
    items = {item["rfilename"]: item for item in db["siblings"]}
    if repo.startswith("datasets/"):
        names = ["openscene-v1.1/openscene_metadata_test.tgz"]
        names += [f"navsim-v2/navsim_v2.2_navhard_two_stage_{part}.tar.gz"
                  for part in ("scene_pickles", "curr_sensors", "hist_sensors")]
        names += [f"openscene-v1.1/openscene_sensor_test_{kind}/openscene_sensor_test_{kind}_{index}.tgz"
                  for index in range(32) for kind in ("camera", "lidar")]
    else:
        names = [key for key in ("config.json", "preprocessor_config.json", "model.safetensors") if key in items]
    jobs.extend((repo, items[name]) for name in names)

print(len(jobs), "items", sum(item["size"] for _, item in jobs), "bytes", flush=True)
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    list(pool.map(fetch, jobs))
print("complete")
