"""Import only official navtrain current frames from verified per-log archives."""

import concurrent.futures
import hashlib
import json
import pickle
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path

root, source = [Path(arg).resolve() for arg in sys.argv[1:3]]
work = root / ".transfer"
output = root / "sensor_blobs/trainval"
done = work / "train"
done.mkdir(exist_ok=True)
logs, tokens = (set(re.findall(r"^\s*-\s*['\"]?([\w.-]+)", part, re.M))
                for part in (work / "navtrain.yaml").read_text().split("tokens:"))
assert len(logs) == 1192 and len(tokens) > 100000

def unpack(log):
    record = done / (log + ".json")
    if record.exists() and (output / log).is_dir():
        return json.loads(record.read_text())["frames"]
    with (root / "navsim_logs/trainval" / (log + ".pkl")).open("rb") as stream:
        frames = [frame for frame in pickle.load(stream) if frame["token"] in tokens]
    expected = set()
    for frame in frames:
        expected.add(frame["lidar_path"])
        expected.update(cam["data_path"] for cam in frame["cams"].values())
    assert frames and all(path.startswith(log + "/") and ".." not in path.split("/") for path in expected)
    archive = source / (log + ".tar")
    tmp = work / (log + ".tar.part")
    for attempt in range(5):
        try:
            info = json.loads(archive.with_suffix(".tar.json").read_text())
            shutil.copyfile(archive, tmp)
            with tmp.open("rb") as stream:
                if tmp.stat().st_size != info["size"] or hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                    raise OSError("bad checksum")
            break
        except (OSError, ValueError) as error:
            print("retry", log, error, flush=True)
            time.sleep(2**attempt)
    else:
        raise OSError(log)
    with tarfile.open(tmp) as data:
        for member in data:
            name = member.name.removeprefix("./")
            if name not in expected or not member.isfile() or not member.size:
                continue
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with data.extractfile(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            expected.remove(name)
    tmp.unlink()
    if expected:
        raise ValueError((log, len(expected), sorted(expected)[:2]))
    record.write_text(json.dumps(dict(info, frames=len(frames))))
    return len(frames)

total = 0
failed = []
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    tasks = {pool.submit(unpack, log): log for log in sorted(logs)}
    for count, task in enumerate(concurrent.futures.as_completed(tasks), 1):
        try:
            total += task.result()
        except Exception as error:
            failed.append(tasks[task])
            print("failed", tasks[task], repr(error), flush=True)
        if count <= 5 or count % 25 == 0:
            print(count, total, len(failed), flush=True)
        if count == 10 and len(failed) == count:
            pool.shutdown(wait=False, cancel_futures=True)
            break
print("frames", total, "expected", len(tokens), "failures", len(failed))
assert total == len(tokens) and not failed
