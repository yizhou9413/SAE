"""Check the local NAVSIM installation and current-frame sensor contract."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from types import SimpleNamespace
from pathlib import Path


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    default_data_root = project_root.parents[2] / "dataset" / "gac_sim" / "users" / "zhouyi" / "SAE"
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("OPENSCENE_DATA_ROOT", default_data_root)))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = args.data_root.resolve()
    project_root = Path(__file__).resolve().parents[2]
    report: dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "data_root": str(data_root),
        "navsim_root": str(project_root / "navsim"),
        "nuplan_root": str(project_root / "nuplan-devkit"),
        "errors": [],
    }
    errors = report["errors"]
    assert isinstance(errors, list)

    for package_root in (project_root / "navsim", project_root / "nuplan-devkit"):
        if not package_root.is_dir():
            errors.append(f"missing source tree: {package_root}")
        elif str(package_root) not in sys.path:
            sys.path.insert(0, str(package_root))

    try:
        import torch

        report["torch"] = torch.__version__
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["cuda_devices"] = torch.cuda.device_count()
        report["cuda_names"] = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    except Exception as error:
        errors.append(f"torch check failed: {error}")

    try:
        importlib.import_module("navsim")
        importlib.import_module("nuplan")
        from navsim.agents.transfuser.transfuser_agent import TransfuserAgent

        sensor_config = TransfuserAgent.get_sensor_config(SimpleNamespace(_config=SimpleNamespace(latent=False)))
        sensors_at_current = sensor_config.get_sensors_at_iteration(3)
        expected_sensors = ["cam_f0", "cam_l0", "cam_r0", "lidar_pc"]
        report["sensor_config"] = vars(sensor_config)
        report["sensors_at_iteration_3"] = sensors_at_current
        if sensors_at_current != expected_sensors:
            errors.append(f"unexpected current-frame sensors: {sensors_at_current}")
    except Exception as error:
        errors.append(f"NAVSIM import or sensor check failed: {type(error).__name__}: {error}")

    required_paths = [
        data_root / "maps",
        data_root / "navsim_logs" / "trainval",
        data_root / "sensor_blobs" / "trainval",
        data_root / "weights" / "dinov2-large" / "config.json",
        data_root / "weights" / "dinov2-large" / "model.safetensors",
    ]
    report["required_paths"] = {str(path): path.exists() for path in required_paths}
    errors.extend(f"missing data path: {path}" for path in required_paths if not path.exists())

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
