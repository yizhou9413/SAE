"""Extract CLS and mean-patch DINOv2 features for selected NAVSIM frames."""

from __future__ import annotations

import argparse
import json
import pickle
from itertools import batched, islice
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, Dinov2Model
import yaml


INPUT_WH = (448, 252)
PATCH_SIZE = 14
CAMERA_NAMES = ("CAM_F0", "CAM_L0", "CAM_R0")
SPLIT_FOLDERS = {"navtrain": "trainval", "navtest": "test"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--split", choices=sorted(SPLIT_FOLDERS), default="navtrain")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def load_split_spec(data_root: Path, split: str) -> tuple[set[str], set[str]]:
    spec_path = data_root / ".transfer" / f"{split}.yaml"
    if not spec_path.is_file():
        raise FileNotFoundError(spec_path)
    spec = yaml.load(spec_path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    if not spec.get("tokens") or not spec.get("log_names"):
        raise ValueError(f"Missing split information in {spec_path}")
    return set(spec["tokens"]), set(spec["log_names"])


def iter_selected_frames(data_root: Path, split: str) -> Iterable[dict[str, Any]]:
    token_filter, log_filter = load_split_spec(data_root, split)
    log_root = data_root / "navsim_logs" / SPLIT_FOLDERS[split]
    for log_path in sorted(log_root.glob("*.pkl")):
        if log_filter and log_path.stem not in log_filter:
            continue
        with log_path.open("rb") as stream:
            frames = pickle.load(stream)
        for frame in frames:
            if token_filter and frame.get("token") not in token_filter:
                continue
            yield frame


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def fit_view(image: Image.Image) -> Image.Image:
    """Preserve the entire scene. Native 1920x1080 frames need no padding."""
    return ImageOps.pad(image.convert("RGB"), INPUT_WH, method=Image.Resampling.BICUBIC,
                        color=(124, 116, 104))


def load_images(data_root: Path, frame: dict[str, Any], split: str) -> list[Image.Image]:
    sensor_root = data_root / "sensor_blobs" / SPLIT_FOLDERS[split]
    images: list[Image.Image] = []
    for camera_name in CAMERA_NAMES:
        camera = frame["cams"].get(camera_name)
        if camera is None:
            raise KeyError(f"missing {camera_name} in frame {frame['token']}")
        image_path = sensor_root / camera["data_path"]
        if not image_path.is_file():
            raise FileNotFoundError(f"missing sensor for {frame['token']}: {image_path}")
        with Image.open(image_path) as image:
            images.append(fit_view(image))
    return images


def extract(args: argparse.Namespace) -> dict[str, np.ndarray]:
    if args.limit < 1 or args.batch_size < 1:
        raise ValueError("--limit and --batch-size must be positive")
    data_root = args.data_root.resolve()
    weights = (args.weights or data_root / "weights" / "dinov2-large").resolve()
    device = select_device(args.device)
    processor = AutoImageProcessor.from_pretrained(weights, local_files_only=True, use_fast=False)
    model = Dinov2Model.from_pretrained(weights, local_files_only=True)
    model.to(device).eval()
    if model.config.patch_size != PATCH_SIZE or any(d % PATCH_SIZE for d in INPUT_WH):
        raise ValueError("Unexpected patch geometry")
    frames = islice(iter_selected_frames(data_root, args.split), args.limit)
    tokens, logs, indices = [], [], []
    cls_chunks: list[np.ndarray] = []
    patch_chunks: list[np.ndarray] = []
    for frame_batch in batched(frames, args.batch_size):
        for frame in frame_batch:
            tokens.append(str(frame["token"]))
            logs.append(str(frame["log_name"]))
            indices.append(int(frame["frame_idx"]))
        images = [image for frame in frame_batch for image in load_images(data_root, frame, args.split)]
        inputs = processor(images=images, return_tensors="pt", do_resize=False, do_center_crop=False)
        if tuple(inputs["pixel_values"].shape[-2:]) != INPUT_WH[::-1]:
            raise ValueError("Unexpected processor crop or resize")
        inputs = {name: value.to(device) for name, value in inputs.items()}
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state
        if hidden.shape[1] != 1 + (INPUT_WH[0] // PATCH_SIZE) * (INPUT_WH[1] // PATCH_SIZE):
            raise ValueError(f"Unexpected number of visual tokens: {hidden.shape}")
        cls = hidden[:, 0].reshape(len(frame_batch), len(CAMERA_NAMES), -1)
        patch_mean = hidden[:, 1:].mean(dim=1).reshape(len(frame_batch), len(CAMERA_NAMES), -1)
        cls_chunks.append(cls.cpu().numpy().astype(np.float16))
        patch_chunks.append(patch_mean.cpu().numpy().astype(np.float16))
        if len(tokens) % 100 == 0:
            print(f"processed {len(tokens)}", flush=True)
    if not tokens or len(set(tokens)) != len(tokens):
        raise RuntimeError("Missing or duplicated frames")
    if len(tokens) != min(args.limit, len(load_split_spec(data_root, args.split)[0])):
        raise RuntimeError("Incomplete split")
    if not all(np.isfinite(chunk).all() for chunk in cls_chunks + patch_chunks):
        raise FloatingPointError("Nonfinite image features")
    return {
        "tokens": np.asarray(tokens),
        "log_names": np.asarray(logs),
        "frame_indices": np.asarray(indices, dtype=np.int32),
        "camera_names": np.asarray(CAMERA_NAMES),
        "cls_features": np.concatenate(cls_chunks, axis=0),
        "patch_mean_features": np.concatenate(patch_chunks, axis=0),
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = extract(args)
    metadata = {
        "split": args.split,
        "num_frames": int(len(arrays["tokens"])),
        "input_wh": list(INPUT_WH),
        "resize": "aspect_preserving_bicubic_pad",
        "do_center_crop": False,
        "patch_size": PATCH_SIZE,
        "patch_grid_wh": [d // PATCH_SIZE for d in INPUT_WH],
        "camera_names": list(CAMERA_NAMES),
        "hidden_size": int(arrays["cls_features"].shape[-1]),
        "dtype": str(arrays["cls_features"].dtype),
        "device": str(select_device(args.device)),
    }
    np.savez(output, **arrays, metadata=np.asarray(json.dumps(metadata)))
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"output": str(output), **metadata}, indent=2))


if __name__ == "__main__":
    main()
