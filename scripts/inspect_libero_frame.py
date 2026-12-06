#!/usr/bin/env python3
"""Inspect raw lerobot/libero frame fields before any policy preprocessing."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = REPO_ROOT / "datasets" / "libero"
LIBERO_REPO_ID = "lerobot/libero"

METADATA_KEYS = (
    "task",
    "task_index",
    "episode_index",
    "frame_index",
    "timestamp",
    "index",
)
IMAGE_KEYS = ("observation.images.image", "observation.images.image2")
TENSOR_FEATURE_KEYS = ("observation.state", "action")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"Local LeRobot dataset tree (default: {DEFAULT_DATASET_ROOT})",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="Global dataset frame index (default: 0)",
    )
    parser.add_argument(
        "--save-images",
        type=Path,
        default=None,
        help="Optional directory to save camera PNGs for this frame",
    )
    parser.add_argument(
        "--print-values",
        action="store_true",
        help="Print full small tensors (state, action); default is shapes and stats only",
    )
    return parser.parse_args()


def as_tensor(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    return torch.as_tensor(value)


def summarize_image(key: str, value) -> None:
    t = as_tensor(value)
    if t.ndim == 4:
        t = t[0]
    chw = t.shape[0] == 3 and t.ndim == 3
    flat = t.float()
    print(
        f"{key}: shape={tuple(t.shape)}, dtype={t.dtype}, "
        f"layout={'CHW' if chw else 'HWC or other'}, "
        f"min={flat.min().item():.4f}, max={flat.max().item():.4f}, mean={flat.mean().item():.4f}"
    )


def tensor_for_display(t: torch.Tensor) -> torch.Tensor:
    x = t.detach().cpu()
    if x.ndim == 2:
        return x[0]
    return x


def save_image(path: Path, value) -> None:
    from torchvision.utils import save_image

    t = as_tensor(value)
    if t.ndim == 4:
        t = t[0]
    if t.dtype == torch.uint8:
        t = t.float() / 255.0
    elif t.max() > 1.0:
        t = t.float() / 255.0
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(t.clamp(0.0, 1.0), path)


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    dataset_root.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from {dataset_root} (repo_id={LIBERO_REPO_ID}) ...")
    dataset = LeRobotDataset(LIBERO_REPO_ID, root=dataset_root)
    print(f"dataset.root: {dataset.root}")
    print(f"total_frames: {len(dataset)}")

    idx = args.frame_index
    if idx < 0 or idx >= len(dataset):
        raise IndexError(f"frame_index must be in [0, {len(dataset) - 1}], got {idx}")

    frame = dict(dataset[idx])
    print(f"\n=== frame_index {idx} (raw, no policy preprocessing) ===\n")

    print("--- metadata ---")
    for key in METADATA_KEYS:
        if key in frame:
            print(f"{key}: {frame[key]!r}")

    print("\n--- images ---")
    for key in IMAGE_KEYS:
        if key in frame:
            summarize_image(key, frame[key])

    print("\n--- vector features ---")
    for key in TENSOR_FEATURE_KEYS:
        if key not in frame:
            continue
        t = as_tensor(frame[key])
        print(f"{key}: shape={tuple(t.shape)}, dtype={t.dtype}")
        if args.print_values:
            print(tensor_for_display(t))
        else:
            flat = tensor_for_display(t).float()
            print(f"  min={flat.min().item():.4f}, max={flat.max().item():.4f}, values={flat.tolist()}")

    extra = sorted(set(frame) - set(METADATA_KEYS) - set(IMAGE_KEYS) - set(TENSOR_FEATURE_KEYS))
    if extra:
        print("\n--- other keys ---")
        for key in extra:
            val = frame[key]
            if isinstance(val, torch.Tensor):
                print(f"{key}: shape={tuple(val.shape)}, dtype={val.dtype}")
            else:
                print(f"{key}: {type(val).__name__} = {val!r}")

    if args.save_images is not None:
        out = args.save_images.expanduser().resolve()
        print(f"\n--- saving images to {out} ---")
        for key in IMAGE_KEYS:
            if key in frame:
                stem = key.split(".")[-1]
                save_image(out / f"frame_{idx:06d}_{stem}.png", frame[key])
                print(f"  wrote frame_{idx:06d}_{stem}.png")


if __name__ == "__main__":
    main()