#!/usr/bin/env python3
"""Run a single SmolVLA inference step on one frame from a local LeRobot LIBERO dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor.rename_processor import rename_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = REPO_ROOT / "checkpoints" / "smolvla_base"
DEFAULT_DATASET_ROOT = REPO_ROOT / "datasets" / "libero"
LIBERO_REPO_ID = "lerobot/libero"

# smolvla_base expects camera1/camera2/camera3; lerobot/libero uses image/image2.
LIBERO_SMOLVLA_RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CKPT,
        help=f"Directory with config.json and model.safetensors (default: {DEFAULT_CKPT})",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"Local LeRobot dataset tree for {LIBERO_REPO_ID} (default: {DEFAULT_DATASET_ROOT})",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="Dataset frame index to run inference on (default: 0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device (default: cuda if available, else cpu)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()

    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(
            f"Missing {checkpoint / 'config.json'}. Fetch weights with:\n"
            f"  hf download lerobot/smolvla_base --local-dir {DEFAULT_CKPT}"
        )

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    dataset_root.mkdir(parents=True, exist_ok=True)
    print(f"Loading dataset from {dataset_root} (repo_id={LIBERO_REPO_ID}) ...")
    dataset = LeRobotDataset(LIBERO_REPO_ID, root=dataset_root)

    if args.frame_index < 0 or args.frame_index >= len(dataset):
        raise IndexError(f"frame_index must be in [0, {len(dataset) - 1}], got {args.frame_index}")

    print(f"Loading policy from {checkpoint} on {device} ...")
    policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()

    dataset_stats = rename_stats(dataset.meta.stats, LIBERO_SMOLVLA_RENAME_MAP)
    preprocessor_overrides = {
        "device_processor": {"device": str(device)},
        "rename_observations_processor": {"rename_map": LIBERO_SMOLVLA_RENAME_MAP},
        "normalizer_processor": {
            "features": {**policy.config.input_features, **policy.config.output_features},
            "norm_map": policy.config.normalization_mapping,
            "stats": dataset_stats,
        },
    }
    # Postprocessor keeps checkpoint stats (6-D action). LIBERO labels are 7-D; do not override
    # unnormalizer stats with dataset_stats or shapes mismatch on unnormalize.
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        checkpoint,
        preprocessor_overrides=preprocessor_overrides,
    )

    frame = dict(dataset[args.frame_index])
    batch = preprocess(frame)

    with torch.inference_mode():
        action = postprocess(policy.select_action(batch))

    print(f"dataset.root: {dataset.root}")
    print(f"frame_index: {args.frame_index}")
    print(f"action shape: {tuple(action.shape)}")
    print(f"action: {action}")


if __name__ == "__main__":
    main()