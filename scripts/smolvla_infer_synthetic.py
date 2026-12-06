#!/usr/bin/env python3
"""Run one SmolVLA inference step on synthetic observations (black images, custom state, task text)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = REPO_ROOT / "checkpoints" / "smolvla_base"
DEFAULT_TASK = "Pick up the red cube"
DEFAULT_STATE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CKPT,
        help=f"Policy directory (default: {DEFAULT_CKPT})",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=DEFAULT_TASK,
        help=f"Language instruction (default: {DEFAULT_TASK!r})",
    )
    parser.add_argument(
        "--state",
        type=float,
        nargs=6,
        default=DEFAULT_STATE,
        metavar="D",
        help="observation.state vector (6 floats for smolvla_base)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device (default: cuda if available, else cpu)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducible flow-matching noise",
    )
    return parser.parse_args()


def image_keys_from_policy(policy: SmolVLAPolicy) -> list[str]:
    keys = list(policy.config.image_features)
    if not keys:
        raise ValueError("Policy config has no image input features.")
    return keys


def black_image(height: int, width: int) -> torch.Tensor:
    """CHW float32 in [0, 1], all zeros."""
    return torch.zeros(3, height, width, dtype=torch.float32)


def build_synthetic_frame(
    policy: SmolVLAPolicy,
    *,
    task: str,
    state: list[float],
) -> dict:
    state_dim = policy.config.input_features["observation.state"].shape[0]
    if len(state) != state_dim:
        raise ValueError(f"--state must have {state_dim} values for this checkpoint, got {len(state)}")

    frame: dict = {
        "task": task,
        "observation.state": torch.tensor(state, dtype=torch.float32),
    }

    for key in image_keys_from_policy(policy):
        feat = policy.config.input_features[key]
        if len(feat.shape) != 3 or feat.shape[0] != 3:
            raise ValueError(f"Expected RGB CHW feature for {key}, got shape {feat.shape}")
        _, height, width = feat.shape
        frame[key] = black_image(height, width)

    return frame


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()

    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(
            f"Missing {checkpoint / 'config.json'}. Fetch weights with:\n"
            f"  hf download lerobot/smolvla_base --local-dir {DEFAULT_CKPT}"
        )

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    print(f"Loading policy from {checkpoint} on {device} ...")
    policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()

    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        checkpoint,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "rename_observations_processor": {"rename_map": {}},
        },
    )

    frame = build_synthetic_frame(policy, task=args.task, state=list(args.state))
    print(f"task: {args.task!r}")
    print(f"observation.state: {frame['observation.state'].tolist()}")
    for key in image_keys_from_policy(policy):
        img = frame[key]
        print(f"{key}: shape={tuple(img.shape)}, max={img.max().item():.4f}")

    batch = preprocess(frame)

    with torch.inference_mode():
        # action = postprocess(policy.select_action(batch)) # Produces a single action
        action = postprocess(policy.predict_action_chunk(batch)) # Produces a chunk of actions

    print(f"action shape: {tuple(action.shape)}")
    print(f"action: {action}")


if __name__ == "__main__":
    main()