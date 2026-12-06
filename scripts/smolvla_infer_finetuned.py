#!/usr/bin/env python3
"""Run one SmolVLA inference step using a fine-tuned checkpoint under outputs/train/.

Language conditioning: pass any instruction with ``--task`` (same field as training ``task``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from smolvla_infer_synthetic import build_synthetic_frame, image_keys_from_policy  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = (
    REPO_ROOT
    / "outputs"
    / "train"
    / "so101_smolvla_circle_gate"
    / "checkpoints"
    / "last"
    / "pretrained_model"
)
DEFAULT_IK_JSON = (
    REPO_ROOT.parent / "so101_ws" / "experimental_results" / "circle_ik_chunk_50.json"
)
DEFAULT_TASK = "Move the gripper in a circle"
# Circle demo initial joints (joint_chunk[0]); used if --ik-json is missing.
DEFAULT_STATE = [
    -0.3209014739958465,
    -1.6812174604409433,
    0.9183120122951087,
    0.7364251366033316,
    0.4393996285030955,
    0.0,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CKPT,
        help=f"Fine-tuned policy dir (pretrained_model); default: {DEFAULT_CKPT}",
    )
    parser.add_argument(
        "--ik-json",
        type=Path,
        default=DEFAULT_IK_JSON,
        help=f"Optional IK export; joint_chunk[0] used as default --state (default: {DEFAULT_IK_JSON})",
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
        default=None,
        metavar="D",
        help="observation.state (6 floats). Default: joint_chunk[0] from --ik-json",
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
    parser.add_argument(
        "--compare-ik-json",
        type=Path,
        default=None,
        metavar="JSON",
        help="If set, compare predicted chunk to joint_chunk in this file (MSE per step)",
    )
    return parser.parse_args()


def initial_state_from_ik(path: Path) -> list[float]:
    payload = json.loads(path.read_text())
    row = payload["joint_chunk"][0]
    return [float(x) for x in row]


def compare_to_ik_reference(pred: torch.Tensor, ik_path: Path) -> None:
    """pred: (1, T, 6) or (T, 6) after postprocess."""
    if pred.ndim == 3:
        pred = pred[0]
    ref = torch.tensor(json.loads(ik_path.read_text())["joint_chunk"], dtype=torch.float32)
    n = min(pred.shape[0], ref.shape[0])
    diff = pred[:n] - ref[:n]
    mse = (diff**2).mean().item()
    print(f"IK reference: {ik_path}")
    print(f"compare steps: {n}, MSE (joint space): {mse:.6f}")


def resolve_state(args: argparse.Namespace) -> list[float]:
    if args.state is not None:
        return list(args.state)
    ik = args.ik_json.expanduser().resolve()
    if ik.is_file():
        return initial_state_from_ik(ik)
    return list(DEFAULT_STATE)


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()

    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(
            f"Missing {checkpoint / 'config.json'}. Train first or pass --checkpoint.\n"
            f"Expected default: {DEFAULT_CKPT}"
        )

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    state = resolve_state(args)

    print(f"Loading fine-tuned policy from {checkpoint} on {device} ...")
    policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()

    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        checkpoint,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "rename_observations_processor": {"rename_map": {}},
        },
    )

    frame = build_synthetic_frame(policy, task=args.task, state=state)
    print(f"task: {args.task!r}")
    print(f"observation.state: {frame['observation.state'].tolist()}")
    for key in image_keys_from_policy(policy):
        img = frame[key]
        print(f"{key}: shape={tuple(img.shape)}, max={img.max().item():.4f}")

    batch = preprocess(frame)

    with torch.inference_mode():
        action = postprocess(policy.predict_action_chunk(batch))

    print(f"action shape: {tuple(action.shape)}")
    print(f"action: {action}")

    if args.compare_ik_json is not None:
        compare_path = args.compare_ik_json.expanduser().resolve()
        if not compare_path.is_file():
            raise FileNotFoundError(f"--compare-ik-json not found: {compare_path}")
        compare_to_ik_reference(action, compare_path)


if __name__ == "__main__":
    main()