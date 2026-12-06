#!/usr/bin/env python3
"""Build a LeRobot dataset from IK trajectory JSON (e.g. circle_ik_chunk_50.json).

Each input file supplies one demonstration: joint_chunk rows become per-frame
observation.state and action (absolute joint targets, matching play_vla_actions.py).
Constant RGB images are written to the three camera keys expected by smolvla_base.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION, OBS_STATE

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    REPO_ROOT.parent / "so101_ws" / "experimental_results" / "circle_ik_chunk_50.json"
)
DEFAULT_ROOT = REPO_ROOT.parent / "artifacts" / "datasets" / "shape_tracing_v1"
DEFAULT_REPO_ID = "local/shape_tracing_v1"
DEFAULT_TASK = "Move the gripper in a circle"
DEFAULT_FPS = 30
DEFAULT_IMAGE_SIZE = 256
SMOLVLA_CAMERA_KEYS = (
    "observation.images.camera1",
    "observation.images.camera2",
    "observation.images.camera3",
)
DEFAULT_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        dest="inputs",
        metavar="JSON",
        help="IK export JSON (repeat for multiple episodes). "
        f"Default: {DEFAULT_INPUT}",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help=f"Language instruction for all inputs unless JSON contains 'task'. "
        f"Default: {DEFAULT_TASK!r}",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_REPO_ID,
        help=f"LeRobot dataset repo id (default: {DEFAULT_REPO_ID})",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"Dataset directory (default: {DEFAULT_ROOT})",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_FPS,
        help=f"Recording fps (default: {DEFAULT_FPS})",
    )
    parser.add_argument(
        "--duplicate-episodes",
        type=int,
        default=1,
        metavar="N",
        help="Repeat each input trajectory N times (useful for overfit / feasibility gate)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        metavar="PX",
        help=f"Square RGB side length for all cameras (default: {DEFAULT_IMAGE_SIZE})",
    )
    parser.add_argument(
        "--image-path",
        type=Path,
        default=None,
        help="Optional PNG/JPEG used for every frame and camera (default: solid black)",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append episodes to an existing dataset at --root (LeRobotDataset.resume)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove --root if it exists before creating a new dataset",
    )
    parser.add_argument(
        "--use-videos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Store images as MP4 episodes (default: true)",
    )
    return parser.parse_args()


def load_ik_json(path: Path) -> tuple[np.ndarray, list[str], str | None]:
    payload = json.loads(path.read_text())
    if "joint_chunk" not in payload:
        raise ValueError(f"{path}: missing 'joint_chunk'")
    chunk = np.asarray(payload["joint_chunk"], dtype=np.float32)
    if chunk.ndim != 2 or chunk.shape[1] != 6:
        raise ValueError(
            f"{path}: joint_chunk must have shape (T, 6), got {chunk.shape}"
        )
    names = payload.get("joint_names", DEFAULT_JOINT_NAMES)
    if len(names) != chunk.shape[1]:
        raise ValueError(
            f"{path}: joint_names length {len(names)} != action dim {chunk.shape[1]}"
        )
    task_in_json = payload.get("task")
    if isinstance(task_in_json, str):
        task_in_json = task_in_json.strip() or None
    else:
        task_in_json = None
    return chunk, list(names), task_in_json


def constant_image(
    size: int,
    image_path: Path | None,
) -> np.ndarray:
    if image_path is None:
        return np.zeros((size, size, 3), dtype=np.uint8)
    try:
        from PIL import Image
    except ImportError as exc:
        raise SystemExit(
            "Pillow is required for --image-path. Install with: pip install pillow"
        ) from exc
    img = Image.open(image_path).convert("RGB")
    img = img.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def smolvla_features(joint_names: list[str], image_size: int) -> dict:
    image_feat = {
        "dtype": "image",
        "shape": (image_size, image_size, 3),
        "names": ["height", "width", "channel"],
    }
    vector = {
        "dtype": "float32",
        "shape": (6,),
        "names": joint_names,
    }
    return {
        ACTION: vector,
        OBS_STATE: vector.copy(),
        **{key: image_feat.copy() for key in SMOLVLA_CAMERA_KEYS},
    }


def add_trajectory_frames(
    dataset: LeRobotDataset,
    chunk: np.ndarray,
    task: str,
    image: np.ndarray,
) -> int:
    for row in chunk:
        frame = {
            ACTION: row.copy(),
            OBS_STATE: row.copy(),
            "task": task,
        }
        for key in SMOLVLA_CAMERA_KEYS:
            frame[key] = image
        dataset.add_frame(frame)
    return len(chunk)


def main() -> int:
    args = parse_args()
    inputs = args.inputs if args.inputs else [DEFAULT_INPUT]
    for path in inputs:
        path = path.expanduser().resolve()
        if not path.is_file():
            print(f"Input not found: {path}", file=sys.stderr)
            return 1

    root = args.root.expanduser().resolve()
    default_task = args.task if args.task is not None else DEFAULT_TASK

    trajectories: list[tuple[Path, np.ndarray, list[str], str]] = []
    for path in inputs:
        path = path.expanduser().resolve()
        chunk, joint_names, task_from_json = load_ik_json(path)
        task = task_from_json or default_task
        trajectories.append((path, chunk, joint_names, task))

    joint_names = trajectories[0][2]
    for _, chunk, names, _ in trajectories[1:]:
        if names != joint_names:
            print(
                "Warning: joint_names differ across inputs; using names from first file.",
                file=sys.stderr,
            )
            break

    image = constant_image(args.image_size, args.image_path)
    features = smolvla_features(joint_names, args.image_size)

    if args.append:
        if not root.is_dir():
            print(f"--append requires existing dataset at {root}", file=sys.stderr)
            return 1
        dataset = LeRobotDataset.resume(repo_id=args.repo_id, root=root)
    else:
        if root.exists():
            if not args.overwrite:
                print(
                    f"Dataset root already exists: {root}\n"
                    "Use --overwrite or --append.",
                    file=sys.stderr,
                )
                return 1
            shutil.rmtree(root)
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id,
            fps=args.fps,
            root=root,
            features=features,
            robot_type="so101_follower",
            use_videos=args.use_videos,
            image_writer_threads=4,
        )

    total_frames = 0
    total_episodes = 0
    for path, chunk, _, task in trajectories:
        for dup in range(args.duplicate_episodes):
            n = add_trajectory_frames(dataset, chunk, task, image)
            dataset.save_episode()
            total_frames += n
            total_episodes += 1
            label = path.name
            if args.duplicate_episodes > 1:
                label = f"{label} (copy {dup + 1}/{args.duplicate_episodes})"
            print(f"Saved episode: {label} — {n} frames, task={task!r}")

    dataset.finalize()
    print(
        f"Done. root={root}, repo_id={args.repo_id!r}, "
        f"episodes={total_episodes}, frames={total_frames}"
    )
    print(
        "Train example:\n"
        f"  lerobot-train --policy.path=lerobot/smolvla_base "
        f"--dataset.repo_id={args.repo_id} --dataset.root={root} ..."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())