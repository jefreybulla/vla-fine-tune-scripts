#!/usr/bin/env python3
"""Inference-sample variance study for fine-tuned SmolVLA checkpoints.

Flow matching starts from Gaussian noise, so the same (task, state) gives a different action chunk per
noise draw. This script samples N chunks per prompt (default 50) with *explicit, seeded* noise
(``predict_action_chunk(noise=...)``) and reports the spread of:

* joint MSE against the matching IK reference and against the *other* shape's reference,
* the chunk itself (mean per-step std across samples; mean pairwise MSE between samples),
* nearest-reference routing (does each sample land closer to the circle or the square reference?).

The same N seeds are reused for every prompt (common random numbers), so differences between prompts
can be tested *paired* by seed: ``frac_worse_than_ref`` is the fraction of seeds where a prompt's MSE
exceeds the canonical prompt's MSE for the same noise draw.

Suites (``--suite``):
  v6    shared-q0 circle+square checkpoint (training_6): canonical, cross-task, paraphrase prompts.
  run1  circle-only checkpoint (training_1): the four prompts from inference_error_training_1.md.

Outputs (``--out-dir``): ``results.json`` (all statistics + per-seed MSEs), ``chunks.npz`` (raw
postprocessed chunks, shape (N, T, 6) per condition, for later FK / Frechet metrics), ``summary.md``.

Example:
  python3 scripts/inference_noise_study.py --suite v6 --n-samples 50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from smolvla_infer_synthetic import build_synthetic_frame  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
IK_DIR = REPO_ROOT.parent / "so101_ws" / "experimental_results"
CKPT_ROOT = REPO_ROOT / "outputs" / "train"

CIRCLE_JSON = IK_DIR / "circle_ik_chunk_50.json"
SQUARE_JSON = IK_DIR / "square_corner_ik_chunk_50.json"


@dataclass(frozen=True)
class Condition:
    label: str  # short id used in tables / npz keys
    prompt: str
    own_ref: str  # "circle" | "square": the shape this prompt is meant to produce
    canonical: bool = False  # training string; paired comparisons are made against it


V6_TRAIN_CIRCLE = "Move the gripper along a circular path"
V6_TRAIN_SQUARE = "Move the gripper along a square path"

SUITES: dict[str, dict] = {
    "v6": {
        "checkpoint": CKPT_ROOT / "so101_smolvla_shape_v6" / "checkpoints" / "last" / "pretrained_model",
        "conditions": [
            Condition("circle/canonical", V6_TRAIN_CIRCLE, "circle", canonical=True),
            Condition("circle/para1", "Move in circular path", "circle"),
            Condition("circle/para2", "Move the arm in a circle", "circle"),
            Condition("square/canonical", V6_TRAIN_SQUARE, "square", canonical=True),
            Condition("square/para1", "Move in square path", "square"),
            Condition("square/para2", "Move the arm in a square", "square"),
        ],
    },
    "run1": {
        "checkpoint": CKPT_ROOT / "so101_smolvla_circle_gate" / "checkpoints" / "last" / "pretrained_model",
        "conditions": [
            Condition("circle/canonical", "Move the gripper in a circle", "circle", canonical=True),
            Condition("circle/trace", "Trace a circle", "circle"),
            Condition("circle/arm", "Move the arm in a circle", "circle"),
            Condition("offtask/cube", "Pick up the red cube", "circle"),
        ],
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", choices=sorted(SUITES), default="v6")
    p.add_argument("--checkpoint", type=Path, default=None, help="Override the suite's checkpoint dir")
    p.add_argument("--n-samples", type=int, default=50, help="Noise draws per prompt (default 50)")
    p.add_argument("--seed-base", type=int, default=0, help="Seeds are seed_base .. seed_base+N-1")
    p.add_argument(
        "--extra-prompt",
        action="append",
        default=[],
        metavar="'label|prompt|circle|square'",
        help="Add a condition (repeatable); last field is the reference the prompt should produce",
    )
    p.add_argument("--circle-json", type=Path, default=CIRCLE_JSON)
    p.add_argument("--square-json", type=Path, default=SQUARE_JSON)
    p.add_argument(
        "--state",
        type=float,
        nargs=6,
        default=None,
        help="observation.state (default: joint_chunk[0] of the circle JSON = shared q0)",
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out-dir", type=Path, default=None, help="default: project/deliverables/noise_study/<suite>")
    return p.parse_args()


def load_chunk(path: Path) -> np.ndarray:
    return np.asarray(json.loads(path.read_text())["joint_chunk"], dtype=np.float64)


def mse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mean squared error over the last two axes (T, 6); leading axes are broadcast."""
    n = min(a.shape[-2], b.shape[-2])
    return ((a[..., :n, :] - b[..., :n, :]) ** 2).mean(axis=(-2, -1))


def describe(x: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        "min": float(x.min()),
        "p05": float(np.percentile(x, 5)),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "max": float(x.max()),
        "cv": float(x.std(ddof=1) / x.mean()) if len(x) > 1 and x.mean() > 0 else float("nan"),
    }


def sample_chunks(
    policy: SmolVLAPolicy, preprocess, postprocess, *, task: str, state: list[float], seeds: list[int], device
) -> np.ndarray:
    """Return (N, T, 6) postprocessed chunks, one per seed, using explicit seeded noise."""
    frame = build_synthetic_frame(policy, task=task, state=state)
    cfg = policy.config
    out = []
    for seed in seeds:
        # Fresh generator per seed => the same noise tensor for every prompt (common random numbers).
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, dtype=torch.float32)
        policy.reset()  # clear observation/action queues so calls are independent
        batch = preprocess(dict(frame))  # preprocess may mutate; give it a shallow copy each time
        with torch.inference_mode():
            action = postprocess(policy.predict_action_chunk(batch, noise=noise.to(device)))    # inference
        out.append(action[0].detach().float().cpu().numpy())
    return np.stack(out)


def analyse_condition(
    chunks: np.ndarray, refs: dict[str, np.ndarray], own: str, canon_own_mse: np.ndarray | None
) -> dict:
    other = "square" if own == "circle" else "circle"
    mse_own = mse(chunks, refs[own])
    mse_other = mse(chunks, refs[other])
    n = len(chunks)

    # Intrinsic spread of the chunk distribution, independent of any reference.
    per_step_std = chunks.std(axis=0, ddof=1)  # (T, 6)
    diff = chunks[:, None] - chunks[None]  # (N, N, T, 6)
    pair = (diff**2).mean(axis=(-2, -1))
    pairwise = pair[np.triu_indices(n, k=1)]
    # Mean chunk vs reference: separates systematic bias from sample noise.
    mean_chunk = chunks.mean(axis=0)

    res = {
        "n": n,
        "own_ref": own,
        "mse_own_ref": describe(mse_own),
        "mse_other_ref": describe(mse_other),
        "routing_acc": float((mse_own < mse_other).mean()),
        "mean_per_step_std_rad": float(per_step_std.mean()),
        "max_per_step_std_rad": float(per_step_std.max()),
        "pairwise_mse": describe(pairwise),
        "mse_of_mean_chunk_vs_own_ref": float(mse(mean_chunk, refs[own])),
        "mse_own_ref_per_seed": mse_own.tolist(),
        "mse_other_ref_per_seed": mse_other.tolist(),
    }
    if canon_own_mse is not None:
        res["frac_worse_than_canonical"] = float((mse_own > canon_own_mse).mean())
        res["ratio_of_means_vs_canonical"] = float(mse_own.mean() / canon_own_mse.mean())
    return res


def fmt(x: float) -> str:
    return f"{x:.6f}" if x < 0.1 else f"{x:.4f}"


def write_summary(path: Path, meta: dict, conds: list[Condition], results: dict[str, dict]) -> None:
    n = meta["n_samples"]
    lines = [
        f"# Inference-noise study — suite `{meta['suite']}`",
        "",
        f"Checkpoint: `{meta['checkpoint']}`  ",
        f"State: shared q0 `{meta['state']}`  ",
        f"{n} noise draws per prompt (seeds {meta['seed_base']}..{meta['seed_base'] + n - 1}, identical across prompts), "
        f"{meta['num_steps']} denoise steps, chunk {meta['chunk_size']}.",
        "",
        "## Joint MSE vs the prompt's *intended* reference (mean ± std over seeds)",
        "",
        "| Condition | Prompt | MSE mean ± std | CV | min | median | p95 | max | worse than canonical (paired) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in conds:
        r = results[c.label]
        d = r["mse_own_ref"]
        paired = f"{r['frac_worse_than_canonical']:.0%}" if not c.canonical and "frac_worse_than_canonical" in r else "—"
        lines.append(
            f"| {c.label} | {c.prompt!r} | {fmt(d['mean'])} ± {fmt(d['std'])} | {d['cv']:.2f} | "
            f"{fmt(d['min'])} | {fmt(d['median'])} | {fmt(d['p95'])} | {fmt(d['max'])} | {paired} |"
        )
    lines += [
        "",
        "- **CV**: coefficient of variation, std / mean of the MSE across seeds; spread relative to the mean, so prompts with very different MSE can be compared.",
        "- **p95**: 95th percentile of the MSE across seeds; a near-worst-case draw that ignores the most extreme 5% of seeds.",
        "- **worse than canonical (paired)**: share of seeds for which this prompt's MSE exceeds the canonical prompt's MSE for the same noise draw and the same shape.",
        "",
        "## Routing: MSE vs the *other* shape, and nearest-reference accuracy",
        "",
        "| Condition | MSE vs other ref (mean ± std) | min over seeds | routing acc. (closer to intended ref) |",
        "|---|---|---|---|",
    ]
    for c in conds:
        r = results[c.label]
        d = r["mse_other_ref"]
        lines.append(f"| {c.label} | {fmt(d['mean'])} ± {fmt(d['std'])} | {fmt(d['min'])} | {r['routing_acc']:.0%} |")
    lines += [
        "",
        "- **routing acc.**: share of seeds whose chunk has a lower MSE to the prompt's intended reference than to the other shape's reference (nearest-reference test; 100% = always closer to the right shape).",
        "",
        "## Spread of the chunk itself (reference-free)",
        "",
        "| Condition | mean per-step std (rad) | max per-step std (rad) | pairwise sample MSE (mean) | MSE of mean chunk vs ref |",
        "|---|---|---|---|---|",
    ]
    for c in conds:
        r = results[c.label]
        lines.append(
            f"| {c.label} | {r['mean_per_step_std_rad']:.5f} | {r['max_per_step_std_rad']:.5f} | "
            f"{fmt(r['pairwise_mse']['mean'])} | {fmt(r['mse_of_mean_chunk_vs_own_ref'])} |"
        )
    lines += [
        "",
        "Reading guide: if a paraphrase's MSE interval (min–max) overlaps the canonical prompt's, the "
        "difference reported from a single seed is not distinguishable from sampling noise. "
        "`MSE of mean chunk` ≪ `MSE mean` means error is mostly sample noise; ≈ means systematic bias.",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    suite = SUITES[args.suite]
    checkpoint = (args.checkpoint or suite["checkpoint"]).expanduser().resolve()
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Missing {checkpoint / 'config.json'}; pass --checkpoint.")

    conds: list[Condition] = list(suite["conditions"])
    for spec in args.extra_prompt:
        label, prompt, own = spec.split("|")
        if own not in ("circle", "square"):
            raise ValueError(f"--extra-prompt reference must be circle|square, got {own!r}")
        conds.append(Condition(label, prompt, own))

    refs = {"circle": load_chunk(args.circle_json), "square": load_chunk(args.square_json)}
    state = list(args.state) if args.state else [float(x) for x in refs["circle"][0]]
    if not args.state and not np.allclose(refs["circle"][0], refs["square"][0]):
        print("warning: circle and square q0 differ; using the circle q0 as the shared start state")

    out_dir = (args.out_dir or REPO_ROOT / "project" / "deliverables" / "noise_study" / args.suite).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Loading {checkpoint} on {device} ...")
    policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        checkpoint,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "rename_observations_processor": {"rename_map": {}},
        },
    )

    seeds = list(range(args.seed_base, args.seed_base + args.n_samples))
    all_chunks: dict[str, np.ndarray] = {}
    results: dict[str, dict] = {}
    canon_mse: dict[str, np.ndarray] = {}  # own_ref -> canonical per-seed MSE (for paired comparison)

    # Canonical conditions first so paraphrases can be paired against them.
    ordered = sorted(conds, key=lambda c: not c.canonical)
    for c in ordered:
        t0 = time.time()
        chunks = sample_chunks(policy, preprocess, postprocess, task=c.prompt, state=state, seeds=seeds, device=device)
        all_chunks[c.label] = chunks
        res = analyse_condition(chunks, refs, c.own_ref, None if c.canonical else canon_mse.get(c.own_ref))
        if c.canonical:
            canon_mse[c.own_ref] = np.asarray(res["mse_own_ref_per_seed"])
        results[c.label] = res
        d = res["mse_own_ref"]
        print(
            f"[{c.label:<18}] {len(seeds)} samples in {time.time() - t0:5.1f}s | "
            f"MSE own {d['mean']:.6f} ± {d['std']:.6f} (min {d['min']:.6f}, max {d['max']:.6f}) | "
            f"other {res['mse_other_ref']['mean']:.4f} | routing {res['routing_acc']:.0%}"
        )

    meta = {
        "suite": args.suite,
        "checkpoint": str(checkpoint),
        "state": state,
        "n_samples": args.n_samples,
        "seed_base": args.seed_base,
        "chunk_size": policy.config.chunk_size,
        "num_steps": policy.config.num_steps,
        "conditions": [c.__dict__ for c in conds],
    }
    (out_dir / "results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    np.savez_compressed(out_dir / "chunks.npz", **{k.replace("/", "__"): v for k, v in all_chunks.items()})
    write_summary(out_dir / "summary.md", meta, conds, results)
    print(f"\nWrote {out_dir}/{{results.json,chunks.npz,summary.md}}")


if __name__ == "__main__":
    main()
