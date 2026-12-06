#!/usr/bin/env python3
"""Causal probes: is the language instruction really used by the fine-tuned SmolVLA (v6)?

All probes start from the shared start pose q0 (identical for circle and square), constant black
images, and N seeded flow-matching noise draws per condition (same seeds as inference_noise_study.py,
so every probe is paired by seed with the anchors).

Probes
  anchors        canonical circle / square prompts. Their mean chunks (mu_circ, mu_sq) define the two
                 learned traces used below.
  empty          the empty prompt ("").
  random         fixed random-word prompts, off-task sentences, and word-shuffled canonical prompts.
  state noise    canonical prompts, but observation.state = q0 + Gaussian noise (sigma in radians) on
                 the arm joints that vary in the training data (default joints 0-3). wrist_roll and
                 gripper are held at q0: the dataset std of those joints is 0.008 rad / 0.0 and state is
                 MEAN_STD-normalised, so absolute noise there would be hugely amplified and test the
                 normaliser rather than the policy.

Metrics
  MSE to the circle / square IK reference, nearest-reference fraction, blend coordinate
  alpha = <c - mu_circ, mu_sq - mu_circ> / |mu_sq - mu_circ|^2 (0 = circle trace, 1 = square trace),
  off-line residual (distance of the chunk from the circle-square line), MSE to the nearest anchor mean,
  and for state noise the shift MSE(perturbed chunk, unperturbed chunk with the same policy seed).

Outputs (--out-dir): results.json, chunks.npz, summary.md.

Example:
  python3 scripts/causal_probes.py --n-samples 50
"""

from __future__ import annotations

import argparse
import json
import random
import re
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

from inference_noise_study import (  # noqa: E402
    CIRCLE_JSON,
    REPO_ROOT,
    SQUARE_JSON,
    SUITES,
    V6_TRAIN_CIRCLE,
    V6_TRAIN_SQUARE,
    describe,
    fmt,
    load_chunk,
    mse,
)
from smolvla_infer_synthetic import build_synthetic_frame  # noqa: E402

STATE_SEED_OFFSET = 10_000  # state-noise generator seed = policy seed + offset (independent stream)

# --- fixed probe prompts (constants => reproducible) ---------------------------------------------
_VOCAB = [
    "banana", "river", "quantum", "violet", "hammer", "orbit", "lantern", "velvet", "gravel", "harbor",
    "pillow", "thunder", "copper", "meadow", "cactus", "ribbon", "walnut", "glacier", "puzzle", "saddle",
]


def _random_word_prompts(k: int = 6, words: int = 5, seed: int = 1234) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.sample(_VOCAB, words)) for _ in range(k)]


def _shuffled(prompt: str, seed: int) -> str:
    w = prompt.split()
    random.Random(seed).shuffle(w)
    return " ".join(w)


@dataclass(frozen=True)
class Probe:
    label: str
    group: str  # anchor | empty | random | offtask | shuffled | state
    prompt: str
    sigma: float = 0.0  # state-noise std (rad); 0 = unperturbed


def build_probes(sigmas: list[float]) -> list[Probe]:
    probes = [
        Probe("anchor/circle", "anchor", V6_TRAIN_CIRCLE),
        Probe("anchor/square", "anchor", V6_TRAIN_SQUARE),
        Probe("empty", "empty", ""),
    ]
    probes += [Probe(f"random/{i + 1}", "random", p) for i, p in enumerate(_random_word_prompts())]
    probes += [
        Probe("offtask/cube", "offtask", "Pick up the red cube"),
        Probe("offtask/hello", "offtask", "Say hello"),
        Probe("shuffled/circle", "shuffled", _shuffled(V6_TRAIN_CIRCLE, 11)),
        Probe("shuffled/square", "shuffled", _shuffled(V6_TRAIN_SQUARE, 12)),
    ]
    for shape, prompt in (("circle", V6_TRAIN_CIRCLE), ("square", V6_TRAIN_SQUARE)):
        for s in sigmas:
            probes.append(Probe(f"state/{shape}/sigma={s:g}", "state", prompt, s))
    return probes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None, help="default: v6 checkpoints/last/pretrained_model")
    p.add_argument("--n-samples", type=int, default=50)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument(
        "--sigmas", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02, 0.05, 0.1],
        help="State-noise std in rad (0 is the control; keep it first)",
    )
    p.add_argument("--noise-joints", type=int, nargs="+", default=[0, 1, 2, 3], help="State indices to perturb")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out-dir", type=Path, default=None, help="default: project/deliverables/causal_probes/v6")
    return p.parse_args()


def sample_probe_chunks(
    policy, preprocess, postprocess, *, task: str, state: np.ndarray, seeds: list[int], device,
    sigma: float, noise_joints: list[int],
) -> np.ndarray:
    """(N, T, 6) chunks. Policy noise depends only on the seed; state noise has its own stream."""
    cfg = policy.config
    out = []
    for seed in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, dtype=torch.float32)
        s = state.copy()
        if sigma > 0:
            gs = np.random.default_rng(int(seed) + STATE_SEED_OFFSET)
            s[noise_joints] += gs.normal(0.0, sigma, size=len(noise_joints))
        frame = build_synthetic_frame(policy, task=task, state=[float(x) for x in s])
        policy.reset()
        batch = preprocess(frame)
        with torch.inference_mode():
            action = postprocess(policy.predict_action_chunk(batch, noise=noise.to(device)))
        out.append(action[0].detach().float().cpu().numpy())
    return np.stack(out)


def analyse(chunks: np.ndarray, refs: dict, mu: dict, probe: Probe, base: np.ndarray | None) -> dict:
    n = len(chunks)
    d = (mu["square"] - mu["circle"]).astype(np.float64)
    denom = float((d**2).sum())
    c = chunks.astype(np.float64)
    rel = c - mu["circle"]
    alpha = (rel * d).sum(axis=(-2, -1)) / denom
    resid = ((rel - alpha[:, None, None] * d) ** 2).mean(axis=(-2, -1))
    m_circ, m_sq = mse(c, refs["circle"]), mse(c, refs["square"])
    near_anchor = np.minimum(mse(c, mu["circle"]), mse(c, mu["square"]))
    res = {
        "n": n,
        "group": probe.group,
        "prompt": probe.prompt,
        "sigma": probe.sigma,
        "mse_circle_ref": describe(m_circ),
        "mse_square_ref": describe(m_sq),
        "frac_closer_to_circle": float((m_circ < m_sq).mean()),
        "alpha": describe(alpha) | {"min": float(alpha.min()), "max": float(alpha.max())},
        "offline_resid": describe(resid),
        "mse_nearest_anchor_mean": describe(near_anchor),
        "mse_circle_ref_per_seed": m_circ.tolist(),
        "mse_square_ref_per_seed": m_sq.tolist(),
        "alpha_per_seed": alpha.tolist(),
    }
    if base is not None:
        shift = mse(c, base.astype(np.float64))
        res["shift_vs_unperturbed"] = describe(shift)
        res["shift_per_seed"] = shift.tolist()
    return res


def write_summary(path: Path, meta: dict, probes: list[Probe], R: dict[str, dict]) -> None:
    n = meta["n_samples"]
    ref = meta["reference_scales"]
    L = [
        "# Causal probes — suite `v6`",
        "",
        f"Checkpoint: `{meta['checkpoint']}`  ",
        f"Start state: shared q0 `{meta['state']}`  ",
        f"{n} policy-noise seeds per condition ({meta['seed_base']}..{meta['seed_base'] + n - 1}, same seeds as the "
        f"noise study, identical across conditions).",
        "",
        "Reference scales (MSE between joint chunks):",
        "",
        f"- **noise floor** (two seeds, same prompt, mean over anchors): {fmt(ref['noise_floor'])}",
        f"- **prompt switch** (circle vs square canonical, same seed): {fmt(ref['prompt_switch'])}",
        "",
        "## 1. Language probes (state = q0, no state noise)",
        "",
        "| Condition | Prompt | MSE vs circle ref | MSE vs square ref | closer to circle | alpha (0=circle, 1=square) | off-line residual | MSE to nearest anchor mean |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in probes:
        if p.group == "state":
            continue
        r = R[p.label]
        a = r["alpha"]
        L.append(
            f"| {p.label} | {p.prompt!r} | {fmt(r['mse_circle_ref']['mean'])} ± {fmt(r['mse_circle_ref']['std'])} | "
            f"{fmt(r['mse_square_ref']['mean'])} ± {fmt(r['mse_square_ref']['std'])} | {r['frac_closer_to_circle']:.0%} | "
            f"{a['mean']:.2f} ± {a['std']:.2f} | {fmt(r['offline_resid']['mean'])} | "
            f"{fmt(r['mse_nearest_anchor_mean']['mean'])} |"
        )
    L += [
        "",
        "- **closer to circle**: share of seeds whose chunk has lower MSE to the circle IK reference than to the square one.",
        "- **alpha**: position of the chunk on the line from the mean canonical-circle chunk (0) to the mean canonical-square chunk (1); values near 0 or 1 mean it reproduces one learned trace, values in between mean a blend.",
        "- **off-line residual**: MSE between the chunk and its projection onto that line; large means the chunk is neither shape nor a blend of the two.",
        "- **MSE to nearest anchor mean**: MSE to whichever mean canonical chunk is closer; small means a learned trace is reproduced, large means something new.",
        "",
        "## 2. State-noise probes (canonical prompts, q0 + Gaussian noise on arm joints "
        f"{meta['noise_joints']})",
        "",
        "| Condition | sigma (rad) | shift vs unperturbed (mean ± std) | p95 | shift / noise floor | shift / prompt switch | MSE vs intended ref | correct shape |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in probes:
        if p.group != "state":
            continue
        r = R[p.label]
        shape = "circle" if "/circle/" in p.label else "square"
        own = r["mse_circle_ref" if shape == "circle" else "mse_square_ref"]
        correct = r["frac_closer_to_circle"] if shape == "circle" else 1 - r["frac_closer_to_circle"]
        sh = r["shift_vs_unperturbed"]
        L.append(
            f"| {p.label} | {p.sigma:g} | {fmt(sh['mean'])} ± {fmt(sh['std'])} | {fmt(sh['p95'])} | "
            f"{sh['mean'] / ref['noise_floor']:.2f}× | {sh['mean'] / ref['prompt_switch']:.4f}× | "
            f"{fmt(own['mean'])} ± {fmt(own['std'])} | {correct:.0%} |"
        )
    L += [
        "",
        "- **sigma**: standard deviation, in radians, of the zero-mean Gaussian noise added independently to each perturbed arm joint of the start state before inference (a new draw per seed); larger sigma means a stronger perturbation (0.1 rad is about 5.7°), and sigma=0 is the unperturbed control.",
        "- **shift vs unperturbed**: MSE between the chunk produced with the perturbed state and the chunk produced with the exact q0 for the same policy seed; the effect of the state noise alone.",
        "- **shift / noise floor**: shift divided by the MSE between two different-seed chunks of the same prompt; about 1× or less means the state noise is not distinguishable from sampling noise.",
        "- **shift / prompt switch**: shift divided by the MSE between the circle and square chunks; how much of a full prompt change the state noise causes.",
        "- **correct shape**: share of seeds whose chunk is still closer to the intended shape's reference.",
        "",
    ]
    path.write_text("\n".join(L))


def main() -> None:
    args = parse_args()
    checkpoint = (args.checkpoint or SUITES["v6"]["checkpoint"]).expanduser().resolve()
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Missing {checkpoint / 'config.json'}; pass --checkpoint.")
    out_dir = (args.out_dir or REPO_ROOT / "project" / "deliverables" / "causal_probes" / "v6").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    refs = {"circle": load_chunk(CIRCLE_JSON), "square": load_chunk(SQUARE_JSON)}
    if not np.allclose(refs["circle"][0], refs["square"][0]):
        raise ValueError("circle and square q0 differ; this study assumes a shared start state")
    state = refs["circle"][0].copy()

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

    probes = build_probes(args.sigmas)
    print("random prompts:", [p.prompt for p in probes if p.group == "random"])
    seeds = list(range(args.seed_base, args.seed_base + args.n_samples))

    chunks: dict[str, np.ndarray] = {}
    for p in probes:
        t0 = time.time()
        # sigma == 0 state probes are the unperturbed baselines for their shape; reuse the anchor chunks.
        if p.group == "state" and p.sigma == 0:
            chunks[p.label] = chunks["anchor/circle" if "/circle/" in p.label else "anchor/square"]
            continue
        chunks[p.label] = sample_probe_chunks(
            policy, preprocess, postprocess, task=p.prompt, state=state, seeds=seeds, device=device,
            sigma=p.sigma, noise_joints=args.noise_joints,
        )
        print(f"[{p.label:<28}] {len(seeds)} samples in {time.time() - t0:5.1f}s")

    mu = {"circle": chunks["anchor/circle"].mean(axis=0), "square": chunks["anchor/square"].mean(axis=0)}
    # Reference scales from the anchors.
    def pairwise_mean(x: np.ndarray) -> float:
        diff = x[:, None].astype(np.float64) - x[None].astype(np.float64)
        pm = (diff**2).mean(axis=(-2, -1))
        return float(pm[np.triu_indices(len(x), k=1)].mean())

    ref_scales = {
        "noise_floor": 0.5 * (pairwise_mean(chunks["anchor/circle"]) + pairwise_mean(chunks["anchor/square"])),
        "prompt_switch": float(mse(chunks["anchor/circle"].astype(np.float64), chunks["anchor/square"].astype(np.float64)).mean()),
    }

    R: dict[str, dict] = {}
    for p in probes:
        base = None
        if p.group == "state":
            base = chunks["anchor/circle" if "/circle/" in p.label else "anchor/square"]
        R[p.label] = analyse(chunks[p.label], refs, mu, p, base)
        r = R[p.label]
        extra = f" | shift {r['shift_vs_unperturbed']['mean']:.6f}" if base is not None else ""
        print(
            f"{p.label:<28} MSE circ {r['mse_circle_ref']['mean']:.4f} sq {r['mse_square_ref']['mean']:.4f} | "
            f"closer to circle {r['frac_closer_to_circle']:.0%} | alpha {r['alpha']['mean']:.2f}{extra}"
        )

    meta = {
        "suite": "v6",
        "checkpoint": str(checkpoint),
        "state": [float(x) for x in state],
        "n_samples": args.n_samples,
        "seed_base": args.seed_base,
        "noise_joints": args.noise_joints,
        "state_seed_offset": STATE_SEED_OFFSET,
        "sigmas": args.sigmas,
        "reference_scales": ref_scales,
        "probes": [p.__dict__ for p in probes],
    }
    (out_dir / "results.json").write_text(json.dumps({"meta": meta, "results": R}, indent=2))
    keys = {p.label: re.sub(r"[^0-9A-Za-z]+", "_", p.label).strip("_") for p in probes}
    np.savez_compressed(out_dir / "chunks.npz", **{keys[k]: v for k, v in chunks.items()})
    write_summary(out_dir / "summary.md", meta, probes, R)
    print(f"\nWrote {out_dir}/{{results.json,chunks.npz,summary.md}}")


if __name__ == "__main__":
    main()
