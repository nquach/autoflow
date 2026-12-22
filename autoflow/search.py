"""Colab-scaled Self-supervised AutoFlow hyperparameter search."""

from __future__ import annotations

import json
import os
from argparse import Namespace

import numpy as np

from autoflow.renderer import (
    RenderHParams,
    SEARCH_KEYS,
    clip_hparams,
    hparams_to_vector,
    vector_to_hparams,
)


def _atomic_json(path: str, payload) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp, path)


def load_search_state(search_dir: str) -> dict:
    path = os.path.join(search_dir, "state.json")
    if not os.path.exists(path):
        return {"trials": [], "iteration": 0, "mean": None, "sigma": 0.25}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def save_search_state(search_dir: str, state: dict) -> None:
    _atomic_json(os.path.join(search_dir, "state.json"), state)


def sample_candidates(
    mean: np.ndarray | None,
    sigma: float,
    n_candidates: int,
    rng: np.random.Generator,
) -> list[RenderHParams]:
    dim = len(SEARCH_KEYS)
    if mean is None:
        mean = np.full(dim, 0.5, dtype=np.float64)
    candidates = []
    # Always include the current mean / default as a candidate.
    candidates.append(vector_to_hparams(mean))
    while len(candidates) < n_candidates:
        noise = rng.normal(0.0, sigma, size=dim)
        vec = np.clip(mean + noise, 0.0, 1.0)
        candidates.append(vector_to_hparams(vec))
    return candidates[:n_candidates]


def update_distribution(trials: list[dict], elite_frac: float = 0.4) -> tuple[np.ndarray, float]:
    ranked = sorted(trials, key=lambda t: t["metric"])
    n_elite = max(1, int(round(len(ranked) * elite_frac)))
    elite = ranked[:n_elite]
    vectors = np.stack([hparams_to_vector(RenderHParams.from_dict(t["hparams"])) for t in elite], axis=0)
    mean = vectors.mean(axis=0)
    sigma = float(np.clip(vectors.std(axis=0).mean() + 0.05, 0.05, 0.35))
    return mean, sigma


def top_k_hparams(trials: list[dict], k: int = 3) -> list[RenderHParams]:
    ranked = sorted(trials, key=lambda t: t["metric"])
    chosen = []
    seen = set()
    for trial in ranked:
        key = json.dumps(trial["hparams"], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(clip_hparams(RenderHParams.from_dict(trial["hparams"])))
        if len(chosen) >= k:
            break
    if not chosen:
        chosen = [RenderHParams()]
    while len(chosen) < k:
        chosen.append(chosen[-1])
    return chosen[:k]


def run_search(args: Namespace) -> list[RenderHParams]:
    """Evaluate rendering configs with the cine SSL metric and keep the top-3."""
    from autoflow.trainer import evaluate_candidate, select_device

    search_dir = os.path.join(args.output_dir, "search")
    os.makedirs(search_dir, exist_ok=True)
    state = load_search_state(search_dir) if args.auto_resume or args.resume else {"trials": [], "iteration": 0, "mean": None, "sigma": 0.25}
    rng = np.random.default_rng(args.seed)
    device = select_device(args.device)
    print(f"Search device: {device}")

    start_iter = int(state.get("iteration", 0))
    mean = None if state.get("mean") is None else np.asarray(state["mean"], dtype=np.float64)
    sigma = float(state.get("sigma", 0.25))
    trials = list(state.get("trials", []))
    completed = {(t["iteration"], t["candidate"]) for t in trials}

    for iteration in range(start_iter, args.search_iters):
        candidates = sample_candidates(mean, sigma, args.search_candidates, rng)
        for cand_idx, hp in enumerate(candidates):
            if (iteration, cand_idx) in completed:
                print(f"Skipping completed search trial iter={iteration} cand={cand_idx}")
                continue
            trial_dir = os.path.join(search_dir, f"iter{iteration:02d}_cand{cand_idx:02d}")
            os.makedirs(trial_dir, exist_ok=True)
            print(f"Search iter {iteration + 1}/{args.search_iters} candidate {cand_idx + 1}/{len(candidates)}")
            metrics = evaluate_candidate(args, hp, trial_dir, device)
            trial = {
                "iteration": iteration,
                "candidate": cand_idx,
                "hparams": hp.to_dict(),
                "metric": metrics["metric"],
                "photo": metrics["photo"],
                "smooth": metrics["smooth"],
                "distill": metrics["distill"],
                "checkpoint": metrics["checkpoint"],
            }
            trials.append(trial)
            _atomic_json(os.path.join(trial_dir, "result.json"), trial)
            print(
                f"  metric={trial['metric']:.4f} photo={trial['photo']:.4f} "
                f"smooth={trial['smooth']:.4f} distill={trial['distill']:.4f}"
            )
            state = {
                "trials": trials,
                "iteration": iteration,
                "mean": None if mean is None else mean.tolist(),
                "sigma": sigma,
            }
            save_search_state(search_dir, state)

        mean, sigma = update_distribution(trials)
        state = {
            "trials": trials,
            "iteration": iteration + 1,
            "mean": mean.tolist(),
            "sigma": sigma,
        }
        save_search_state(search_dir, state)

    top = top_k_hparams(trials, k=min(3, max(1, len(trials))))
    payload = {
        "top3": [hp.to_dict() for hp in top],
        "trials": trials,
    }
    _atomic_json(os.path.join(search_dir, "top3.json"), payload)
    print("Top-3 render configs:")
    for i, hp in enumerate(top, start=1):
        print(f"  {i}: n_foreground={hp.n_foreground} fg_trans_max={hp.fg_trans_max:.2f}")
    return top


def load_top3(output_dir: str) -> list[RenderHParams]:
    path = os.path.join(output_dir, "search", "top3.json")
    if not os.path.exists(path):
        print("No search results found; using default AutoFlow-style hyperparameters.")
        return [RenderHParams(), RenderHParams(), RenderHParams()]
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return [RenderHParams.from_dict(item) for item in payload["top3"]]
