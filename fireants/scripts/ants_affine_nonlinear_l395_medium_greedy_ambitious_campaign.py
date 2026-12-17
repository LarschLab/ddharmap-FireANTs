"""Run an ambitious bounded medium-resolution L395 Greedy campaign."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from fireants.scripts.ants_affine_nonlinear_l395_medium_greedy_campaign import (
    DEFAULT_LOWRES_TEACHERS,
    Candidate,
    make_candidate,
    run_or_load_candidate,
    write_aggregates,
)


DEFAULT_OUTPUT_ROOT = Path(
    "/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_l395_medium_greedy_ambitious_20260604_codex"
)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    run_campaign(args)
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ambitious bounded L395 medium Greedy campaign.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--reuse-lowres-teachers-from", type=Path, default=DEFAULT_LOWRES_TEACHERS)
    parser.add_argument("--device", default=None)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--warped-extension", default=".nii.gz")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--limit", type=int, default=None, help="Optional test/debug limit; full campaign omits this.")
    return parser.parse_args(argv)


def run_campaign(args: argparse.Namespace) -> Dict[str, Any]:
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    candidates = build_candidates()
    if args.limit is not None:
        candidates = candidates[: int(args.limit)]

    rows: List[Dict[str, Any]] = []
    start = time.perf_counter()
    for index, candidate in enumerate(candidates, start=1):
        row = run_or_load_candidate(args, output_root, candidate)
        row["campaign_index"] = index
        row["campaign_total"] = len(candidates)
        rows.append(row)
        write_aggregates(output_root, args, candidates, rows, time.perf_counter() - start)

    write_aggregates(output_root, args, candidates, rows, time.perf_counter() - start, final=True)
    from fireants.scripts.ants_affine_nonlinear_l395_medium_greedy_campaign import summarize_campaign

    return summarize_campaign(args, candidates, rows, time.perf_counter() - start, final=True)


def build_candidates() -> List[Candidate]:
    candidates: List[Candidate] = []
    seen: Set[Tuple[str, str, float, int]] = set()

    def add(group: str, profile: str, schedule: str, iterations: str, lr: float, compose_n: int) -> None:
        key = (schedule, iterations, float(lr), int(compose_n))
        if key in seen:
            return
        seen.add(key)
        candidates.append(make_candidate(group, profile, schedule, iterations, lr, compose_n))

    for lr in [0.05, 0.075, 0.1, 0.125, 0.15, 0.2]:
        for compose_n in [1, 2, 3, 4]:
            add("full_surface", "full_teacher_cluster", "12x8x4", "25x25x25", lr, compose_n)

    for profile, lr, compose_n in [
        ("best_full", 0.075, 3),
        ("near_tie", 0.1, 2),
        ("prior_winner", 0.2, 1),
        ("lowres_fixed", 0.75, 1),
    ]:
        for iterations in ["25x25x10", "50x25x25", "50x50x25", "50x50x50"]:
            add("depth_sweep", profile, "12x8x4", iterations, lr, compose_n)

    for lr in [0.2, 0.25, 0.3]:
        for compose_n in [3, 4, 5]:
            for iterations in ["25x25x10", "25x25x25"]:
                add("fixed_conservative", "fixed_balanced", "12x8x4", iterations, lr, compose_n)

    for lr in [0.5, 0.6, 0.75, 0.9]:
        for compose_n in [1, 2]:
            for iterations in ["25x25x10", "25x25x25", "50x25x25"]:
                add("lowres_carryover", "lowres_fixed", "12x8x4", iterations, lr, compose_n)

    for profile, lr, compose_n in [
        ("best_full", 0.075, 3),
        ("near_tie", 0.1, 2),
        ("prior_winner", 0.2, 1),
        ("lowres_fixed", 0.75, 1),
    ]:
        for iterations in ["25x25", "50x50", "100x100"]:
            add("baseline_12x8", profile, "12x8", iterations, lr, compose_n)

    for profile, lr, compose_n in [
        ("lowres_fixed", 0.75, 1),
        ("lowres_gentler", 0.6, 1),
    ]:
        add("baseline_12", profile, "12", "50", lr, compose_n)

    return candidates


if __name__ == "__main__":
    raise SystemExit(main())
