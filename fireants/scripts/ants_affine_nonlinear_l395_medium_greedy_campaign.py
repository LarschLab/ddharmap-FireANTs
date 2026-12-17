"""Run a focused medium-resolution L395 Greedy follow-up campaign."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from fireants.scripts.ants_affine_nonlinear_l395_promotion_campaign import (
    extract_update_l2,
    optional_float,
    read_fireants_row,
    slug_number,
    write_csv,
)


DEFAULT_OUTPUT_ROOT = Path(
    "/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_l395_medium_greedy_20260604_codex"
)
DEFAULT_LOWRES_TEACHERS = Path(
    "/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_lowres_l395_20260603_174513"
)

FULL_TEACHER_TARGET_MSE = 0.008916262537240982
FIXED_MSE_GUARDRAIL = 0.0645


@dataclass(frozen=True)
class Candidate:
    name: str
    group: str
    profile: str
    schedule: str
    iterations: str
    lr: float
    compose_n: int


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    run_campaign(args)
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the focused L395 medium-resolution Greedy campaign.")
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
    return summarize_campaign(args, candidates, rows, time.perf_counter() - start, final=True)


def build_candidates() -> List[Candidate]:
    candidates: List[Candidate] = []

    for profile, lr, compose_n in [
        ("full_best", 0.2, 1),
        ("full_near_tie", 0.1, 2),
        ("full_cluster", 0.075, 3),
    ]:
        candidates.append(make_candidate("full_teacher", profile, "12x8", "25x25", lr, compose_n))
        candidates.append(make_candidate("full_teacher", profile, "12x8x4", "25x25x10", lr, compose_n))
        candidates.append(make_candidate("full_teacher", profile, "12x8x4", "25x25x25", lr, compose_n))

    for schedule, iterations in [
        ("12", "50"),
        ("12", "100"),
        ("12x8", "25x25"),
        ("12x8", "50x50"),
        ("12x8", "100x100"),
        ("12x8x4", "25x25x10"),
        ("12x8x4", "25x25x25"),
    ]:
        candidates.append(make_candidate("lowres_fixed", "near_lowres_best", schedule, iterations, 0.75, 1))

    for profile, lr, compose_n in [
        ("lowres_gentler", 0.6, 1),
        ("v1_runner_up", 0.25, 4),
    ]:
        candidates.append(make_candidate("guarded", profile, "12", "50", lr, compose_n))
        candidates.append(make_candidate("guarded", profile, "12x8x4", "25x25x10", lr, compose_n))

    return candidates


def make_candidate(group: str, profile: str, schedule: str, iterations: str, lr: float, compose_n: int) -> Candidate:
    name = "_".join(
        [
            group,
            profile,
            "greedy",
            f"s{schedule}",
            f"i{iterations}",
            f"lr{slug_number(lr)}",
            f"compose{compose_n}",
            "scaledown1",
            "warp0",
            "grad0",
        ]
    )
    return Candidate(name=name, group=group, profile=profile, schedule=schedule, iterations=iterations, lr=lr, compose_n=compose_n)


def run_or_load_candidate(args: argparse.Namespace, output_root: Path, candidate: Candidate) -> Dict[str, Any]:
    candidate_dir = output_root / candidate.name
    comparison_path = candidate_dir / "comparison.csv"
    if comparison_path.exists():
        row = read_fireants_row(comparison_path)
        row["campaign_status"] = "skipped_existing"
    else:
        candidate_dir.mkdir(parents=True, exist_ok=True)
        cmd = candidate_command(args, candidate, candidate_dir)
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        (candidate_dir / "campaign_stdout.log").write_text(proc.stdout, encoding="utf-8")
        if comparison_path.exists():
            row = read_fireants_row(comparison_path)
        else:
            row = {"status": "failed", "error": f"candidate command returned {proc.returncode} without comparison.csv"}
        row["campaign_status"] = "ran"
        row["campaign_returncode"] = proc.returncode

    row.update(candidate_metadata(candidate, candidate_dir))
    row["update_l2"] = extract_update_l2(row.get("diagnostics_json", ""))
    row["promising"] = is_promising(row)
    return row


def candidate_command(args: argparse.Namespace, candidate: Candidate, candidate_dir: Path) -> List[str]:
    cmd = [
        str(args.python),
        "-m",
        "fireants.scripts.ants_affine_nonlinear_lowres_l395",
        "--skip-ants-registration",
        "--reuse-lowres-teachers-from",
        str(args.reuse_lowres_teachers_from),
        "--allow-missing-lowres-teachers",
        "--schedules",
        candidate.schedule,
        "--fireants-families",
        "greedy",
        "--fireants-iterations-override",
        candidate.iterations,
        "--warped-extension",
        str(args.warped_extension),
        "--torch-threads",
        str(args.torch_threads),
        "--output-dir",
        str(candidate_dir),
        "--fireants-lr",
        f"{candidate.lr:g}",
        "--fireants-compose-n",
        str(candidate.compose_n),
        "--fireants-smooth-warp-sigma",
        "0",
        "--fireants-smooth-grad-sigma",
        "0",
        "--fireants-diagnostics-level",
        "updates",
        "--fireants-scaledown",
    ]
    if args.device is not None:
        cmd.extend(["--device", str(args.device)])
    return cmd


def candidate_metadata(candidate: Candidate, candidate_dir: Path) -> Dict[str, Any]:
    return {
        "name": candidate.name,
        "candidate": candidate.name,
        "candidate_dir": str(candidate_dir),
        "group": candidate.group,
        "profile": candidate.profile,
        "family": "greedy",
        "campaign_schedule": candidate.schedule,
        "campaign_iterations": candidate.iterations,
        "lr": candidate.lr,
        "scaledown": True,
        "compose_n": candidate.compose_n,
        "smooth_warp": 0.0,
        "smooth_grad": 0.0,
    }


def is_promising(row: Dict[str, Any]) -> bool:
    if row.get("status") != "complete":
        return False
    if str(row.get("finite")) != "True" or str(row.get("non_constant")) != "True" or str(row.get("geometry_matches_fixed")) != "True":
        return False
    full_mse = optional_float(row.get("mse_vs_full_ants_teacher"))
    fixed_mse = optional_float(row.get("mse_vs_fixed"))
    update_l2 = optional_float(row.get("update_l2"))
    if full_mse is None or fixed_mse is None:
        return False
    if full_mse > FULL_TEACHER_TARGET_MSE or fixed_mse >= FIXED_MSE_GUARDRAIL:
        return False
    return update_l2 is None or update_l2 < 10.0


def write_aggregates(
    output_root: Path,
    args: argparse.Namespace,
    candidates: List[Candidate],
    rows: List[Dict[str, Any]],
    elapsed_seconds: float,
    final: bool = False,
) -> None:
    write_csv(output_root / "campaign_comparison.csv", rows)
    rankings = build_rankings(rows)
    for name, ranking_rows in rankings.items():
        write_csv(output_root / f"campaign_ranking_{name}.csv", ranking_rows)
    ranking_json = {name: ranking_rows[:20] for name, ranking_rows in rankings.items()}
    (output_root / "campaign_ranking.json").write_text(json.dumps(ranking_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = summarize_campaign(args, candidates, rows, elapsed_seconds, final=final)
    (output_root / "campaign_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_rankings(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    complete = [row for row in rows if row.get("status") == "complete"]
    return {
        "full_teacher": sorted_with_metric(complete, "mse_vs_full_ants_teacher"),
        "fixed_balanced": sorted_with_metric([row for row in complete if metric_lt(row, "mse_vs_fixed", FIXED_MSE_GUARDRAIL)], "mse_vs_fixed"),
        "lowres": sorted_with_metric(complete, "mse_vs_matching_lowres_ants_syn_teacher"),
        "update_balanced": sorted_with_metric([row for row in complete if metric_between(row, "update_l2", 0.3, 5.0)], "mse_vs_full_ants_teacher"),
    }


def sorted_with_metric(rows: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    return sorted([row for row in rows if optional_float(row.get(key)) is not None], key=lambda row: optional_float(row.get(key)) or math.inf)


def metric_lt(row: Dict[str, Any], key: str, limit: float) -> bool:
    value = optional_float(row.get(key))
    return value is not None and value < limit


def metric_between(row: Dict[str, Any], key: str, low: float, high: float) -> bool:
    value = optional_float(row.get(key))
    return value is not None and low <= value <= high


def summarize_campaign(
    args: argparse.Namespace, candidates: List[Candidate], rows: List[Dict[str, Any]], elapsed_seconds: float, final: bool = False
) -> Dict[str, Any]:
    rankings = build_rankings(rows)
    statuses: Dict[str, int] = {}
    for row in rows:
        statuses[str(row.get("status", ""))] = statuses.get(str(row.get("status", "")), 0) + 1
    best_full = rankings["full_teacher"][0] if rankings["full_teacher"] else None
    best_medium = next((row for row in rankings["full_teacher"] if row.get("campaign_schedule") == "12x8x4"), None)
    acceptance = {
        "preserves_or_improves_full_teacher_mse": bool(
            best_full and optional_float(best_full.get("mse_vs_full_ants_teacher")) <= FULL_TEACHER_TARGET_MSE
        ),
        "medium_preserves_or_improves_full_teacher_mse": bool(
            best_medium and optional_float(best_medium.get("mse_vs_full_ants_teacher")) <= FULL_TEACHER_TARGET_MSE
        ),
        "best_full_fixed_guardrail_ok": bool(best_full and metric_lt(best_full, "mse_vs_fixed", FIXED_MSE_GUARDRAIL)),
    }
    return {
        "final": final,
        "candidate_count": len(candidates),
        "processed_count": len(rows),
        "remaining_count": len(candidates) - len(rows),
        "statuses": statuses,
        "elapsed_seconds": elapsed_seconds,
        "output_root": str(args.output_root),
        "reuse_lowres_teachers_from": str(args.reuse_lowres_teachers_from),
        "target_full_teacher_mse": FULL_TEACHER_TARGET_MSE,
        "fixed_mse_guardrail": FIXED_MSE_GUARDRAIL,
        "acceptance": acceptance,
        "accepted": bool(
            acceptance["preserves_or_improves_full_teacher_mse"] and acceptance["best_full_fixed_guardrail_ok"]
        ),
        "best_full_teacher": compact_row(best_full),
        "best_medium_full_teacher": compact_row(best_medium),
        "best_fixed_balanced": compact_row(rankings["fixed_balanced"][0] if rankings["fixed_balanced"] else None),
        "best_lowres": compact_row(rankings["lowres"][0] if rankings["lowres"] else None),
        "best_update_balanced": compact_row(rankings["update_balanced"][0] if rankings["update_balanced"] else None),
        "promising_count": sum(1 for row in rows if row.get("promising") is True),
    }


def compact_row(row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    keys = [
        "name",
        "family",
        "campaign_schedule",
        "campaign_iterations",
        "lr",
        "compose_n",
        "status",
        "mse_vs_matching_lowres_ants_syn_teacher",
        "mse_vs_full_ants_teacher",
        "mse_vs_fixed",
        "ncc_vs_matching_lowres_ants_syn_teacher",
        "ncc_vs_full_ants_teacher",
        "ncc_vs_fixed",
        "update_l2",
        "promising",
        "candidate_dir",
    ]
    return {key: row.get(key, "") for key in keys}


if __name__ == "__main__":
    raise SystemExit(main())
