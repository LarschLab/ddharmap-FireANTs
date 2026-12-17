"""Run the L395 nonlinear promotion campaign from saved low-res ANTs teachers."""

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


DEFAULT_OUTPUT_ROOT = Path(
    "/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_l395_promotion_grid_20260604_codex"
)
DEFAULT_LOWRES_TEACHERS = Path(
    "/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_lowres_l395_20260603_174513"
)

LOWRES_BEST_MSE = 0.008793955
FULL_TEACHER_BEST_MSE = 0.009315331


@dataclass(frozen=True)
class Candidate:
    name: str
    group: str
    profile: str
    family: str
    schedule: str
    iterations: str
    lr: float
    compose_n: int


PROMOTED_PROFILES = [
    ("lowres_best", 1.0, 1),
    ("near_lowres_best", 0.75, 1),
    ("low_lr_high_compose", 0.1, 8),
    ("v1_runner_up", 0.25, 4),
    ("middle_frontier", 0.15, 4),
    ("balanced_full_fixed", 0.25, 2),
    ("full_best", 0.1, 2),
]

REFINED_PROFILES = [
    ("refine_lowres_best", [0.6, 0.75, 0.9, 1.0, 1.1, 1.25], [1, 2]),
    ("refine_full_best", [0.05, 0.075, 0.1, 0.125, 0.15, 0.2], [1, 2, 3]),
    ("refine_v1_runner_up", [0.2, 0.25, 0.3, 0.35], [3, 4, 5]),
]


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    run_campaign(args)
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the L395 nonlinear promotion campaign.")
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
    for profile, lr, compose_n in PROMOTED_PROFILES:
        for iterations in ["50", "100", "200"]:
            candidates.append(make_candidate("core", profile, "greedy", "12", iterations, lr, compose_n))
        for iterations in ["25", "50", "100", "200"]:
            candidates.append(make_candidate("core", profile, "syn", "12", iterations, lr, compose_n))
        for iterations in ["25x25", "50x50", "100x100"]:
            candidates.append(make_candidate("core", profile, "greedy", "12x8", iterations, lr, compose_n))
        for iterations in ["25x25", "50x50", "100x100"]:
            candidates.append(make_candidate("core", profile, "syn", "12x8", iterations, lr, compose_n))

    for profile, lrs, compose_values in REFINED_PROFILES:
        for lr in lrs:
            for compose_n in compose_values:
                for iterations in ["50", "100"]:
                    candidates.append(make_candidate("refinement", profile, "greedy", "12", iterations, lr, compose_n))
                for iterations in ["25", "50"]:
                    candidates.append(make_candidate("refinement", profile, "syn", "12", iterations, lr, compose_n))
                candidates.append(make_candidate("refinement", profile, "greedy", "12x8", "25x25", lr, compose_n))
                candidates.append(make_candidate("refinement", profile, "syn", "12x8", "25x25", lr, compose_n))
    return candidates


def make_candidate(group: str, profile: str, family: str, schedule: str, iterations: str, lr: float, compose_n: int) -> Candidate:
    name = "_".join(
        [
            group,
            profile,
            family,
            f"s{schedule}",
            f"i{iterations}",
            f"lr{slug_number(lr)}",
            f"compose{compose_n}",
            "scaledown1",
            "warp0",
            "grad0",
        ]
    )
    return Candidate(name=name, group=group, profile=profile, family=family, schedule=schedule, iterations=iterations, lr=lr, compose_n=compose_n)


def slug_number(value: float) -> str:
    return f"{value:g}".replace(".", "p")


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
        "--schedules",
        candidate.schedule,
        "--fireants-families",
        candidate.family,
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


def read_fireants_row(comparison_path: Path) -> Dict[str, Any]:
    with comparison_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if str(row.get("method", "")).startswith("fireants_"):
            return dict(row)
    return dict(rows[-1]) if rows else {"status": "failed", "error": "empty comparison.csv"}


def candidate_metadata(candidate: Candidate, candidate_dir: Path) -> Dict[str, Any]:
    return {
        "name": candidate.name,
        "candidate": candidate.name,
        "candidate_dir": str(candidate_dir),
        "group": candidate.group,
        "profile": candidate.profile,
        "family": candidate.family,
        "campaign_schedule": candidate.schedule,
        "campaign_iterations": candidate.iterations,
        "lr": candidate.lr,
        "scaledown": True,
        "compose_n": candidate.compose_n,
        "smooth_warp": 0.0,
        "smooth_grad": 0.0,
    }


def extract_update_l2(raw: Any) -> str:
    if raw in (None, ""):
        return ""
    try:
        diagnostics = json.loads(str(raw))
    except json.JSONDecodeError:
        return ""
    values: List[float] = []
    updates = diagnostics.get("updates", {})
    for scale_summary in updates.get("by_scale", {}).values():
        for key in ("max_update_l2", "max_forward_update_l2", "max_reverse_update_l2"):
            if key in scale_summary:
                values.append(float(scale_summary[key]))
    return max(values) if values else ""


def is_promising(row: Dict[str, Any]) -> bool:
    if row.get("status") != "complete":
        return False
    if str(row.get("finite")) != "True" or str(row.get("non_constant")) != "True" or str(row.get("geometry_matches_fixed")) != "True":
        return False
    lowres_mse = optional_float(row.get("mse_vs_matching_lowres_ants_syn_teacher"))
    full_mse = optional_float(row.get("mse_vs_full_ants_teacher"))
    fixed_mse = optional_float(row.get("mse_vs_fixed"))
    update_l2 = optional_float(row.get("update_l2"))
    teacher_ok = (lowres_mse is not None and lowres_mse < 0.0088) or (full_mse is not None and full_mse < 0.0093)
    if not teacher_ok or fixed_mse is None or fixed_mse >= 0.0645:
        return False
    if update_l2 is not None and update_l2 >= 10:
        return bool(lowres_mse is not None and lowres_mse < LOWRES_BEST_MSE) or bool(full_mse is not None and full_mse < FULL_TEACHER_BEST_MSE)
    return True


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


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = ordered_fieldnames(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def ordered_fieldnames(rows: Iterable[Dict[str, Any]]) -> List[str]:
    preferred = [
        "name",
        "group",
        "profile",
        "family",
        "campaign_schedule",
        "campaign_iterations",
        "lr",
        "scaledown",
        "compose_n",
        "smooth_warp",
        "smooth_grad",
        "update_l2",
        "promising",
    ]
    seen = set()
    fieldnames: List[str] = []
    for key in preferred:
        if any(key in row for row in rows):
            fieldnames.append(key)
            seen.add(key)
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    return fieldnames


def build_rankings(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    complete = [row for row in rows if row.get("status") == "complete"]
    lowres = sorted_with_metric(complete, "mse_vs_matching_lowres_ants_syn_teacher")
    full = sorted_with_metric(complete, "mse_vs_full_ants_teacher")
    fixed_balanced = sorted_with_metric(
        [row for row in complete if metric_lt(row, "mse_vs_matching_lowres_ants_syn_teacher", 0.0095)], "mse_vs_fixed"
    )
    update_balanced = sorted_with_metric(
        [row for row in complete if metric_between(row, "update_l2", 0.3, 5.0)], "mse_vs_matching_lowres_ants_syn_teacher"
    )
    return {
        "lowres": lowres,
        "full_teacher": full,
        "fixed_balanced": fixed_balanced,
        "update_balanced": update_balanced,
    }


def sorted_with_metric(rows: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    return sorted([row for row in rows if optional_float(row.get(key)) is not None], key=lambda row: optional_float(row.get(key)) or math.inf)


def metric_lt(row: Dict[str, Any], key: str, limit: float) -> bool:
    value = optional_float(row.get(key))
    return value is not None and value < limit


def metric_between(row: Dict[str, Any], key: str, low: float, high: float) -> bool:
    value = optional_float(row.get(key))
    return value is not None and low <= value <= high


def optional_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def summarize_campaign(
    args: argparse.Namespace, candidates: List[Candidate], rows: List[Dict[str, Any]], elapsed_seconds: float, final: bool = False
) -> Dict[str, Any]:
    rankings = build_rankings(rows)
    statuses: Dict[str, int] = {}
    for row in rows:
        statuses[str(row.get("status", ""))] = statuses.get(str(row.get("status", "")), 0) + 1
    best_lowres = rankings["lowres"][0] if rankings["lowres"] else None
    best_full = rankings["full_teacher"][0] if rankings["full_teacher"] else None
    syn_best = next((row for row in rankings["lowres"] if row.get("family") == "syn"), None)
    acceptance = {
        "beats_v2_lowres_mse": bool(best_lowres and optional_float(best_lowres.get("mse_vs_matching_lowres_ants_syn_teacher")) < LOWRES_BEST_MSE),
        "beats_v2_full_teacher_mse": bool(best_full and optional_float(best_full.get("mse_vs_full_ants_teacher")) < FULL_TEACHER_BEST_MSE),
        "syn_within_10pct_lowres_and_fixed_ok": bool(
            syn_best
            and optional_float(syn_best.get("mse_vs_matching_lowres_ants_syn_teacher")) <= LOWRES_BEST_MSE * 1.1
            and optional_float(syn_best.get("mse_vs_fixed")) is not None
            and optional_float(syn_best.get("mse_vs_fixed")) < 0.0645
        ),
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
        "acceptance": acceptance,
        "accepted": any(acceptance.values()),
        "best_lowres": compact_row(best_lowres),
        "best_full_teacher": compact_row(best_full),
        "best_fixed_balanced": compact_row(rankings["fixed_balanced"][0] if rankings["fixed_balanced"] else None),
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
