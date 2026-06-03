"""Time-budgeted ANTs-parity campaign runner.

The runner is orchestration-only: each candidate delegates to
``fireants.scripts.ants_parity_calibration`` so registration semantics remain in
the owner modules and the canonical calibration harness.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass(frozen=True)
class Candidate:
    name: str
    phase: str
    flags: List[str]
    note: str
    rigid_seed_name: Optional[str] = None


RIGID_SEEDS = [
    ("rigid_lr010", ["--rigid-lr", "0.1"], "Canonical rigid seed."),
    ("rigid_lr005", ["--rigid-lr", "0.05"], "Teacher-leaning rigid seed from prior calibration."),
]
AFFINE_INITS = ["rigid", "identity", "cof", "teacher"]
AFFINE_CENTER_MODES = [
    ("center_on", ["--affine-around-center"]),
    ("center_off", ["--no-affine-around-center"]),
]
AFFINE_OPTIMIZERS = ["Adam", "SGD"]
AFFINE_LRS = ["0.1", "0.02", "0.005", "0.001"]
FULL_AFFINE_LRS = {"0.02", "0.005"}


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    write_campaign_config(output_root, args)

    deadline = time.monotonic() + float(args.stop_after_hours) * 3600.0
    results: List[Dict[str, Any]] = []

    if str(args.campaign_profile) in {"targeted-affine-v2", "targeted-affine-v3", "targeted-affine-v4"}:
        results.extend(run_targeted_affine(args, output_root, deadline))
        write_comparison(output_root, results)
        return 0

    affine_candidates = build_affine_candidates()
    results.extend(
        run_candidate_queue(
            affine_candidates,
            args,
            output_root,
            deadline,
            results,
        )
    )
    affine_results = [row for row in results if row.get("phase") == "affine" and row.get("status") in {"complete", "skipped"}]
    syn_candidates = build_syn_candidates(select_global_profiles(affine_results))
    results.extend(
        run_candidate_queue(
            syn_candidates,
            args,
            output_root,
            deadline,
            results,
        )
    )
    write_comparison(output_root, results)
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a time-budgeted ANTs-parity calibration campaign.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--stop-after-hours", type=float, default=7.0)
    parser.add_argument("--warped-extension", default=".nii.gz")
    parser.add_argument("--campaign-profile", default="broad", choices=["broad", "targeted-affine-v2", "targeted-affine-v3", "targeted-affine-v4"])
    parser.add_argument("--threads-per-worker", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Skip candidates that already have metrics.json.")
    parser.add_argument("--progress-bar", action="store_true")
    return parser.parse_args(argv)


def build_affine_candidates() -> List[Candidate]:
    candidates: List[Candidate] = []
    for seed_name, seed_flags, seed_note in RIGID_SEEDS:
        for init in AFFINE_INITS:
            for center_name, center_flags in AFFINE_CENTER_MODES:
                candidates.append(
                    Candidate(
                        name=f"affine_{seed_name}_init_{init}_{center_name}_zero",
                        phase="affine",
                        flags=[
                            *seed_flags,
                            "--affine-init",
                            init,
                            *center_flags,
                            "--affine-optimizer",
                            "Adam",
                            "--affine-lr",
                            "0.1",
                            "--affine-iterations",
                            "0,0,0,0",
                            "--no-include-syn",
                        ],
                        note=f"{seed_note} Affine init {init}, {center_name}, zero affine baseline.",
                    )
                )
                for optimizer in AFFINE_OPTIMIZERS:
                    for lr in AFFINE_LRS:
                        candidates.append(
                            Candidate(
                                name=f"affine_{seed_name}_init_{init}_{center_name}_{optimizer.lower()}_lr{lr_name(lr)}_bounded",
                                phase="affine",
                                flags=[
                                    *seed_flags,
                                    "--affine-init",
                                    init,
                                    *center_flags,
                                    "--affine-optimizer",
                                    optimizer,
                                    "--affine-lr",
                                    lr,
                                    "--affine-iterations",
                                    "50,50,0,0",
                                    "--no-include-syn",
                                ],
                                note=f"{seed_note} Bounded affine with init {init}, {center_name}, {optimizer}, LR {lr}.",
                            )
                        )
                    for lr in sorted(FULL_AFFINE_LRS):
                        candidates.append(
                            Candidate(
                                name=f"affine_{seed_name}_init_{init}_{center_name}_{optimizer.lower()}_lr{lr_name(lr)}_full",
                                phase="affine",
                                flags=[
                                    *seed_flags,
                                    "--affine-init",
                                    init,
                                    *center_flags,
                                    "--affine-optimizer",
                                    optimizer,
                                    "--affine-lr",
                                    lr,
                                    "--affine-iterations",
                                    "200,200,200,0",
                                    "--no-include-syn",
                                ],
                                note=f"{seed_note} Full affine subset with init {init}, {center_name}, {optimizer}, LR {lr}.",
                            )
                        )
    return candidates


def run_targeted_affine(args: argparse.Namespace, output_root: Path, deadline: float) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    serial_args = argparse.Namespace(**{**vars(args), "max_workers": 1})
    prewarm = build_targeted_rigid_cache_candidates()
    results.extend(run_candidate_queue(prewarm, serial_args, output_root, deadline, results))

    if str(args.campaign_profile) == "targeted-affine-v4":
        bounded = build_targeted_v4_affine_candidates()
    elif str(args.campaign_profile) == "targeted-affine-v3":
        bounded = build_targeted_v3_affine_candidates()
    else:
        bounded = build_targeted_bounded_affine_candidates()
    results.extend(run_candidate_queue(bounded, args, output_root, deadline, results))

    affine_rows = [row for row in results if row.get("phase") == "affine" and row.get("status") in {"complete", "skipped"}]
    full_limit = 32 if str(args.campaign_profile) == "targeted-affine-v4" else 72 if str(args.campaign_profile) == "targeted-affine-v3" else 24
    full_candidates = build_targeted_full_affine_candidates(select_targeted_full_profiles(affine_rows, limit=full_limit))
    results.extend(run_candidate_queue(full_candidates, args, output_root, deadline, results))

    affine_rows = [row for row in results if row.get("phase") == "affine" and row.get("status") in {"complete", "skipped"}]
    syn_limit = 4 if str(args.campaign_profile) in {"targeted-affine-v3", "targeted-affine-v4"} else 3
    syn_candidates = build_targeted_syn_candidates(select_targeted_syn_profiles(affine_rows, limit=syn_limit))
    results.extend(run_candidate_queue(syn_candidates, args, output_root, deadline, results))
    return results


def build_targeted_rigid_cache_candidates() -> List[Candidate]:
    return [
        Candidate(
            name=f"rigid_cache_{seed_name}",
            phase="rigid_cache",
            flags=[*seed_flags, "--stop-after-rigid", "--no-include-syn"],
            note=f"{seed_note} Rigid cache prewarm.",
            rigid_seed_name=seed_name,
        )
        for seed_name, seed_flags, seed_note in RIGID_SEEDS
    ]


def build_targeted_bounded_affine_candidates() -> List[Candidate]:
    candidates: List[Candidate] = []
    for seed_name, seed_flags, seed_note in RIGID_SEEDS:
        for init in ("rigid", "cof"):
            for center_name, center_flags in AFFINE_CENTER_MODES:
                for optimizer in AFFINE_OPTIMIZERS:
                    for lr in ("0.0005", "0.001", "0.002", "0.005", "0.01"):
                        candidates.append(
                            Candidate(
                                name=f"affine_{seed_name}_init_{init}_{center_name}_{optimizer.lower()}_lr{lr_name(lr)}_bounded",
                                phase="affine",
                                flags=[
                                    *seed_flags,
                                    "--affine-init",
                                    init,
                                    *center_flags,
                                    "--affine-optimizer",
                                    optimizer,
                                    "--affine-lr",
                                    lr,
                                    "--affine-iterations",
                                    "50,50,0,0",
                                    "--no-include-syn",
                                ],
                                note=f"{seed_note} Targeted bounded affine with init {init}, {center_name}, {optimizer}, LR {lr}.",
                                rigid_seed_name=seed_name,
                            )
                        )
        for center_name, center_flags in AFFINE_CENTER_MODES:
            candidates.append(
                Candidate(
                    name=f"affine_{seed_name}_init_teacher_{center_name}_zero_anchor",
                    phase="affine",
                    flags=[
                        *seed_flags,
                        "--affine-init",
                        "teacher",
                        *center_flags,
                        "--affine-optimizer",
                        "SGD",
                        "--affine-lr",
                        "0.001",
                        "--affine-iterations",
                        "0,0,0,0",
                        "--no-include-syn",
                    ],
                    note=f"{seed_note} Teacher affine representation anchor with {center_name}.",
                    rigid_seed_name=seed_name,
                )
            )
            for lr in ("0.001", "0.005"):
                candidates.append(
                    Candidate(
                        name=f"affine_{seed_name}_init_teacher_{center_name}_sgd_lr{lr_name(lr)}_bounded_anchor",
                        phase="affine",
                        flags=[
                            *seed_flags,
                            "--affine-init",
                            "teacher",
                            *center_flags,
                            "--affine-optimizer",
                            "SGD",
                            "--affine-lr",
                            lr,
                            "--affine-iterations",
                            "50,50,0,0",
                            "--no-include-syn",
                        ],
                        note=f"{seed_note} Teacher affine low-LR sanity anchor with {center_name}, SGD, LR {lr}.",
                        rigid_seed_name=seed_name,
                    )
                )
    return candidates


def build_targeted_v3_affine_candidates() -> List[Candidate]:
    candidates: List[Candidate] = []
    sgd_lrs = ("0.0001", "0.0002", "0.0005", "0.001", "0.0015", "0.002", "0.003", "0.005", "0.01")
    adam_lrs = ("0.0002", "0.0005", "0.001", "0.002")
    schedules = (
        ("bounded", "50,50,0,0"),
        ("medium", "100,100,50,0"),
    )
    seed_order = [RIGID_SEEDS[1], RIGID_SEEDS[0]]
    for seed_name, seed_flags, seed_note in seed_order:
        for init in ("rigid", "cof", "identity"):
            for center_name, center_flags in AFFINE_CENTER_MODES:
                candidates.append(
                    Candidate(
                        name=f"affine_{seed_name}_init_{init}_{center_name}_zero",
                        phase="affine",
                        flags=[
                            *seed_flags,
                            "--affine-init",
                            init,
                            *center_flags,
                            "--affine-optimizer",
                            "SGD",
                            "--affine-lr",
                            "0.001",
                            "--affine-iterations",
                            "0,0,0,0",
                            "--no-include-syn",
                        ],
                        note=f"{seed_note} v3 zero affine baseline with init {init}, {center_name}.",
                        rigid_seed_name=seed_name,
                    )
                )
                for suffix, iterations in schedules:
                    for optimizer, lrs in (("SGD", sgd_lrs), ("Adam", adam_lrs)):
                        for lr in lrs:
                            candidates.append(
                                Candidate(
                                    name=f"affine_{seed_name}_init_{init}_{center_name}_{optimizer.lower()}_lr{lr_name(lr)}_{suffix}",
                                    phase="affine",
                                    flags=[
                                        *seed_flags,
                                        "--affine-init",
                                        init,
                                        *center_flags,
                                        "--affine-optimizer",
                                        optimizer,
                                        "--affine-lr",
                                        lr,
                                        "--affine-iterations",
                                        iterations,
                                        "--no-include-syn",
                                    ],
                                    note=(
                                        f"{seed_note} v3 {suffix} affine with init {init}, "
                                        f"{center_name}, {optimizer}, LR {lr}."
                                    ),
                                    rigid_seed_name=seed_name,
                                )
                            )
        for center_name, center_flags in AFFINE_CENTER_MODES:
            candidates.append(
                Candidate(
                    name=f"affine_{seed_name}_init_teacher_{center_name}_zero_anchor",
                    phase="affine",
                    flags=[
                        *seed_flags,
                        "--affine-init",
                        "teacher",
                        *center_flags,
                        "--affine-optimizer",
                        "SGD",
                        "--affine-lr",
                        "0.001",
                        "--affine-iterations",
                        "0,0,0,0",
                        "--no-include-syn",
                    ],
                    note=f"{seed_note} v3 teacher affine representation anchor with {center_name}.",
                    rigid_seed_name=seed_name,
                )
            )
            for lr in ("0.001", "0.005"):
                candidates.append(
                    Candidate(
                        name=f"affine_{seed_name}_init_teacher_{center_name}_sgd_lr{lr_name(lr)}_bounded_anchor",
                        phase="affine",
                        flags=[
                            *seed_flags,
                            "--affine-init",
                            "teacher",
                            *center_flags,
                            "--affine-optimizer",
                            "SGD",
                            "--affine-lr",
                            lr,
                            "--affine-iterations",
                            "50,50,0,0",
                            "--no-include-syn",
                        ],
                        note=f"{seed_note} v3 teacher affine low-LR sanity anchor with {center_name}, SGD, LR {lr}.",
                        rigid_seed_name=seed_name,
                    )
                )
    return candidates


def build_targeted_v4_affine_candidates() -> List[Candidate]:
    candidates: List[Candidate] = []
    seed_name, seed_flags, seed_note = RIGID_SEEDS[1]
    schedules = (
        ("bounded", "50,50,0,0"),
        ("medium", "100,100,50,0"),
    )
    for mi_suffix, mi_flags in (
        ("mi_full", ["--mi-sampling-strategy", "none", "--mi-sampling-fraction", "1.0"]),
    ):
        for init in ("rigid", "cof"):
            for center_name, center_flags in AFFINE_CENTER_MODES:
                candidates.append(
                    Candidate(
                        name=f"affine_{seed_name}_{mi_suffix}_init_{init}_{center_name}_zero",
                        phase="affine",
                        flags=[
                            *seed_flags,
                            *mi_flags,
                            "--affine-init",
                            init,
                            *center_flags,
                            "--affine-optimizer",
                            "SGD",
                            "--affine-lr",
                            "0.001",
                            "--affine-iterations",
                            "0,0,0,0",
                            "--no-include-syn",
                        ],
                        note=f"{seed_note} v4 zero affine baseline with {mi_suffix}, init {init}, {center_name}.",
                        rigid_seed_name=seed_name,
                    )
                )
                for suffix, iterations in schedules:
                    for optimizer, lrs in (("SGD", ("0.0005", "0.001", "0.0015", "0.002", "0.003", "0.005")), ("Adam", ("0.0001", "0.0002", "0.0005", "0.001"))):
                        for lr in lrs:
                            candidates.append(
                                Candidate(
                                    name=(
                                        f"affine_{seed_name}_{mi_suffix}_init_{init}_{center_name}_"
                                        f"{optimizer.lower()}_lr{lr_name(lr)}_{suffix}"
                                    ),
                                    phase="affine",
                                    flags=[
                                        *seed_flags,
                                        *mi_flags,
                                        "--affine-init",
                                        init,
                                        *center_flags,
                                        "--affine-optimizer",
                                        optimizer,
                                        "--affine-lr",
                                        lr,
                                        "--affine-iterations",
                                        iterations,
                                        "--no-include-syn",
                                    ],
                                    note=(
                                        f"{seed_note} v4 {suffix} affine with {mi_suffix}, init {init}, "
                                        f"{center_name}, {optimizer}, LR {lr}."
                                    ),
                                    rigid_seed_name=seed_name,
                                )
                            )
        for center_name, center_flags in AFFINE_CENTER_MODES:
            for lr in ("0.001", "0.005"):
                candidates.append(
                    Candidate(
                        name=f"affine_{seed_name}_{mi_suffix}_init_teacher_{center_name}_sgd_lr{lr_name(lr)}_bounded_anchor",
                        phase="affine",
                        flags=[
                            *seed_flags,
                            *mi_flags,
                            "--affine-init",
                            "teacher",
                            *center_flags,
                            "--affine-optimizer",
                            "SGD",
                            "--affine-lr",
                            lr,
                            "--affine-iterations",
                            "50,50,0,0",
                            "--no-include-syn",
                        ],
                        note=f"{seed_note} v4 teacher affine anchor with {mi_suffix}, {center_name}, SGD, LR {lr}.",
                        rigid_seed_name=seed_name,
                    )
                )
    return candidates


def select_targeted_full_profiles(rows: List[Dict[str, Any]], limit: int = 24) -> List[Dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if any(fragment in str(row.get("candidate", "")) for fragment in ("_bounded", "_medium"))
        and "_init_teacher_" not in str(row.get("candidate", ""))
        and row.get("affine_teacher_mse") != ""
    ]
    ranked = sorted(
        candidates,
        key=lambda row: (
            not row_bool(row.get("strict_gate_passed")),
            float(row.get("affine_teacher_mse", "inf")),
            float(row.get("affine_fixed_mse", "inf")),
        ),
    )
    return ranked[:limit]


def build_targeted_full_affine_candidates(rows: List[Dict[str, Any]]) -> List[Candidate]:
    candidates: List[Candidate] = []
    for row in rows:
        base_name = str(row["candidate"])
        flags = flags_as_list(row.get("flags", []))
        flags = replace_flag_value(flags, "--affine-iterations", "200,200,200,0")
        candidates.append(
            Candidate(
                name=base_name.replace("_bounded", "_bounded_full_followup").replace("_medium", "_medium_full_followup"),
                phase="affine",
                flags=flags,
                note=f"Full affine follow-up selected from {base_name}.",
                rigid_seed_name=seed_name_from_candidate(base_name),
            )
        )
    return candidates


def select_targeted_syn_profiles(rows: List[Dict[str, Any]], limit: int = 3) -> List[Dict[str, Any]]:
    non_teacher = [
        row
        for row in rows
        if "_init_teacher_" not in str(row.get("candidate", ""))
        and row.get("affine_teacher_mse") != ""
    ]
    teacher = [
        row
        for row in rows
        if "_init_teacher_" in str(row.get("candidate", ""))
        and row.get("affine_teacher_mse") != ""
    ]
    selected: List[Dict[str, Any]] = []
    strict_non_teacher = [row for row in non_teacher if row_bool(row.get("strict_gate_passed"))]
    zero_baseline = [row for row in non_teacher if "_zero" in str(row.get("candidate", ""))]
    for subset in (
        strict_non_teacher,
        non_teacher,
        teacher,
        zero_baseline,
    ):
        if not subset:
            continue
        ranked = sorted(
            subset,
            key=lambda row: (
                not row_bool(row.get("strict_gate_passed")),
                float(row.get("affine_teacher_mse", "inf")),
                float(row.get("affine_fixed_mse", "inf")),
            ),
        )
        if ranked[0] not in selected:
            selected.append(ranked[0])
    return selected[:limit]


def build_targeted_syn_candidates(global_profiles: List[Dict[str, Any]]) -> List[Candidate]:
    syn_variants = [
        (
            "syn_no_full_res",
            ["--include-syn", "--syn-scales", "12,8,4,2", "--syn-iterations", "100,100,100,100", "--syn-smoothing-sigmas", "4,3,2,1"],
            "Targeted SyN diagnostic without full-resolution scale.",
        ),
        (
            "syn_short_full_res",
            [
                "--include-syn",
                "--syn-scales",
                "12,8,4,2,1",
                "--syn-iterations",
                "100,100,100,50,1",
                "--syn-smoothing-sigmas",
                "4,3,2,1,0",
            ],
            "Targeted SyN diagnostic with one full-resolution iteration.",
        ),
        (
            "syn_scaledown_no_full_res",
            [
                "--include-syn",
                "--syn-scaledown",
                "--syn-compose-n",
                "1",
                "--syn-scales",
                "12,8,4,2",
                "--syn-iterations",
                "100,100,100,100",
                "--syn-smoothing-sigmas",
                "4,3,2,1",
            ],
            "Targeted SyN diagnostic with scaledown updates and no full-resolution scale.",
        ),
    ]
    candidates: List[Candidate] = []
    for profile in global_profiles:
        base_flags = [flag for flag in flags_as_list(profile.get("flags", [])) if flag != "--no-include-syn"]
        base_name = str(profile["candidate"])
        for suffix, syn_flags, note in syn_variants:
            candidates.append(
                Candidate(
                    name=f"{base_name}_{suffix}",
                    phase="syn",
                    flags=[*base_flags, *syn_flags],
                    note=f"{note} Seeded from {base_name}.",
                    rigid_seed_name=seed_name_from_candidate(base_name),
                )
            )
    return candidates


def build_syn_candidates(global_profiles: List[Dict[str, Any]]) -> List[Candidate]:
    syn_variants = [
        (
            "syn_no_full_res",
            ["--include-syn", "--syn-scales", "12,8,4,2", "--syn-iterations", "100,100,100,100", "--syn-smoothing-sigmas", "4,3,2,1"],
            "SyN without full-resolution scale.",
        ),
        (
            "syn_short_full_res",
            [
                "--include-syn",
                "--syn-scales",
                "12,8,4,2,1",
                "--syn-iterations",
                "100,100,100,50,1",
                "--syn-smoothing-sigmas",
                "4,3,2,1,0",
            ],
            "SyN with a single full-resolution iteration.",
        ),
        (
            "syn_adam_lr001",
            [
                "--include-syn",
                "--syn-optimizer",
                "Adam",
                "--syn-lr",
                "0.01",
                "--syn-scales",
                "12,8,4,2",
                "--syn-iterations",
                "100,100,100,100",
                "--syn-smoothing-sigmas",
                "4,3,2,1",
            ],
            "Adam SyN without full-resolution scale.",
        ),
        (
            "syn_cc5",
            [
                "--include-syn",
                "--syn-cc-kernel-size",
                "5",
                "--syn-scales",
                "12,8,4,2",
                "--syn-iterations",
                "100,100,100,100",
                "--syn-smoothing-sigmas",
                "4,3,2,1",
            ],
            "CC kernel 5 SyN without full-resolution scale.",
        ),
    ]
    candidates: List[Candidate] = []
    for profile in global_profiles:
        base_flags = [flag for flag in profile.get("flags", []) if flag != "--no-include-syn"]
        base_name = str(profile["candidate"])
        for suffix, syn_flags, note in syn_variants:
            candidates.append(
                Candidate(
                    name=f"{base_name}_{suffix}",
                    phase="syn",
                    flags=[*base_flags, *syn_flags],
                    note=f"{note} Seeded from {base_name}.",
                )
            )
    return candidates


def select_global_profiles(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    complete = [row for row in rows if row.get("status") in {"complete", "skipped"} and row.get("affine_teacher_mse") != ""]
    ranked = sorted(
        complete,
        key=lambda row: (
            float(row.get("affine_teacher_mse", "inf")),
            float(row.get("affine_fixed_mse", "inf")),
        ),
    )
    selected = ranked[:4]
    affine_improved = any(
        float(row.get("affine_delta_teacher_mse", "inf")) <= 0.0 and float(row.get("affine_delta_fixed_mse", "inf")) <= 0.0
        for row in complete
    )
    if not affine_improved:
        best_rigid_only = first_by_name_fragment(ranked, "_zero")
        best_teacher_init = first_by_name_fragment(ranked, "_init_teacher_")
        for extra in (best_rigid_only, best_teacher_init):
            if extra is not None and extra not in selected:
                selected.append(extra)
    return selected[:4]


def first_by_name_fragment(rows: List[Dict[str, Any]], fragment: str) -> Optional[Dict[str, Any]]:
    for row in rows:
        if fragment in str(row["candidate"]):
            return row
    return None


def flags_as_list(flags: Any) -> List[str]:
    if isinstance(flags, list):
        return [str(flag) for flag in flags]
    return str(flags).split()


def replace_flag_value(flags: List[str], flag_name: str, value: str) -> List[str]:
    if flag_name not in flags:
        return [*flags, flag_name, value]
    updated = list(flags)
    index = updated.index(flag_name)
    if index + 1 >= len(updated):
        raise ValueError(f"Flag {flag_name} has no value")
    updated[index + 1] = value
    return updated


def seed_name_from_candidate(candidate_name: str) -> Optional[str]:
    for seed_name, _, _ in RIGID_SEEDS:
        if seed_name in candidate_name:
            return seed_name
    return None


def rigid_cache_dir(output_root: Path, seed_name: str) -> Path:
    return output_root / "rigid_cache" / seed_name


def run_candidate_queue(
    candidates: List[Candidate],
    args: argparse.Namespace,
    output_root: Path,
    deadline: float,
    prior_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    pending = list(candidates)
    futures: Dict[Any, Candidate] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as executor:
        while pending or futures:
            while pending and len(futures) < max(1, int(args.max_workers)) and time.monotonic() < deadline:
                candidate = pending.pop(0)
                candidate_dir = output_root / candidate.phase / candidate.name
                if args.resume and (candidate_dir / "metrics.json").exists():
                    results.append(load_result(candidate, candidate_dir, skipped=True))
                    write_comparison(output_root, [*prior_results, *results])
                    continue
                futures[executor.submit(run_candidate, candidate, args, output_root)] = candidate
            if not futures:
                break
            done, _ = wait(futures, timeout=15.0, return_when=FIRST_COMPLETED)
            if not done:
                continue
            for future in done:
                candidate = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "candidate": candidate.name,
                        "phase": candidate.phase,
                        "status": "runner_exception",
                        "error": str(exc),
                    }
                results.append(result)
                write_comparison(output_root, [*prior_results, *results])
            if time.monotonic() >= deadline and not futures:
                break
    return results


def run_candidate(candidate: Candidate, args: argparse.Namespace, output_root: Path) -> Dict[str, Any]:
    candidate_dir = output_root / candidate.phase / candidate.name
    cmd = build_command(candidate, args, candidate_dir)
    started = time.perf_counter()
    log_path = candidate_dir / "run.log"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False, env=subprocess_env(args))
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        return {
            "candidate": candidate.name,
            "phase": candidate.phase,
            "status": "failed",
            "returncode": completed.returncode,
            "elapsed_seconds": elapsed,
            "output_dir": str(candidate_dir),
            "note": candidate.note,
            "flags": candidate.flags,
        }
    result = load_result(candidate, candidate_dir, skipped=False)
    result["elapsed_seconds"] = elapsed
    return result


def build_command(candidate: Candidate, args: argparse.Namespace, candidate_dir: Path) -> List[str]:
    flags = list(candidate.flags)
    if str(args.campaign_profile) in {"targeted-affine-v2", "targeted-affine-v3", "targeted-affine-v4"} and candidate.rigid_seed_name is not None:
        flags = [
            "--rigid-cache-dir",
            str(rigid_cache_dir(Path(args.output_root), candidate.rigid_seed_name)),
            *flags,
        ]
    cmd = [
        sys.executable,
        "-m",
        "fireants.scripts.ants_parity_calibration",
        "--output-dir",
        str(candidate_dir),
        "--device",
        str(args.device),
        "--warped-extension",
        str(args.warped_extension),
        "--skip-default-payloads",
        "--torch-threads",
        str(worker_threads(args)),
        *flags,
    ]
    if args.progress_bar:
        cmd.append("--progress-bar")
    return cmd


def subprocess_env(args: argparse.Namespace) -> Dict[str, str]:
    env = dict(os.environ)
    threads = worker_threads(args)
    env.setdefault("OMP_NUM_THREADS", str(threads))
    env.setdefault("MKL_NUM_THREADS", str(threads))
    env.setdefault("NUMEXPR_NUM_THREADS", str(threads))
    return env


def worker_threads(args: argparse.Namespace) -> int:
    explicit = int(getattr(args, "threads_per_worker", 0) or 0)
    if explicit > 0:
        return explicit
    return max(1, (os.cpu_count() or 1) // max(1, int(args.max_workers)))


def load_result(candidate: Candidate, candidate_dir: Path, skipped: bool) -> Dict[str, Any]:
    metrics_path = candidate_dir / "metrics.json"
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    stages = {stage["stage"]: stage for stage in data["stages"]}
    rigid = stages.get("rigid", {})
    affine = stages.get("rigid_affine", {})
    syn = stages.get("rigid_affine_syn", {})
    row = {
        "candidate": candidate.name,
        "phase": candidate.phase,
        "status": "skipped" if skipped else "complete",
        "returncode": 0,
        "output_dir": str(candidate_dir),
        "note": candidate.note,
        "flags": candidate.flags,
        "strict_gate_passed": data["strict_trend_gate"]["passed"],
        "failed_stages": failed_stage_names(data["strict_trend_gate"]["checks"]),
        "rigid_seconds": rigid.get("seconds", ""),
        "affine_seconds": affine.get("seconds", ""),
        "syn_seconds": syn.get("seconds", ""),
        **metric_columns("rigid", rigid),
        **metric_columns("affine", affine),
        **metric_columns("syn", syn),
        **delta_columns("affine", rigid, affine),
        **delta_columns("syn", affine, syn),
        **diagnostic_columns(data),
    }
    return row


def failed_stage_names(checks: Iterable[Dict[str, Any]]) -> str:
    return ",".join(str(check["stage"]) for check in checks if not check.get("passed"))


def metric_columns(prefix: str, stage: Dict[str, Any]) -> Dict[str, Any]:
    fixed = stage.get("metrics_vs_fixed", {})
    teacher = stage.get("metrics_vs_teacher", {})
    return {
        f"{prefix}_fixed_mse": fixed.get("mse", ""),
        f"{prefix}_fixed_mae": fixed.get("mae", ""),
        f"{prefix}_fixed_ncc": fixed.get("ncc", ""),
        f"{prefix}_teacher_mse": teacher.get("mse", ""),
        f"{prefix}_teacher_mae": teacher.get("mae", ""),
        f"{prefix}_teacher_ncc": teacher.get("ncc", ""),
    }


def diagnostic_columns(data: Dict[str, Any]) -> Dict[str, Any]:
    affine = data.get("affine_diagnostics", {})
    syn = data.get("syn_diagnostics", {})
    final_vs_teacher = affine.get("delta_final_vs_teacher", {})
    final_vs_initial = affine.get("delta_final_vs_initial", {})
    composed = syn.get("composed_warp", {})
    updates = syn.get("updates", {})
    update_scales = updates.get("by_scale", {})
    max_forward_update = max((float(scale.get("max_forward_update_l2", 0.0)) for scale in update_scales.values()), default="")
    max_reverse_update = max((float(scale.get("max_reverse_update_l2", 0.0)) for scale in update_scales.values()), default="")
    max_forward_grad = max((float(scale.get("max_forward_grad_l2", 0.0)) for scale in update_scales.values()), default="")
    max_reverse_grad = max((float(scale.get("max_reverse_grad_l2", 0.0)) for scale in update_scales.values()), default="")
    return {
        "affine_final_vs_teacher_frobenius": final_vs_teacher.get("frobenius", ""),
        "affine_final_vs_teacher_max_abs": final_vs_teacher.get("max_abs", ""),
        "affine_final_vs_initial_frobenius": final_vs_initial.get("frobenius", ""),
        "affine_final_vs_initial_max_abs": final_vs_initial.get("max_abs", ""),
        "syn_composed_warp_l2": composed.get("l2", ""),
        "syn_composed_warp_magnitude_mean": composed.get("magnitude_mean", ""),
        "syn_composed_warp_magnitude_max": composed.get("magnitude_max", ""),
        "syn_update_record_count": updates.get("count", ""),
        "syn_max_forward_grad_l2": max_forward_grad,
        "syn_max_reverse_grad_l2": max_reverse_grad,
        "syn_max_forward_update_l2": max_forward_update,
        "syn_max_reverse_update_l2": max_reverse_update,
    }


def delta_columns(prefix: str, previous: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Any]:
    if not previous or not current:
        return {}
    previous_fixed = previous["metrics_vs_fixed"]
    current_fixed = current["metrics_vs_fixed"]
    previous_teacher = previous["metrics_vs_teacher"]
    current_teacher = current["metrics_vs_teacher"]
    return {
        f"{prefix}_delta_fixed_mse": current_fixed["mse"] - previous_fixed["mse"],
        f"{prefix}_delta_fixed_mae": current_fixed["mae"] - previous_fixed["mae"],
        f"{prefix}_delta_fixed_ncc": current_fixed["ncc"] - previous_fixed["ncc"],
        f"{prefix}_delta_teacher_mse": current_teacher["mse"] - previous_teacher["mse"],
        f"{prefix}_delta_teacher_mae": current_teacher["mae"] - previous_teacher["mae"],
        f"{prefix}_delta_teacher_ncc": current_teacher["ncc"] - previous_teacher["ncc"],
    }


def write_comparison(output_root: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    json_path = output_root / "comparison.json"
    csv_path = output_root / "comparison.csv"
    serializable_rows = [serialize_row(row) for row in rows]
    json_path.write_text(json.dumps(serializable_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fieldnames = sorted({key for row in serializable_rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(serializable_rows)


def serialize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(row)
    if isinstance(result.get("flags"), list):
        result["flags"] = " ".join(str(flag) for flag in result["flags"])
    return result


def write_campaign_config(output_root: Path, args: argparse.Namespace) -> None:
    profile = str(args.campaign_profile)
    config = {
        "campaign_profile": profile,
        "device": str(args.device),
        "max_workers": int(args.max_workers),
        "threads_per_worker": worker_threads(args),
        "stop_after_hours": float(args.stop_after_hours),
        "warped_extension": str(args.warped_extension),
    }
    if profile in {"targeted-affine-v2", "targeted-affine-v3", "targeted-affine-v4"}:
        if profile == "targeted-affine-v4":
            bounded_count = len(build_targeted_v4_affine_candidates())
            full_limit = 32
            syn_limit = 12
        elif profile == "targeted-affine-v3":
            bounded_count = len(build_targeted_v3_affine_candidates())
            full_limit = 72
            syn_limit = 12
        else:
            bounded_count = len(build_targeted_bounded_affine_candidates())
            full_limit = 24
            syn_limit = 9
        config.update(
            {
                "rigid_cache_candidate_count": len(build_targeted_rigid_cache_candidates()),
                "bounded_affine_candidate_count": bounded_count,
                "full_affine_followup_limit": full_limit,
                "syn_diagnostic_limit": syn_limit,
            }
        )
    else:
        config["affine_candidate_count"] = len(build_affine_candidates())
    (output_root / "campaign_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def lr_name(lr: str) -> str:
    return lr.replace(".", "p")


def row_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


if __name__ == "__main__":
    raise SystemExit(main())
