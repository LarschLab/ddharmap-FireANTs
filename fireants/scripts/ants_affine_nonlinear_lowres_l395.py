"""Compare low-resolution nonlinear registration after ANTs affine init."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import SimpleITK as sitk
import torch

from fireants.io.image import BatchedImages, FakeBatchedImages, Image
from fireants.io.preprocessing import preprocess_pair_tensors
from fireants.registration.greedy import GreedyRegistration
from fireants.registration.syn import SyNRegistration
from fireants.scripts.ants_parity_calibration import (
    DEFAULT_FIXED,
    DEFAULT_MOVING,
    DEFAULT_TEACHER,
    DEFAULT_TEACHER_AFFINE,
    DEFAULT_TEACHER_WARP,
    default_device,
    image_geometry_matches,
    image_summary,
    load_affine_transform_tensor,
    pair_metrics,
    parse_winsorize,
    summarize_syn_diagnostics,
    summarize_syn_update_diagnostics,
    tensor_is_constant,
    transform_readable,
    warp_stats,
    write_fixed_space_image,
)


DEFAULT_OUTPUT_ROOT = Path("/Volumes/dataDrive/dataProcessing/FireANTs/testReg")
DEFAULT_ANTS_BIN_DIR = Path("/Users/ddharmap/ANTs/antsInstallExample/install/bin")
# Teacher profile SyN[0.25,6,0.1] (ddharmap-ANTs/ants_toRef.sh); variances in voxels^2.
ANTS_SYN_UPDATE_FIELD_VARIANCE_VOX = 6.0
ANTS_SYN_TOTAL_FIELD_VARIANCE_VOX = 0.1


@dataclass(frozen=True)
class Schedule:
    name: str
    scales: List[int]
    iterations: List[int]
    smoothing_sigmas: List[int]


SCHEDULES = {
    "12": Schedule(name="12", scales=[12], iterations=[200], smoothing_sigmas=[4]),
    "12x8": Schedule(name="12x8", scales=[12, 8], iterations=[200, 200], smoothing_sigmas=[4, 3]),
    "12x8x4": Schedule(name="12x8x4", scales=[12, 8, 4], iterations=[200, 200, 200], smoothing_sigmas=[4, 3, 2]),
}


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    run_comparison(args)
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time and score ANTs-affine-initialized low-resolution nonlinear L395 candidates."
    )
    parser.add_argument("--fixed", type=Path, default=DEFAULT_FIXED)
    parser.add_argument("--moving", type=Path, default=DEFAULT_MOVING)
    parser.add_argument("--full-teacher", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--ants-affine", type=Path, default=DEFAULT_TEACHER_AFFINE)
    parser.add_argument("--ants-warp", type=Path, default=DEFAULT_TEACHER_WARP)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--ants-bin-dir", type=Path, default=DEFAULT_ANTS_BIN_DIR)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--skip-ants-registration", action="store_true")
    parser.add_argument("--skip-fireants", action="store_true")
    parser.add_argument("--fireants-families", default="syn,greedy")
    parser.add_argument("--schedules", default="12,12x8")
    parser.add_argument("--fireants-iterations-override", default=None)
    parser.add_argument("--reuse-lowres-teachers-from", type=Path, default=None)
    parser.add_argument("--allow-missing-lowres-teachers", action="store_true")
    parser.add_argument("--fireants-diagnostics-level", choices=["updates", "full"], default="updates")
    parser.add_argument("--fireants-optimizer", default="SGD", choices=["SGD", "Adam"])
    parser.add_argument("--fireants-lr", type=float, default=0.25)
    parser.add_argument("--fireants-cc-kernel-size", type=int, default=9)
    # ANTs SyN[step, update_variance, total_variance] gives Gaussian *variances* in voxels:
    # update variance -> gradient smoothing, total variance -> warp smoothing.
    parser.add_argument("--fireants-smooth-warp-sigma", type=float, default=math.sqrt(ANTS_SYN_TOTAL_FIELD_VARIANCE_VOX))
    parser.add_argument("--fireants-smooth-grad-sigma", type=float, default=math.sqrt(ANTS_SYN_UPDATE_FIELD_VARIANCE_VOX))
    parser.add_argument("--fireants-step-normalization", default="per_voxel", choices=["per_voxel", "global_max"])
    parser.add_argument("--fireants-cc-smooth-nr", type=float, default=1e-5,
                        help="CC numerator epsilon; 0 removes the spurious force where one image is blank.")
    parser.add_argument("--fireants-compose-n", type=int, default=1)
    parser.add_argument("--fireants-per-axis-shrink", action=argparse.BooleanOptionalAction, default=False,
                        help="ANTs-style per-axis shrink factors from voxel spacing (e.g. 12 -> 12,12,4 for L395).")
    parser.add_argument("--fireants-scaledown", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--winsorize", default="0.05,0.95")
    parser.add_argument("--histogram-matching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warped-extension", default=".nii.gz")
    return parser.parse_args(argv)


def run_comparison(args: argparse.Namespace) -> Dict[str, Any]:
    if args.torch_threads is not None:
        torch.set_num_threads(max(1, int(args.torch_threads)))

    output_dir = Path(args.output_dir) if args.output_dir is not None else timestamped_output_dir(Path(args.output_root))
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in (args.fixed, args.moving, args.full_teacher, args.ants_affine):
        if not Path(path).exists():
            raise FileNotFoundError(path)

    fixed_batch = BatchedImages([Image.load_file(str(args.fixed), device="cpu")])
    full_teacher_batch = BatchedImages([Image.load_file(str(args.full_teacher), device="cpu")])
    fixed_tensor = fixed_batch().detach().cpu()
    full_teacher_tensor = full_teacher_batch().detach().cpu()
    schedules = selected_schedules(args)

    rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {
        "command_provenance": {
            "module": "fireants.scripts.ants_affine_nonlinear_lowres_l395",
            "command": "python -m fireants.scripts.ants_affine_nonlinear_lowres_l395",
            "args": stringify_args(args),
        },
        "fixed": image_summary(Path(args.fixed)),
        "moving": image_summary(Path(args.moving)),
        "full_ants_teacher": image_summary(Path(args.full_teacher)),
        "ants_affine": str(args.ants_affine),
        "ants_affine_readable": transform_readable(Path(args.ants_affine)),
        "ants_warp": str(args.ants_warp),
        "ants_warp_readable": transform_readable(Path(args.ants_warp)),
        "device": str(args.device),
        "torch_threads": torch.get_num_threads(),
        "schedules": {schedule.name: schedule_to_dict(schedule) for schedule in schedules},
        "rows": rows,
    }

    baseline_path = output_dir / f"ants_affine_baseline{args.warped_extension}"
    rows.append(
        run_ants_apply_affine(
            args,
            output_dir,
            baseline_path,
            fixed_batch,
            full_teacher_batch,
            fixed_tensor,
            full_teacher_tensor,
        )
    )

    lowres_teachers: Dict[str, Path] = reused_lowres_teachers(args, schedules)
    if not bool(args.skip_ants_registration):
        for schedule in schedules:
            row, teacher_path = run_ants_syn(args, output_dir, schedule, fixed_batch, fixed_tensor, full_teacher_tensor)
            rows.append(row)
            if row["status"] == "complete":
                lowres_teachers[schedule.name] = teacher_path

    if not bool(args.skip_fireants):
        rows.extend(run_fireants_candidates(args, output_dir, fixed_batch, full_teacher_batch, lowres_teachers))

    write_summary(output_dir, details)
    return details


def timestamped_output_dir(output_root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_root / f"ants_affine_nonlinear_lowres_l395_{stamp}"


def selected_schedules(args: argparse.Namespace) -> List[Schedule]:
    names = parse_csv_names(getattr(args, "schedules", "12,12x8"), "schedules")
    unknown = [name for name in names if name not in SCHEDULES]
    if unknown:
        raise ValueError(f"Unknown schedule(s): {', '.join(unknown)}")
    return [SCHEDULES[name] for name in names]


def selected_families(args: argparse.Namespace) -> List[str]:
    families = parse_csv_names(getattr(args, "fireants_families", "syn,greedy"), "fireants-families")
    unknown = [family for family in families if family not in {"syn", "greedy"}]
    if unknown:
        raise ValueError(f"Unknown FireANTs family/families: {', '.join(unknown)}")
    return families


def parse_csv_names(raw: str, label: str) -> List[str]:
    names = [value.strip().lower() for value in str(raw).split(",") if value.strip()]
    if not names:
        raise ValueError(f"--{label} must contain at least one value")
    return names


def fireants_iterations_for_schedule(args: argparse.Namespace, schedule: Schedule) -> List[int]:
    override = getattr(args, "fireants_iterations_override", None)
    if override is None or str(override).strip() == "":
        return list(schedule.iterations)

    values = parse_int_sequence(str(override), "fireants-iterations-override")
    if len(values) == 1:
        return values * len(schedule.iterations)
    if len(values) != len(schedule.iterations):
        raise ValueError(
            f"--fireants-iterations-override has {len(values)} value(s), "
            f"but schedule {schedule.name} needs 1 or {len(schedule.iterations)}"
        )
    return values


def parse_int_sequence(raw: str, label: str) -> List[int]:
    values = [value.strip() for value in str(raw).replace(",", "x").split("x") if value.strip()]
    if not values:
        raise ValueError(f"--{label} must contain at least one integer")
    parsed = [int(value) for value in values]
    if any(value < 0 for value in parsed):
        raise ValueError(f"--{label} values must be non-negative")
    return parsed


def reused_lowres_teachers(args: argparse.Namespace, schedules: List[Schedule]) -> Dict[str, Path]:
    root = getattr(args, "reuse_lowres_teachers_from", None)
    if root is None:
        return {}
    root = Path(root)
    teachers: Dict[str, Path] = {}
    for schedule in schedules:
        path = root / f"ants_affine_syn_{schedule.name}{args.warped_extension}"
        if not path.exists():
            if bool(getattr(args, "allow_missing_lowres_teachers", False)):
                continue
            raise FileNotFoundError(path)
        teachers[schedule.name] = path
    return teachers


def run_ants_apply_affine(
    args: argparse.Namespace,
    output_dir: Path,
    output_path: Path,
    fixed_batch: BatchedImages,
    full_teacher_batch: BatchedImages,
    fixed_tensor: torch.Tensor,
    full_teacher_tensor: torch.Tensor,
) -> Dict[str, Any]:
    cmd = [
        str(Path(args.ants_bin_dir) / "antsApplyTransforms"),
        "-d",
        "3",
        "-i",
        str(args.moving),
        "-r",
        str(args.fixed),
        "-o",
        str(output_path),
        "-t",
        str(args.ants_affine),
        "-n",
        "WelchWindowedSinc",
        "--float",
        "1",
    ]
    return run_external_candidate(
        method="ants_affine_baseline",
        backend="ANTs",
        schedule="affine_only",
        cmd=cmd,
        output_dir=output_dir,
        output_path=output_path,
        fixed_batch=fixed_batch,
        fixed_tensor=fixed_tensor,
        full_teacher_tensor=full_teacher_tensor,
        matching_lowres_teacher_tensor=None,
    )


def run_ants_syn(
    args: argparse.Namespace,
    output_dir: Path,
    schedule: Schedule,
    fixed_batch: BatchedImages,
    fixed_tensor: torch.Tensor,
    full_teacher_tensor: torch.Tensor,
) -> Any:
    output_path = output_dir / f"ants_affine_syn_{schedule.name}{args.warped_extension}"
    prefix = output_dir / f"ants_affine_syn_{schedule.name}_"
    cmd = ants_registration_command(args, schedule, prefix, output_path)
    row = run_external_candidate(
        method="ants_affine_syn",
        backend="ANTs",
        schedule=schedule.name,
        cmd=cmd,
        output_dir=output_dir,
        output_path=output_path,
        fixed_batch=fixed_batch,
        fixed_tensor=fixed_tensor,
        full_teacher_tensor=full_teacher_tensor,
        matching_lowres_teacher_tensor=None,
    )
    return row, output_path


def ants_registration_command(args: argparse.Namespace, schedule: Schedule, prefix: Path, output_path: Path) -> List[str]:
    return [
        str(Path(args.ants_bin_dir) / "antsRegistration"),
        "--dimensionality",
        "3",
        "--float",
        "1",
        "--output",
        f"[{prefix},{output_path}]",
        "--interpolation",
        "WelchWindowedSinc",
        "--winsorize-image-intensities",
        "[0.05,0.95]",
        "--use-histogram-matching",
        "1",
        "--initial-moving-transform",
        str(args.ants_affine),
        "--transform",
        "SyN[0.25,6,0.1]",
        "--metric",
        f"CC[{args.fixed},{args.moving},1,4]",
        "--convergence",
        f"[{join_x(schedule.iterations)},1e-6,10]",
        "--shrink-factors",
        join_x(schedule.scales),
        "--smoothing-sigmas",
        f"{join_x(schedule.smoothing_sigmas)}vox",
    ]


def run_external_candidate(
    method: str,
    backend: str,
    schedule: str,
    cmd: List[str],
    output_dir: Path,
    output_path: Path,
    fixed_batch: BatchedImages,
    fixed_tensor: torch.Tensor,
    full_teacher_tensor: torch.Tensor,
    matching_lowres_teacher_tensor: Optional[torch.Tensor],
) -> Dict[str, Any]:
    log_path = output_dir / f"{method}_{schedule}.log"
    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    except FileNotFoundError as exc:  # ANTs not installed here: record it, keep the FireANTs rows
        proc = subprocess.CompletedProcess(cmd, returncode=127, stdout=f"missing ANTs binary: {exc}")
    total = time.perf_counter() - start
    log_path.write_text(proc.stdout, encoding="utf-8")
    status = "complete" if proc.returncode == 0 and output_path.exists() else external_status(proc.stdout, proc.returncode)
    row = base_row(method, backend, schedule)
    row.update(
        {
            "status": status,
            "registration_seconds": total,
            "output_write_seconds": "",
            "total_wall_seconds": total,
            "warped_path": str(output_path) if output_path.exists() else "",
            "log_path": str(log_path),
            "command": " ".join(cmd),
        }
    )
    if status == "complete":
        fill_image_metrics(row, output_path, fixed_batch, fixed_tensor, full_teacher_tensor, matching_lowres_teacher_tensor)
    return row


def run_fireants_candidates(
    args: argparse.Namespace,
    output_dir: Path,
    fixed_output_batch: BatchedImages,
    full_teacher_batch: BatchedImages,
    lowres_teachers: Dict[str, Path],
) -> List[Dict[str, Any]]:
    fixed_path = Path(args.fixed)
    moving_path = Path(args.moving)
    device = str(args.device)
    winsor_lower, winsor_upper = parse_winsorize(str(args.winsorize))

    fixed_reg = Image.load_file(str(fixed_path), device=device)
    moving_reg = Image.load_file(str(moving_path), device=device)
    fixed_reg.array, moving_reg.array = preprocess_pair_tensors(
        fixed_reg.array,
        moving_reg.array,
        winsorize_lower=winsor_lower,
        winsorize_upper=winsor_upper,
        histogram_matching=bool(args.histogram_matching),
    )
    fixed_reg_batch = BatchedImages([fixed_reg])
    moving_reg_batch = BatchedImages([moving_reg])
    moving_output_batch = BatchedImages([Image.load_file(str(moving_path), device=device)])
    fixed_tensor = fixed_output_batch().detach().cpu()
    full_teacher_tensor = full_teacher_batch().detach().cpu()
    affine = load_affine_transform_tensor(Path(args.ants_affine), fixed_reg_batch.dims, fixed_reg_batch.device, fixed_reg_batch().dtype)
    affine = affine.repeat(fixed_reg_batch.size(), 1, 1)

    rows = []
    for family in selected_families(args):
        for schedule in selected_schedules(args):
            lowres_tensor = None
            if schedule.name in lowres_teachers:
                lowres_tensor = BatchedImages([Image.load_file(str(lowres_teachers[schedule.name]), device="cpu")])().detach().cpu()
            rows.append(
                run_one_fireants_candidate(
                    args,
                    output_dir,
                    family,
                    schedule,
                    fixed_reg_batch,
                    moving_reg_batch,
                    moving_output_batch,
                    fixed_output_batch,
                    fixed_tensor,
                    full_teacher_tensor,
                    lowres_tensor,
                    affine,
                )
            )
    return rows


def run_one_fireants_candidate(
    args: argparse.Namespace,
    output_dir: Path,
    family: str,
    schedule: Schedule,
    fixed_reg_batch: BatchedImages,
    moving_reg_batch: BatchedImages,
    moving_output_batch: BatchedImages,
    fixed_output_batch: BatchedImages,
    fixed_tensor: torch.Tensor,
    full_teacher_tensor: torch.Tensor,
    lowres_teacher_tensor: Optional[torch.Tensor],
    affine: torch.Tensor,
) -> Dict[str, Any]:
    method = f"fireants_{family}_compositive"
    output_path = output_dir / f"{method}_{schedule.name}{args.warped_extension}"
    row = base_row(method, str(args.device), schedule.name)
    row.update(
        {
            "status": "failed",
            "warped_path": str(output_path),
            "log_path": "",
            "command": "",
        }
    )
    start = time.perf_counter()
    write_seconds = ""
    try:
        registration = build_fireants_registration(args, family, schedule, fixed_reg_batch, moving_reg_batch, affine)
        registration.optimize()
        registration_seconds = time.perf_counter() - start
        with torch.no_grad():
            moved = registration.evaluate(
                fixed_reg_batch,
                moving_output_batch,
                interpolation_device=torch.device("cpu") if str(args.device).startswith("mps") else None,
            )
        write_start = time.perf_counter()
        write_fixed_space_image(moved, fixed_output_batch, output_path)
        write_seconds = time.perf_counter() - write_start
        total_seconds = time.perf_counter() - start
        row.update(
            {
                "status": "complete",
                "registration_seconds": registration_seconds,
                "output_write_seconds": write_seconds,
                "total_wall_seconds": total_seconds,
            }
        )
        fill_tensor_metrics(row, moved.detach().cpu(), output_path, fixed_output_batch, fixed_tensor, full_teacher_tensor, lowres_teacher_tensor)
        try:
            row["diagnostics_json"] = json.dumps(fireants_diagnostics(args, registration, family, fixed_reg_batch, moving_output_batch))
        except RuntimeError as exc:
            row["diagnostic_error"] = str(exc)
    except RuntimeError as exc:
        row.update({"status": fireants_status(str(exc)), "error": str(exc), "total_wall_seconds": time.perf_counter() - start})
    except Exception as exc:  # keep campaign rows complete even when one candidate fails
        row.update({"status": "failed", "error": str(exc), "total_wall_seconds": time.perf_counter() - start})
    return row


def build_fireants_registration(
    args: argparse.Namespace,
    family: str,
    schedule: Schedule,
    fixed_reg_batch: BatchedImages,
    moving_reg_batch: BatchedImages,
    affine: torch.Tensor,
) -> Any:
    common = {
        "scales": [float(value) for value in schedule.scales],
        "iterations": fireants_iterations_for_schedule(args, schedule),
        "fixed_images": fixed_reg_batch,
        "moving_images": moving_reg_batch,
        "loss_type": "cc",
        "cc_kernel_size": int(args.fireants_cc_kernel_size),
        "loss_params": {"smooth_nr": float(args.fireants_cc_smooth_nr)},
        "deformation_type": "compositive",
        "optimizer": str(args.fireants_optimizer),
        "optimizer_lr": float(args.fireants_lr),
        "smooth_warp_sigma": float(args.fireants_smooth_warp_sigma),
        "smooth_grad_sigma": float(args.fireants_smooth_grad_sigma),
        "init_affine": affine.detach(),
        "smoothing_sigmas": [float(value) for value in schedule.smoothing_sigmas],
        "per_axis_shrink": bool(args.fireants_per_axis_shrink),
        "progress_bar": bool(args.progress_bar),
    }
    if family == "syn":
        common["optimizer_params"] = {
            "compose_n": int(args.fireants_compose_n),
            "scaledown": bool(args.fireants_scaledown),
            "step_normalization": str(args.fireants_step_normalization),
        }
        common["record_diagnostics"] = True
        return SyNRegistration(**common)
    if family == "greedy":
        common["optimizer_params"] = {
            "compose_n": int(args.fireants_compose_n),
            "scaledown": bool(args.fireants_scaledown),
            "step_normalization": str(args.fireants_step_normalization),
        }
        common["record_diagnostics"] = True
        return GreedyRegistration(**common)
    raise ValueError(f"Unknown FireANTs family: {family}")


def fireants_diagnostics(args: argparse.Namespace, registration: Any, family: str, fixed_batch: BatchedImages, moving_batch: BatchedImages) -> Dict[str, Any]:
    if family == "syn":
        if str(args.fireants_diagnostics_level) == "updates":
            return {
                "forward_warp": warp_stats(registration.fwd_warp.get_warp().detach().cpu()),
                "reverse_warp": warp_stats(registration.rev_warp.get_warp().detach().cpu()),
                "updates": summarize_syn_update_diagnostics(getattr(registration, "update_diagnostics", [])),
            }
        return summarize_syn_diagnostics(registration, fixed_batch, moving_batch, interpolation_device=None, scale_final_losses={})
    return {
        "warp": warp_stats(registration.warp.get_warp().detach().cpu()),
        "updates": summarize_greedy_update_diagnostics(getattr(registration, "update_diagnostics", [])),
    }


def summarize_greedy_update_diagnostics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {"count": 0, "by_scale": {}}
    by_scale: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        by_scale.setdefault(str(record["scale"]), []).append(record)

    summaries = {}
    for scale, scale_records in by_scale.items():
        summaries[scale] = {
            "count": len(scale_records),
            "first_loss": float(scale_records[0]["loss"]),
            "last_loss": float(scale_records[-1]["loss"]),
            "max_grad_l2": max(float(record["grad_l2"]) for record in scale_records),
            "max_grad_max_abs": max(float(record["grad_max_abs"]) for record in scale_records),
            "max_update_l2": max(float(record["update_l2"]) for record in scale_records),
            "max_update_max_abs": max(float(record["update_max_abs"]) for record in scale_records),
            "last_warp_l2": float(scale_records[-1]["warp_l2_after"]),
            "last_warp_max_abs": float(scale_records[-1]["warp_max_abs_after"]),
        }
    return {"count": len(records), "by_scale": summaries}


def fill_image_metrics(
    row: Dict[str, Any],
    output_path: Path,
    fixed_batch: BatchedImages,
    fixed_tensor: torch.Tensor,
    full_teacher_tensor: torch.Tensor,
    matching_lowres_teacher_tensor: Optional[torch.Tensor],
) -> None:
    moved = BatchedImages([Image.load_file(str(output_path), device="cpu")])().detach().cpu()
    fill_tensor_metrics(row, moved, output_path, fixed_batch, fixed_tensor, full_teacher_tensor, matching_lowres_teacher_tensor)


def fill_tensor_metrics(
    row: Dict[str, Any],
    moved: torch.Tensor,
    output_path: Path,
    fixed_batch: BatchedImages,
    fixed_tensor: torch.Tensor,
    full_teacher_tensor: torch.Tensor,
    matching_lowres_teacher_tensor: Optional[torch.Tensor],
) -> None:
    row["finite"] = bool(torch.isfinite(moved).all().item())
    row["non_constant"] = not tensor_is_constant(moved)
    row["geometry_matches_fixed"] = image_geometry_matches(output_path, fixed_batch)
    add_prefixed_metrics(row, "fixed", pair_metrics(fixed_tensor, moved))
    add_prefixed_metrics(row, "full_ants_teacher", pair_metrics(full_teacher_tensor, moved))
    if matching_lowres_teacher_tensor is not None:
        add_prefixed_metrics(row, "matching_lowres_ants_syn_teacher", pair_metrics(matching_lowres_teacher_tensor, moved))


def base_row(method: str, backend: str, schedule: str) -> Dict[str, Any]:
    return {
        "method": method,
        "device_backend": backend,
        "threads": torch.get_num_threads(),
        "schedule": schedule,
        "status": "",
        "registration_seconds": "",
        "output_write_seconds": "",
        "total_wall_seconds": "",
        "finite": "",
        "non_constant": "",
        "geometry_matches_fixed": "",
        "mse_vs_fixed": "",
        "mae_vs_fixed": "",
        "ncc_vs_fixed": "",
        "mse_vs_full_ants_teacher": "",
        "mae_vs_full_ants_teacher": "",
        "ncc_vs_full_ants_teacher": "",
        "mse_vs_matching_lowres_ants_syn_teacher": "",
        "mae_vs_matching_lowres_ants_syn_teacher": "",
        "ncc_vs_matching_lowres_ants_syn_teacher": "",
        "warped_path": "",
        "log_path": "",
        "command": "",
        "diagnostics_json": "",
        "diagnostic_error": "",
        "error": "",
    }


def add_prefixed_metrics(row: Dict[str, Any], label: str, metrics: Dict[str, float]) -> None:
    row[f"mse_vs_{label}"] = metrics["mse"]
    row[f"mae_vs_{label}"] = metrics["mae"]
    row[f"ncc_vs_{label}"] = metrics["ncc"]


def external_status(output: str, returncode: int) -> str:
    lowered = output.lower()
    if returncode == 0:
        return "no-op"
    if "memory" in lowered or "bad allocation" in lowered:
        return "OOM"
    if "nan" in lowered or "diverg" in lowered:
        return "diverged"
    return "failed"


def fireants_status(message: str) -> str:
    lowered = message.lower()
    if "memory" in lowered or "out of memory" in lowered or "mps backend out of memory" in lowered:
        return "OOM"
    if "non-finite" in lowered or "nan" in lowered or "inf" in lowered:
        return "diverged"
    return "failed"


def write_summary(output_dir: Path, details: Dict[str, Any]) -> None:
    (output_dir / "summary.json").write_text(json.dumps(details, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rows = details["rows"]
    if not rows:
        return
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(base_row("", "", "").keys()))
        writer.writeheader()
        writer.writerows(rows)


def stringify_args(args: argparse.Namespace) -> Dict[str, Any]:
    result = {}
    for key, value in sorted(vars(args).items()):
        if isinstance(value, Path):
            result[key] = str(value)
        else:
            result[key] = value
    return result


def schedule_to_dict(schedule: Schedule) -> Dict[str, Any]:
    return {"name": schedule.name, "scales": schedule.scales, "iterations": schedule.iterations, "smoothing_sigmas": schedule.smoothing_sigmas}


def join_x(values: Iterable[Any]) -> str:
    return "x".join(str(value) for value in values)


if __name__ == "__main__":
    raise SystemExit(main())
