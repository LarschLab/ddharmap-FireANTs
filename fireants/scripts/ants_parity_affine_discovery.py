"""Cached-rigid L395 Affine discovery harness.

This script ranks short Affine update-convention candidates from the accepted
FireANTs rigid cache. It intentionally does not run SyN.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from fireants.io.image import BatchedImages, Image
from fireants.io.preprocessing import preprocess_pair_tensors
from fireants.registration.affine import AffineRegistration
from fireants.scripts import ants_parity_calibration as calibration


BASELINE_ROOT = Path("/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_stage_gated_l395_20260603_104153")
ACCEPTED_RIGID_CACHE = BASELINE_ROOT / "rigid_cache" / "rigid_lr005"
ANTS_AFFINE_FROM_FIREANTS_RIGID = (
    BASELINE_ROOT / "ants_affine_from_fireants_rigid" / "ants_affine_from_fireants_rigid_0GenericAffine.mat"
)
DEFAULT_OUTPUT_ROOT = Path("/Volumes/dataDrive/dataProcessing/FireANTs/testReg")


@dataclass(frozen=True)
class Candidate:
    name: str
    optimizer: str
    lr: float
    around_center: bool
    sampling_strategy: str
    sampling_fraction: float
    public_step_max_frobenius: Optional[float] = None
    linear_lr_scale: float = 1.0
    translation_lr_scale: float = 1.0


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    run_discovery(args)
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank cached-rigid L395 Affine update conventions without SyN.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--rigid-cache-dir", type=Path, default=ACCEPTED_RIGID_CACHE)
    parser.add_argument("--ants-affine-from-rigid", type=Path, default=ANTS_AFFINE_FROM_FIREANTS_RIGID)
    parser.add_argument("--fixed", type=Path, default=calibration.DEFAULT_FIXED)
    parser.add_argument("--moving", type=Path, default=calibration.DEFAULT_MOVING)
    parser.add_argument("--teacher", type=Path, default=calibration.DEFAULT_TEACHER)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=0)
    parser.add_argument("--promote-limit", type=int, default=3)
    parser.add_argument("--warped-extension", default=".nii.gz")
    return parser.parse_args(argv)


def run_discovery(args: argparse.Namespace) -> Dict[str, Any]:
    if args.torch_threads is not None:
        torch.set_num_threads(max(1, int(args.torch_threads)))
    output_dir = Path(args.output_dir) if args.output_dir is not None else timestamped_output_dir(Path(args.output_root))
    output_dir.mkdir(parents=True, exist_ok=True)

    fixed_batch, moving_batch, teacher_batch, fixed_reg_batch, moving_reg_batch = load_batches(args)
    rigid_matrix, rigid_stage = load_accepted_rigid(args, fixed_batch, output_dir)
    ants_affine = calibration.load_affine_transform_tensor(
        Path(args.ants_affine_from_rigid),
        fixed_reg_batch.dims,
        fixed_reg_batch.device,
        rigid_matrix.dtype,
    ).repeat(fixed_reg_batch.size(), 1, 1)

    candidates = build_candidates()
    if int(args.max_candidates) > 0:
        candidates = candidates[: int(args.max_candidates)]

    rows: List[Dict[str, Any]] = []
    for candidate in candidates:
        for steps in (1, 5, 25):
            rows.append(
                run_candidate(
                    candidate,
                    steps,
                    fixed_batch,
                    moving_batch,
                    teacher_batch,
                    fixed_reg_batch,
                    moving_reg_batch,
                    rigid_matrix,
                    ants_affine,
                    write_outputs=False,
                    output_dir=output_dir,
                    warped_extension=str(args.warped_extension),
                )
            )
        write_rows(output_dir, rows)

    promoted = select_promotions(rows, int(args.promote_limit))
    full_rows = []
    for candidate_name in promoted:
        candidate = next(candidate for candidate in candidates if candidate.name == candidate_name)
        full_rows.append(
            run_candidate(
                candidate,
                None,
                fixed_batch,
                moving_batch,
                teacher_batch,
                fixed_reg_batch,
                moving_reg_batch,
                rigid_matrix,
                ants_affine,
                write_outputs=True,
                output_dir=output_dir,
                warped_extension=str(args.warped_extension),
            )
        )
        rows.append(full_rows[-1])
        write_rows(output_dir, rows)

    summary = {
        "output_dir": str(output_dir),
        "rigid_cache_dir": str(args.rigid_cache_dir),
        "ants_affine_from_rigid": str(args.ants_affine_from_rigid),
        "rigid_stage": calibration.stage_to_dict(rigid_stage),
        "selection": {
            "promoted": promoted,
            "promotion_rule": "25-step strict-trend candidates ranked by teacher MSE, then delta to ANTs affine.",
            "anisotropic_shrink_note": (
                "This pass keeps scalar FireANTs scales [12,8,4,2] because the owner registration API "
                "accepts scalar downsample factors; ANTs-like anisotropic shrink remains documented for a later owner change."
            ),
        },
        "rows": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def timestamped_output_dir(output_root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_root / f"ants_parity_l395_affine_discovery_{stamp}"


def load_batches(args: argparse.Namespace) -> Any:
    fixed_image = Image.load_file(str(args.fixed), device=str(args.device))
    moving_image = Image.load_file(str(args.moving), device=str(args.device))
    teacher_image = Image.load_file(str(args.teacher), device="cpu")
    fixed_batch = BatchedImages([fixed_image])
    moving_batch = BatchedImages([moving_image])
    teacher_batch = BatchedImages([teacher_image])

    fixed_reg = Image.load_file(str(args.fixed), device=str(args.device))
    moving_reg = Image.load_file(str(args.moving), device=str(args.device))
    fixed_reg.array, moving_reg.array = preprocess_pair_tensors(
        fixed_reg.array,
        moving_reg.array,
        winsorize_lower=0.05,
        winsorize_upper=0.95,
        histogram_matching=True,
    )
    return fixed_batch, moving_batch, teacher_batch, BatchedImages([fixed_reg]), BatchedImages([moving_reg])


def load_accepted_rigid(args: argparse.Namespace, fixed_batch: BatchedImages, output_dir: Path) -> Any:
    cache_args = argparse.Namespace(
        fixed=args.fixed,
        moving=args.moving,
        teacher=args.teacher,
        mi_bins=32,
        mi_sampling_fraction=1.0,
        mi_sampling_strategy="none",
        rigid_lr=0.005,
        rigid_optimizer="Adam",
        rigid_around_center=True,
        winsorize="0.05,0.95",
        histogram_matching=True,
    )
    config = calibration.rigid_cache_config(
        cache_args,
        Path(args.fixed),
        Path(args.moving),
        Path(args.teacher),
        [12.0, 8.0, 4.0, 2.0],
        [200, 200, 200, 0],
        [4.0, 3.0, 2.0, 1.0],
        str(args.warped_extension),
    )
    loaded = calibration.load_rigid_cache(
        Path(args.rigid_cache_dir),
        config,
        str(args.device),
        fixed_batch,
        output_dir / f"rigid_moving_warped{args.warped_extension}",
    )
    if loaded is None:
        raise FileNotFoundError(f"Accepted rigid cache not found under {args.rigid_cache_dir}")
    return loaded


def build_candidates() -> List[Candidate]:
    candidates: List[Candidate] = []
    for sampling_name, sampling_fraction in (("none", 1.0), ("regular", 0.25)):
        for around_center in (True, False):
            for optimizer, lrs in (("SGD", (0.001, 0.0015, 0.002, 0.005, 0.01, 0.1)), ("Adam", (0.00005, 0.0001, 0.0002, 0.0005, 0.001))):
                for lr in lrs:
                    candidates.append(
                        Candidate(
                            name=(
                                f"{optimizer.lower()}_lr{lr:g}_"
                                f"{'center_on' if around_center else 'center_off'}_mi_{sampling_name}{sampling_fraction:g}"
                            ),
                            optimizer=optimizer,
                            lr=lr,
                            around_center=around_center,
                            sampling_strategy=sampling_name,
                            sampling_fraction=sampling_fraction,
                        )
                    )
            if around_center:
                for cap in (2.0, 5.0, 10.0):
                    candidates.append(
                        Candidate(
                            name=f"adam_lr0.001_center_on_mi_{sampling_name}{sampling_fraction:g}_publiccap{cap:g}",
                            optimizer="Adam",
                            lr=0.001,
                            around_center=True,
                            sampling_strategy=sampling_name,
                            sampling_fraction=sampling_fraction,
                            public_step_max_frobenius=cap,
                        )
                    )
                for linear_scale, translation_scale in ((0.25, 1.0), (1.0, 0.25), (0.25, 0.25)):
                    candidates.append(
                        Candidate(
                            name=(
                                f"sgd_lr0.01_center_on_mi_{sampling_name}{sampling_fraction:g}_"
                                f"linscale{linear_scale:g}_transscale{translation_scale:g}"
                            ),
                            optimizer="SGD",
                            lr=0.01,
                            around_center=True,
                            sampling_strategy=sampling_name,
                            sampling_fraction=sampling_fraction,
                            linear_lr_scale=linear_scale,
                            translation_lr_scale=translation_scale,
                        )
                    )
    return candidates


def run_candidate(
    candidate: Candidate,
    steps: Optional[int],
    fixed_batch: BatchedImages,
    moving_batch: BatchedImages,
    teacher_batch: BatchedImages,
    fixed_reg_batch: BatchedImages,
    moving_reg_batch: BatchedImages,
    rigid_matrix: torch.Tensor,
    ants_affine: torch.Tensor,
    write_outputs: bool,
    output_dir: Path,
    warped_extension: str,
) -> Dict[str, Any]:
    iterations = [200, 200, 200, 0] if steps is None else [int(steps), 0, 0, 0]
    start = time.perf_counter()
    affine = AffineRegistration(
        scales=[12.0, 8.0, 4.0, 2.0],
        iterations=iterations,
        fixed_images=fixed_reg_batch,
        moving_images=moving_reg_batch,
        loss_type="mi",
        loss_params={
            "num_bins": 32,
            "sampling_fraction": candidate.sampling_fraction,
            "sampling_strategy": candidate.sampling_strategy,
        },
        optimizer=candidate.optimizer,
        optimizer_lr=candidate.lr,
        init_rigid=rigid_matrix.detach().to(device=fixed_reg_batch.device),
        around_center=candidate.around_center,
        smoothing_sigmas=[4.0, 3.0, 2.0, 1.0],
        record_diagnostics=True,
        public_step_max_frobenius=candidate.public_step_max_frobenius,
        linear_lr_scale=candidate.linear_lr_scale,
        translation_lr_scale=candidate.translation_lr_scale,
        progress_bar=False,
    )
    initial_public = affine.get_affine_matrix(homogenous=False).detach()
    initial_internal = affine.affine.detach().clone()
    affine.optimize()
    seconds = time.perf_counter() - start
    final_public = affine.get_affine_matrix(homogenous=False).detach()
    final_internal = affine.affine.detach().clone()
    with torch.no_grad():
        moved = affine.evaluate(fixed_reg_batch, moving_batch)

    checkpoint = "full" if steps is None else f"{steps}_step"
    warped_path = None
    transform_path = None
    if write_outputs:
        candidate_dir = output_dir / "promoted" / candidate.name
        warped_path = candidate_dir / f"rigid_affine_moving_warped{warped_extension}"
        transform_path = candidate_dir / "rigid_affine_0GenericAffine.mat"
        calibration.write_fixed_space_image(moved, fixed_batch, warped_path)
        affine.save_as_ants_transforms(str(transform_path))

    stage = calibration.summarize_stage(
        f"affine_{checkpoint}",
        seconds,
        moved,
        fixed_batch,
        teacher_batch,
        warped_path,
        transform_path,
    )
    diagnostics = summarize_updates(getattr(affine, "update_diagnostics", []))
    return {
        "candidate": candidate.name,
        "checkpoint": checkpoint,
        "optimizer": candidate.optimizer,
        "lr": candidate.lr,
        "around_center": candidate.around_center,
        "mi_sampling_strategy": candidate.sampling_strategy,
        "mi_sampling_fraction": candidate.sampling_fraction,
        "public_step_max_frobenius": candidate.public_step_max_frobenius,
        "linear_lr_scale": candidate.linear_lr_scale,
        "translation_lr_scale": candidate.translation_lr_scale,
        "seconds": seconds,
        "fixed_mse": stage.metrics_vs_fixed["mse"],
        "fixed_mae": stage.metrics_vs_fixed["mae"],
        "fixed_ncc": stage.metrics_vs_fixed["ncc"],
        "teacher_mse": stage.metrics_vs_teacher["mse"],
        "teacher_mae": stage.metrics_vs_teacher["mae"],
        "teacher_ncc": stage.metrics_vs_teacher["ncc"],
        "internal_delta_frobenius": calibration.matrix_delta(final_internal, initial_internal)["frobenius"],
        "internal_delta_max_abs": calibration.matrix_delta(final_internal, initial_internal)["max_abs"],
        "public_delta_frobenius": calibration.matrix_delta(final_public, initial_public)["frobenius"],
        "public_delta_max_abs": calibration.matrix_delta(final_public, initial_public)["max_abs"],
        "delta_to_ants_affine_frobenius": calibration.matrix_delta(final_public, ants_affine)["frobenius"],
        "delta_to_ants_affine_max_abs": calibration.matrix_delta(final_public, ants_affine)["max_abs"],
        "determinant": calibration.affine_matrix_stats(final_public)["determinant"][0],
        "singular_values": calibration.affine_matrix_stats(final_public)["singular_values"][0],
        "first_loss": diagnostics["first_loss"],
        "last_loss": diagnostics["last_loss"],
        "loss_delta": diagnostics["loss_delta"],
        "first_public_step_frobenius": diagnostics["first_public_step_frobenius"],
        "max_public_step_frobenius": diagnostics["max_public_step_frobenius"],
        "update_count": diagnostics["count"],
        "warped_path": str(warped_path) if warped_path is not None else "",
        "transform_path": str(transform_path) if transform_path is not None else "",
    }


def summarize_updates(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {
            "count": 0,
            "first_loss": "",
            "last_loss": "",
            "loss_delta": "",
            "first_public_step_frobenius": "",
            "max_public_step_frobenius": "",
        }
    first_loss = float(records[0]["loss"])
    last_loss = float(records[-1]["loss"])
    return {
        "count": len(records),
        "first_loss": first_loss,
        "last_loss": last_loss,
        "loss_delta": last_loss - first_loss,
        "first_public_step_frobenius": float(records[0]["public_delta_frobenius"]),
        "max_public_step_frobenius": max(float(record["public_delta_frobenius"]) for record in records),
    }


def select_promotions(rows: List[Dict[str, Any]], limit: int) -> List[str]:
    step25 = [row for row in rows if row["checkpoint"] == "25_step"]
    stable = [
        row
        for row in step25
        if row["max_public_step_frobenius"] != ""
        and float(row["max_public_step_frobenius"]) <= 10.9
        and float(row["fixed_mse"]) <= 0.068269 + 0.002
        and float(row["teacher_mse"]) <= 0.016161 + 0.002
    ]
    ranked = sorted(
        stable or step25,
        key=lambda row: (
            float(row["teacher_mse"]),
            float(row["delta_to_ants_affine_frobenius"]),
            float(row["fixed_mse"]),
        ),
    )
    return [str(row["candidate"]) for row in ranked[: max(0, limit)]]


def write_rows(output_dir: Path, rows: List[Dict[str, Any]]) -> None:
    ranked = sorted(
        rows,
        key=lambda row: (
            row["checkpoint"] != "full",
            float(row["teacher_mse"]),
            float(row["delta_to_ants_affine_frobenius"]),
        ),
    )
    (output_dir / "candidate_diagnostics.json").write_text(json.dumps(ranked, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not ranked:
        return
    with (output_dir / "candidate_diagnostics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ranked[0].keys()))
        writer.writeheader()
        writer.writerows(ranked)


if __name__ == "__main__":
    raise SystemExit(main())
