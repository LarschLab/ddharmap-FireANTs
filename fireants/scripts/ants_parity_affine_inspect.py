"""Inspect FireANTs and ANTs affine transforms on the L395 teacher case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import SimpleITK as sitk
import torch

from fireants.scripts.ants_parity_calibration import (
    DEFAULT_FIXED,
    DEFAULT_MOVING,
    DEFAULT_TEACHER,
    DEFAULT_TEACHER_AFFINE,
    pair_metrics,
)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    summary = inspect_affines(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "affine_inspection.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply affine transforms both directions and score against fixed/teacher.")
    parser.add_argument("--fixed", type=Path, default=DEFAULT_FIXED)
    parser.add_argument("--moving", type=Path, default=DEFAULT_MOVING)
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--teacher-affine", type=Path, default=DEFAULT_TEACHER_AFFINE)
    parser.add_argument("--fireants-affine", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def inspect_affines(args: argparse.Namespace) -> Dict[str, Any]:
    fixed = sitk.ReadImage(str(args.fixed), sitk.sitkFloat32)
    moving = sitk.ReadImage(str(args.moving), sitk.sitkFloat32)
    teacher = sitk.ReadImage(str(args.teacher), sitk.sitkFloat32)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transforms = [("teacher_affine", Path(args.teacher_affine))]
    if args.fireants_affine is not None:
        transforms.append(("fireants_affine", Path(args.fireants_affine)))

    cases = []
    for label, path in transforms:
        transform = sitk.ReadTransform(str(path))
        cases.append(evaluate_transform_case(label, path, transform, fixed, moving, teacher, output_dir))
        try:
            inverse = transform.GetInverse()
        except RuntimeError as exc:
            cases.append(
                {
                    "case": f"{label}_inverse",
                    "transform_path": str(path),
                    "status": "inverse_unavailable",
                    "error": str(exc),
                }
            )
        else:
            cases.append(evaluate_transform_case(f"{label}_inverse", path, inverse, fixed, moving, teacher, output_dir))

    return {
        "fixed": str(args.fixed),
        "moving": str(args.moving),
        "teacher": str(args.teacher),
        "cases": cases,
    }


def evaluate_transform_case(
    label: str,
    path: Path,
    transform: sitk.Transform,
    fixed: sitk.Image,
    moving: sitk.Image,
    teacher: sitk.Image,
    output_dir: Path,
) -> Dict[str, Any]:
    moved = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    moved_path = output_dir / f"{label}_moving_warped.tif"
    sitk.WriteImage(moved, str(moved_path))
    moved_tensor = image_to_tensor(moved)
    return {
        "case": label,
        "status": "complete",
        "transform_path": str(path),
        "warped_path": str(moved_path),
        "transform": transform_summary(transform),
        "metrics_vs_fixed": pair_metrics(image_to_tensor(fixed), moved_tensor),
        "metrics_vs_teacher": pair_metrics(image_to_tensor(teacher), moved_tensor),
        "geometry_matches_fixed": geometry_matches(moved, fixed),
    }


def image_to_tensor(image: sitk.Image) -> torch.Tensor:
    array = sitk.GetArrayFromImage(image)
    return torch.as_tensor(array, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


def transform_summary(transform: sitk.Transform) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "name": transform.GetName(),
        "dimension": transform.GetDimension(),
        "parameters": list(transform.GetParameters()),
        "fixed_parameters": list(transform.GetFixedParameters()),
    }
    if hasattr(transform, "GetMatrix"):
        summary["matrix"] = list(transform.GetMatrix())
    if hasattr(transform, "GetTranslation"):
        summary["translation"] = list(transform.GetTranslation())
    if hasattr(transform, "GetCenter"):
        summary["center"] = list(transform.GetCenter())
    return summary


def geometry_matches(left: sitk.Image, right: sitk.Image, atol: float = 1e-6) -> bool:
    return (
        tuple(left.GetSize()) == tuple(right.GetSize())
        and values_close(left.GetSpacing(), right.GetSpacing(), atol)
        and values_close(left.GetOrigin(), right.GetOrigin(), atol)
        and values_close(left.GetDirection(), right.GetDirection(), atol)
    )


def values_close(left: Any, right: Any, atol: float) -> bool:
    return all(abs(float(a) - float(b)) <= atol for a, b in zip(left, right))


if __name__ == "__main__":
    raise SystemExit(main())
