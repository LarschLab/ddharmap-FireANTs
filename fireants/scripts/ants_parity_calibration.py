"""ANTs-teacher calibration harness for FireANTs registration tuning."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import SimpleITK as sitk
import torch

from fireants.io.image import BatchedImages, FakeBatchedImages, Image
from fireants.io.preprocessing import preprocess_pair_tensors, winsorize_tensor
from fireants.interpolator.grid_sample import device_aware_interpolate
from fireants.registration.affine import AffineRegistration
from fireants.registration.rigid import RigidRegistration
from fireants.registration.syn import SyNRegistration


DEFAULT_FIXED = Path(
    "/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/2p_anatomy/"
    "L395_f11_anatomy_2P_GCaMP.nrrd"
)
DEFAULT_MOVING = Path(
    "/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/rbest/"
    "L395_f11_round2_channel1_GCaMP.nrrd"
)
DEFAULT_TEACHER = Path(
    "/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/aligned/"
    "L395_f11_round2_GCaMP_in_2p.nrrd"
)
DEFAULT_TEACHER_AFFINE = Path(
    "/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/transMatrices/"
    "L395_f11_round2_GCaMP_to_2p_0GenericAffine.mat"
)
DEFAULT_TEACHER_WARP = Path(
    "/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/transMatrices/"
    "L395_f11_round2_GCaMP_to_2p_1Warp.nii.gz"
)
DEFAULT_PAYLOADS = [
    Path(
        "/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/rbest/"
        "L395_f11_round2_channel2_sst1_2.nrrd"
    ),
    Path(
        "/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/rbest/"
        "L395_f11_round2_channel3_tac3b.nrrd"
    ),
]
DEFAULT_PAYLOAD_TEACHERS = {
    "L395_f11_round2_channel2_sst1_2.nrrd": Path(
        "/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/aligned/"
        "L395_f11_round2_channel2_sst1_2_in_2p.nrrd"
    ),
    "L395_f11_round2_channel3_tac3b.nrrd": Path(
        "/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/aligned/"
        "L395_f11_round2_channel3_tac3b_in_2p.nrrd"
    ),
}
DEFAULT_OUTPUT_DIR = Path(
    "/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_calibration_l395_rigid_affine"
)
DEFAULT_WARPED_IMAGE_EXTENSION = ".tif"


@dataclass
class StageResult:
    stage: str
    seconds: float
    warped_path: Optional[Path]
    transform_path: Optional[Path]
    finite: bool
    non_constant: bool
    geometry_matches_fixed: bool
    metrics_vs_fixed: Dict[str, float]
    metrics_vs_teacher: Dict[str, float]


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    run_calibration(args)
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare FireANTs Rigid+Affine output against an ANTs teacher.")
    parser.add_argument("--fixed", type=Path, default=DEFAULT_FIXED)
    parser.add_argument("--moving", type=Path, default=DEFAULT_MOVING)
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--teacher-affine", type=Path, default=DEFAULT_TEACHER_AFFINE)
    parser.add_argument("--teacher-warp", type=Path, default=DEFAULT_TEACHER_WARP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--warped-extension", default=DEFAULT_WARPED_IMAGE_EXTENSION)
    parser.add_argument("--rigid-cache-dir", type=Path, default=None)
    parser.add_argument("--stop-after-rigid", action="store_true")
    parser.add_argument("--rigid-scales", default="12,8,4,2")
    parser.add_argument("--rigid-iterations", default="200,200,200,0")
    parser.add_argument("--rigid-smoothing-sigmas", default="4,3,2,1")
    parser.add_argument("--affine-scales", default="12,8,4,2")
    parser.add_argument("--affine-iterations", default="200,200,200,0")
    parser.add_argument("--affine-smoothing-sigmas", default="4,3,2,1")
    parser.add_argument("--syn-scales", default="12,8,4,2,1")
    parser.add_argument("--syn-iterations", default="200,200,200,200,10")
    parser.add_argument("--syn-smoothing-sigmas", default="4,3,2,1,0")
    parser.add_argument("--rigid-lr", type=float, default=0.1)
    parser.add_argument("--affine-lr", type=float, default=0.1)
    parser.add_argument("--syn-lr", type=float, default=0.25)
    parser.add_argument("--rigid-optimizer", default="Adam", choices=["Adam", "SGD"])
    parser.add_argument("--affine-optimizer", default="Adam", choices=["Adam", "SGD"])
    parser.add_argument("--rigid-around-center", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--affine-around-center", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--affine-init", default="rigid", choices=["rigid", "identity", "cof", "teacher"])
    parser.add_argument("--syn-cc-kernel-size", type=int, default=9)
    # ANTs SyN[0.25,6,0.1]: update variance 6 -> gradient sigma sqrt(6); total variance 0.1 -> warp sigma sqrt(0.1).
    parser.add_argument("--syn-smooth-warp-sigma", type=float, default=0.1 ** 0.5)
    parser.add_argument("--syn-smooth-grad-sigma", type=float, default=6.0 ** 0.5)
    parser.add_argument("--syn-optimizer", default="SGD", choices=["SGD", "Adam"])
    parser.add_argument("--syn-compose-n", type=int, default=1)
    parser.add_argument("--syn-scaledown", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--mi-bins", type=int, default=32)
    parser.add_argument("--mi-sampling-fraction", type=float, default=1.0)
    parser.add_argument("--mi-sampling-strategy", default="none", choices=["none", "regular"])
    parser.add_argument("--winsorize", default="0.05,0.95")
    parser.add_argument("--histogram-matching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-syn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--payload", type=Path, action="append", default=None)
    parser.add_argument("--skip-default-payloads", action="store_true")
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--progress-bar", action="store_true")
    return parser.parse_args(argv)


def run_calibration(args: argparse.Namespace) -> Dict[str, Any]:
    if getattr(args, "torch_threads", None) is not None:
        torch.set_num_threads(max(1, int(args.torch_threads)))
    fixed_path = Path(args.fixed)
    moving_path = Path(args.moving)
    teacher_path = Path(args.teacher)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in (fixed_path, moving_path, teacher_path):
        if not path.exists():
            raise FileNotFoundError(path)

    device = str(args.device)
    rigid_scales = parse_number_list(args.rigid_scales, float, "rigid scales")
    rigid_iterations = parse_number_list(args.rigid_iterations, int, "rigid iterations")
    rigid_smoothing_sigmas = parse_number_list(args.rigid_smoothing_sigmas, float, "rigid smoothing sigmas")
    affine_scales = parse_number_list(args.affine_scales, float, "affine scales")
    affine_iterations = parse_number_list(args.affine_iterations, int, "affine iterations")
    affine_smoothing_sigmas = parse_number_list(args.affine_smoothing_sigmas, float, "affine smoothing sigmas")
    syn_scales = parse_number_list(args.syn_scales, float, "SyN scales")
    syn_iterations = parse_number_list(args.syn_iterations, int, "SyN iterations")
    syn_smoothing_sigmas = parse_number_list(args.syn_smoothing_sigmas, float, "SyN smoothing sigmas")
    winsor_lower, winsor_upper = parse_winsorize(args.winsorize)
    warped_extension = parse_warped_extension(args.warped_extension)

    fixed_image = Image.load_file(str(fixed_path), device=device)
    moving_image = Image.load_file(str(moving_path), device=device)
    teacher_image = Image.load_file(str(teacher_path), device="cpu")
    fixed_batch = BatchedImages([fixed_image])
    moving_batch = BatchedImages([moving_image])
    teacher_batch = BatchedImages([teacher_image])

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

    stages: List[StageResult] = []
    with torch.no_grad():
        initial = resample_to_fixed(fixed_batch, moving_batch)
    initial_path = output_dir / f"initial_resampled_moving{warped_extension}"
    write_fixed_space_image(initial, fixed_batch, initial_path)
    stages.append(
        summarize_stage("initial", 0.0, initial, fixed_batch, teacher_batch, initial_path, None)
    )

    rigid_path = output_dir / f"rigid_moving_warped{warped_extension}"
    rigid_transform_path = output_dir / "rigid_0GenericAffine.mat"
    rigid_config = rigid_cache_config(
        args,
        fixed_path,
        moving_path,
        teacher_path,
        rigid_scales,
        rigid_iterations,
        rigid_smoothing_sigmas,
        warped_extension,
    )
    rigid_cache_dir = Path(args.rigid_cache_dir) if getattr(args, "rigid_cache_dir", None) is not None else None
    cached_rigid = load_rigid_cache(rigid_cache_dir, rigid_config, device, fixed_batch, rigid_path) if rigid_cache_dir is not None else None
    if cached_rigid is None:
        start = time.perf_counter()
        rigid = RigidRegistration(
            scales=rigid_scales,
            iterations=rigid_iterations,
            fixed_images=fixed_reg_batch,
            moving_images=moving_reg_batch,
            loss_type="mi",
            loss_params=mi_loss_params(args),
            optimizer=str(args.rigid_optimizer),
            optimizer_lr=float(args.rigid_lr),
            init_translation="cof",
            around_center=bool(args.rigid_around_center),
            smoothing_sigmas=rigid_smoothing_sigmas,
            progress_bar=bool(args.progress_bar),
        )
        rigid.optimize()
        rigid_seconds = time.perf_counter() - start
        rigid_matrix = rigid.get_rigid_matrix(homogenous=False).detach()
        with torch.no_grad():
            rigid_moved = rigid.evaluate(fixed_reg_batch, moving_batch)
        write_fixed_space_image(rigid_moved, fixed_batch, rigid_path)
        rigid.save_as_ants_transforms(str(rigid_transform_path))
        rigid_stage = summarize_stage(
            "rigid",
            rigid_seconds,
            rigid_moved,
            fixed_batch,
            teacher_batch,
            rigid_path,
            rigid_transform_path,
        )
        if rigid_cache_dir is not None:
            write_rigid_cache(rigid_cache_dir, rigid_config, rigid_matrix, rigid_stage, rigid_path, rigid_transform_path)
    else:
        rigid_matrix, rigid_stage = cached_rigid
    stages.append(rigid_stage)

    if bool(getattr(args, "stop_after_rigid", False)):
        summary = build_summary(
            args,
            fixed_path,
            moving_path,
            teacher_path,
            fixed_batch,
            teacher_batch,
            device,
            warped_extension,
            winsor_lower,
            winsor_upper,
            rigid_scales,
            rigid_iterations,
            rigid_smoothing_sigmas,
            affine_scales,
            affine_iterations,
            affine_smoothing_sigmas,
            syn_scales,
            syn_iterations,
            syn_smoothing_sigmas,
            stages,
            [],
            rigid_cache_dir,
            affine_diagnostics=None,
            syn_diagnostics=None,
        )
        write_summary(output_dir, summary)
        return summary

    start = time.perf_counter()
    affine_init = affine_init_from_args(args, rigid_matrix, fixed_reg_batch)
    affine = AffineRegistration(
        scales=affine_scales,
        iterations=affine_iterations,
        fixed_images=fixed_reg_batch,
        moving_images=moving_reg_batch,
        loss_type="mi",
        loss_params=mi_loss_params(args),
        optimizer=str(args.affine_optimizer),
        optimizer_lr=float(args.affine_lr),
        init_rigid=affine_init,
        around_center=bool(args.affine_around_center),
        smoothing_sigmas=affine_smoothing_sigmas,
        progress_bar=bool(args.progress_bar),
    )
    affine_initial_matrix = affine.get_affine_matrix(homogenous=False).detach()
    affine.optimize()
    affine_seconds = time.perf_counter() - start
    affine_final_matrix = affine.get_affine_matrix(homogenous=False).detach()
    with torch.no_grad():
        affine_moved = affine.evaluate(fixed_reg_batch, moving_batch)
    affine_path = output_dir / f"rigid_affine_moving_warped{warped_extension}"
    transform_path = output_dir / "rigid_affine_0GenericAffine.mat"
    write_fixed_space_image(affine_moved, fixed_batch, affine_path)
    affine.save_as_ants_transforms(str(transform_path))
    stages.append(
        summarize_stage("rigid_affine", affine_seconds, affine_moved, fixed_batch, teacher_batch, affine_path, transform_path)
    )
    teacher_affine_matrix = load_affine_transform_tensor(
        Path(args.teacher_affine),
        fixed_reg_batch.dims,
        fixed_reg_batch.device,
        affine_final_matrix.dtype,
    ).repeat(fixed_reg_batch.size(), 1, 1)
    affine_diagnostics = summarize_affine_diagnostics(affine_initial_matrix, affine_final_matrix, teacher_affine_matrix)

    final_registration = affine
    syn_diagnostics = None
    if bool(args.include_syn):
        syn_progress = SynProgressRecorder()
        start = time.perf_counter()
        syn = SyNRegistration(
            scales=syn_scales,
            iterations=syn_iterations,
            fixed_images=fixed_reg_batch,
            moving_images=moving_reg_batch,
            loss_type="cc",
            cc_kernel_size=int(args.syn_cc_kernel_size),
            optimizer=str(args.syn_optimizer),
            optimizer_params={
                "compose_n": int(getattr(args, "syn_compose_n", 1)),
                "scaledown": bool(getattr(args, "syn_scaledown", False)),
            },
            optimizer_lr=float(args.syn_lr),
            smooth_warp_sigma=float(args.syn_smooth_warp_sigma),
            smooth_grad_sigma=float(args.syn_smooth_grad_sigma),
            init_affine=affine.get_affine_matrix().detach(),
            smoothing_sigmas=syn_smoothing_sigmas,
            progress_bar=bool(args.progress_bar),
            progress_callback=syn_progress,
            record_diagnostics=True,
        )
        syn.optimize()
        syn_seconds = time.perf_counter() - start
        with torch.no_grad():
            syn_moved = syn.evaluate(
                fixed_reg_batch,
                moving_batch,
                interpolation_device=torch.device("cpu") if str(device).startswith("mps") else None,
            )
        syn_path = output_dir / f"rigid_affine_syn_moving_warped{warped_extension}"
        syn_transform_path = output_dir / "rigid_affine_syn_1Warp.nii"
        write_fixed_space_image(syn_moved, fixed_batch, syn_path)
        syn.save_as_ants_transforms(str(syn_transform_path))
        stages.append(
            summarize_stage("rigid_affine_syn", syn_seconds, syn_moved, fixed_batch, teacher_batch, syn_path, syn_transform_path)
        )
        syn_diagnostics = summarize_syn_diagnostics(
            syn,
            fixed_reg_batch,
            moving_batch,
            interpolation_device=torch.device("cpu") if str(device).startswith("mps") else None,
            scale_final_losses=syn_progress.scale_final_losses(),
        )
        final_registration = syn

    payloads = payload_paths_from_args(args)
    payload_results = apply_payloads(
        payloads,
        final_registration,
        fixed_reg_batch,
        fixed_batch,
        device,
        output_dir,
        warped_extension,
    )

    summary = build_summary(
        args,
        fixed_path,
        moving_path,
        teacher_path,
        fixed_batch,
        teacher_batch,
        device,
        warped_extension,
        winsor_lower,
        winsor_upper,
        rigid_scales,
        rigid_iterations,
        rigid_smoothing_sigmas,
        affine_scales,
        affine_iterations,
        affine_smoothing_sigmas,
        syn_scales,
        syn_iterations,
        syn_smoothing_sigmas,
        stages,
        payload_results,
        rigid_cache_dir,
        affine_diagnostics=affine_diagnostics,
        syn_diagnostics=syn_diagnostics,
    )
    write_summary(output_dir, summary)
    return summary


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_number_list(raw_value: str, caster: Any, label: str) -> List[Any]:
    try:
        values = [caster(item.strip()) for item in str(raw_value).split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError(f"{label} must be a comma-separated list") from exc
    if not values:
        raise ValueError(f"{label} must contain at least one value")
    return values


def parse_winsorize(raw_value: str) -> List[float]:
    values = parse_number_list(raw_value, float, "winsorize")
    if len(values) != 2 or not 0.0 <= values[0] < values[1] <= 1.0:
        raise ValueError("winsorize must be two quantiles satisfying 0 <= lower < upper <= 1")
    return values


def parse_warped_extension(raw_value: str) -> str:
    value = str(raw_value).strip()
    if not value.startswith("."):
        raise ValueError("warped-extension must start with '.'")
    if value not in {".tif", ".tiff", ".nii", ".nii.gz", ".nrrd", ".mha", ".mhd"}:
        raise ValueError("warped-extension must be a SimpleITK-writable image extension")
    return value


def mi_loss_params(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "num_bins": int(args.mi_bins),
        "sampling_fraction": float(getattr(args, "mi_sampling_fraction", 1.0)),
        "sampling_strategy": str(getattr(args, "mi_sampling_strategy", "none")),
    }


def rigid_cache_config(
    args: argparse.Namespace,
    fixed_path: Path,
    moving_path: Path,
    teacher_path: Path,
    rigid_scales: List[float],
    rigid_iterations: List[int],
    rigid_smoothing_sigmas: List[float],
    warped_extension: str,
) -> Dict[str, Any]:
    return {
        "fixed": str(fixed_path),
        "moving": str(moving_path),
        "teacher": str(teacher_path),
        "warped_extension": warped_extension,
        "rigid": {
            "loss": "mi",
            "mi_bins": int(args.mi_bins),
            "mi_sampling_fraction": float(getattr(args, "mi_sampling_fraction", 1.0)),
            "mi_sampling_strategy": str(getattr(args, "mi_sampling_strategy", "none")),
            "scales": rigid_scales,
            "iterations": rigid_iterations,
            "smoothing_sigmas_vox": rigid_smoothing_sigmas,
            "learning_rate": float(args.rigid_lr),
            "optimizer": str(args.rigid_optimizer),
            "initialization": "center_of_frame",
            "around_center": bool(args.rigid_around_center),
        },
        "preprocessing": {
            "winsorize": list(parse_winsorize(args.winsorize)),
            "histogram_matching": bool(args.histogram_matching),
        },
    }


def load_rigid_cache(
    cache_dir: Optional[Path],
    expected_config: Dict[str, Any],
    device: str,
    fixed_batch: BatchedImages,
    output_rigid_path: Path,
) -> Optional[Any]:
    if cache_dir is None:
        return None
    config_path = cache_dir / "rigid_config.json"
    matrix_path = cache_dir / "rigid_matrix.pt"
    stage_path = cache_dir / "rigid_stage.json"
    transform_path = cache_dir / "rigid_0GenericAffine.mat"
    warped_path = cache_dir / f"rigid_moving_warped{expected_config['warped_extension']}"
    existing = [path.exists() for path in (config_path, matrix_path, stage_path, warped_path)]
    if not any(existing):
        return None
    if not all(existing):
        raise ValueError(f"Incomplete rigid cache under {cache_dir}")
    cached_config = json.loads(config_path.read_text(encoding="utf-8"))
    if cached_config != expected_config:
        raise ValueError(f"Rigid cache config mismatch under {cache_dir}")

    matrix = torch.load(matrix_path, map_location=device).detach()
    if not transform_path.exists():
        write_affine_tensor_transform(matrix, transform_path)

    output_rigid_path.parent.mkdir(parents=True, exist_ok=True)
    output_transform_path = output_rigid_path.parent / transform_path.name
    shutil.copyfile(warped_path, output_rigid_path)
    shutil.copyfile(transform_path, output_transform_path)
    stage_data = json.loads(stage_path.read_text(encoding="utf-8"))
    stage = StageResult(
        stage="rigid",
        seconds=0.0,
        warped_path=output_rigid_path,
        transform_path=output_transform_path,
        finite=bool(stage_data["finite"]),
        non_constant=bool(stage_data["non_constant"]),
        geometry_matches_fixed=image_geometry_matches(output_rigid_path, fixed_batch),
        metrics_vs_fixed={key: float(value) for key, value in stage_data["metrics_vs_fixed"].items()},
        metrics_vs_teacher={key: float(value) for key, value in stage_data["metrics_vs_teacher"].items()},
    )
    return matrix, stage


def write_rigid_cache(
    cache_dir: Path,
    config: Dict[str, Any],
    rigid_matrix: torch.Tensor,
    rigid_stage: StageResult,
    rigid_path: Path,
    rigid_transform_path: Path,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "rigid_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    torch.save(rigid_matrix.detach().cpu(), cache_dir / "rigid_matrix.pt")
    stage_data = stage_to_dict(rigid_stage)
    stage_data["warped_path"] = str(cache_dir / f"rigid_moving_warped{config['warped_extension']}")
    stage_data["transform_path"] = str(cache_dir / "rigid_0GenericAffine.mat")
    (cache_dir / "rigid_stage.json").write_text(json.dumps(stage_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copyfile(rigid_path, cache_dir / f"rigid_moving_warped{config['warped_extension']}")
    shutil.copyfile(rigid_transform_path, cache_dir / "rigid_0GenericAffine.mat")


def write_affine_tensor_transform(matrix: torch.Tensor, path: Path) -> None:
    matrix = matrix.detach().cpu()
    if matrix.ndim == 3:
        matrix = matrix[0]
    dims = int(matrix.shape[0])
    transform = sitk.AffineTransform(dims)
    transform.SetMatrix(matrix[:, :dims].flatten().double().tolist())
    transform.SetTranslation(matrix[:, -1].flatten().double().tolist())
    transform.SetFixedParameters([0.0] * dims)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteTransform(transform, str(path))


def affine_init_from_args(args: argparse.Namespace, rigid_matrix: torch.Tensor, fixed_batch: BatchedImages) -> Any:
    mode = str(args.affine_init)
    if mode == "rigid":
        return rigid_matrix.detach().to(device=fixed_batch.device)
    if mode == "cof":
        return "cof"
    if mode == "identity":
        dims = fixed_batch.dims
        return torch.eye(dims, dims + 1, device=fixed_batch.device, dtype=rigid_matrix.dtype).unsqueeze(0).repeat(
            fixed_batch.size(), 1, 1
        )
    if mode == "teacher":
        return load_affine_transform_tensor(Path(args.teacher_affine), fixed_batch.dims, fixed_batch.device, rigid_matrix.dtype).repeat(
            fixed_batch.size(), 1, 1
        )
    raise ValueError(f"Unsupported affine initialization: {mode}")


def load_affine_transform_tensor(path: Path, dims: int, device: str, dtype: torch.dtype) -> torch.Tensor:
    transform = sitk.ReadTransform(str(path))
    parameters = list(transform.GetParameters())
    expected = dims * dims + dims
    if len(parameters) != expected:
        raise ValueError(f"Expected {expected} affine parameters for {dims}D transform, got {len(parameters)}")
    matrix = torch.tensor(parameters[: dims * dims], device=device, dtype=dtype).reshape(dims, dims)
    translation = torch.tensor(parameters[dims * dims :], device=device, dtype=dtype)
    fixed_parameters = list(transform.GetFixedParameters())
    if len(fixed_parameters) >= dims:
        center = torch.tensor(fixed_parameters[:dims], device=device, dtype=dtype)
    else:
        center = torch.zeros(dims, device=device, dtype=dtype)
    fireants_translation = translation + center - matrix @ center
    return torch.cat([matrix, fireants_translation[:, None]], dim=1).unsqueeze(0)


def sampled_flatten(array: torch.Tensor, max_samples: int = 1_000_000) -> torch.Tensor:
    sample = array.detach().float().cpu().flatten()
    if sample.numel() > max_samples:
        step = (sample.numel() + max_samples - 1) // max_samples
        sample = sample[::step]
    return sample


def resample_to_fixed(fixed_batch: BatchedImages, moving_batch: BatchedImages) -> torch.Tensor:
    moving = moving_batch().detach()
    fixed_shape = fixed_batch().shape[2:]
    if tuple(moving.shape[2:]) == tuple(fixed_shape):
        return moving.clone()
    return device_aware_interpolate(
        moving,
        size=fixed_shape,
        mode=moving_batch.interpolate_mode,
        align_corners=True,
    )


def write_fixed_space_image(tensor: torch.Tensor, fixed_batch: BatchedImages, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    FakeBatchedImages(tensor.detach(), fixed_batch).write_image(str(path))


def payload_paths_from_args(args: argparse.Namespace) -> List[Path]:
    if args.payload is not None:
        return [Path(path) for path in args.payload]
    if args.skip_default_payloads:
        return []
    return [path for path in DEFAULT_PAYLOADS if path.exists()]


def apply_payloads(
    payloads: List[Path],
    registration: Any,
    fixed_reg_batch: BatchedImages,
    fixed_output_batch: BatchedImages,
    device: str,
    output_dir: Path,
    warped_extension: str,
) -> List[Dict[str, Any]]:
    results = []
    for payload_path in payloads:
        payload_path = Path(payload_path)
        if not payload_path.exists():
            results.append({"payload_path": str(payload_path), "status": "missing"})
            continue
        payload_image = Image.load_file(str(payload_path), device=device)
        payload_batch = BatchedImages([payload_image])
        with torch.no_grad():
            moved = registration.evaluate(
                fixed_reg_batch,
                payload_batch,
                interpolation_device=torch.device("cpu") if str(device).startswith("mps") else None,
            )
        output_path = output_dir / f"{payload_path.stem}_warped{warped_extension}"
        write_fixed_space_image(moved, fixed_output_batch, output_path)
        teacher_path = DEFAULT_PAYLOAD_TEACHERS.get(payload_path.name)
        metrics_vs_teacher = {}
        if teacher_path is not None and teacher_path.exists():
            teacher_batch = BatchedImages([Image.load_file(str(teacher_path), device="cpu")])
            metrics_vs_teacher = pair_metrics(teacher_batch().detach().cpu(), moved.detach().cpu())
        results.append(
            {
                "payload_path": str(payload_path),
                "warped_path": str(output_path),
                "teacher_path": str(teacher_path) if teacher_path is not None else "",
                "teacher_readable": bool(teacher_path is not None and teacher_path.exists()),
                "finite": bool(torch.isfinite(moved.detach()).all().cpu().item()),
                "non_constant": not tensor_is_constant(moved.detach().cpu()),
                "geometry_matches_fixed": image_geometry_matches(output_path, fixed_output_batch),
                "metrics_vs_teacher": metrics_vs_teacher,
                "status": "complete",
            }
        )
    return results


def build_summary(
    args: argparse.Namespace,
    fixed_path: Path,
    moving_path: Path,
    teacher_path: Path,
    fixed_batch: BatchedImages,
    teacher_batch: BatchedImages,
    device: str,
    warped_extension: str,
    winsor_lower: float,
    winsor_upper: float,
    rigid_scales: List[float],
    rigid_iterations: List[int],
    rigid_smoothing_sigmas: List[float],
    affine_scales: List[float],
    affine_iterations: List[int],
    affine_smoothing_sigmas: List[float],
    syn_scales: List[float],
    syn_iterations: List[int],
    syn_smoothing_sigmas: List[float],
    stages: List[StageResult],
    payload_results: List[Dict[str, Any]],
    rigid_cache_dir: Optional[Path],
    affine_diagnostics: Optional[Dict[str, Any]],
    syn_diagnostics: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    stage_dicts = [stage_to_dict(stage) for stage in stages]
    summary = {
        "teacher_profile": teacher_profile_summary(),
        "fixed": image_summary(fixed_path),
        "moving": image_summary(moving_path),
        "teacher": image_summary(teacher_path),
        "teacher_metrics_vs_fixed": pair_metrics(fixed_batch().detach().cpu(), teacher_batch().detach().cpu()),
        "teacher_affine_path": str(args.teacher_affine),
        "teacher_affine_readable": transform_readable(Path(args.teacher_affine)),
        "teacher_warp_path": str(args.teacher_warp),
        "teacher_warp_readable": transform_readable(Path(args.teacher_warp)),
        "command_provenance": command_provenance(args),
        "device": device,
        "warped_extension": warped_extension,
        "winsorize": [winsor_lower, winsor_upper],
        "histogram_matching": bool(args.histogram_matching),
        "rigid_cache_dir": str(rigid_cache_dir) if rigid_cache_dir is not None else "",
        "rigid": {
            "loss": "mi",
            "mi_bins": int(args.mi_bins),
            "mi_sampling_fraction": float(getattr(args, "mi_sampling_fraction", 1.0)),
            "mi_sampling_strategy": str(getattr(args, "mi_sampling_strategy", "none")),
            "scales": rigid_scales,
            "iterations": rigid_iterations,
            "smoothing_sigmas_vox": rigid_smoothing_sigmas,
            "learning_rate": float(args.rigid_lr),
            "optimizer": str(args.rigid_optimizer),
            "initialization": "center_of_frame",
            "around_center": bool(args.rigid_around_center),
        },
        "affine": {
            "loss": "mi",
            "mi_bins": int(args.mi_bins),
            "mi_sampling_fraction": float(getattr(args, "mi_sampling_fraction", 1.0)),
            "mi_sampling_strategy": str(getattr(args, "mi_sampling_strategy", "none")),
            "scales": affine_scales,
            "iterations": affine_iterations,
            "smoothing_sigmas_vox": affine_smoothing_sigmas,
            "learning_rate": float(args.affine_lr),
            "optimizer": str(args.affine_optimizer),
            "initialization": str(args.affine_init),
            "around_center": bool(args.affine_around_center),
        },
        "syn": {
            "enabled": bool(args.include_syn),
            "loss": "cc",
            "cc_kernel_size": int(args.syn_cc_kernel_size),
            "scales": syn_scales,
            "iterations": syn_iterations,
            "smoothing_sigmas_vox": syn_smoothing_sigmas,
            "learning_rate": float(args.syn_lr),
            "optimizer": str(args.syn_optimizer),
            "optimizer_params": {
                "compose_n": int(getattr(args, "syn_compose_n", 1)),
                "scaledown": bool(getattr(args, "syn_scaledown", False)),
            },
            "smooth_warp_sigma": float(args.syn_smooth_warp_sigma),
            "smooth_grad_sigma": float(args.syn_smooth_grad_sigma),
        },
        "stages": stage_dicts,
        "strict_trend_gate": strict_trend_gate(stage_dicts),
        "payloads": payload_results,
    }
    if affine_diagnostics is not None:
        summary["affine_diagnostics"] = affine_diagnostics
    if syn_diagnostics is not None:
        summary["syn_diagnostics"] = syn_diagnostics
    return summary


def command_provenance(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "module": "fireants.scripts.ants_parity_calibration",
        "command": "python -m fireants.scripts.ants_parity_calibration",
        "args": {key: stringify_arg_value(value) for key, value in sorted(vars(args).items())},
    }


def stringify_arg_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [stringify_arg_value(item) for item in value]
    if isinstance(value, tuple):
        return [stringify_arg_value(item) for item in value]
    return value


def summarize_affine_diagnostics(initial: torch.Tensor, final: torch.Tensor, teacher: torch.Tensor) -> Dict[str, Any]:
    initial_cpu = initial.detach().cpu()
    final_cpu = final.detach().cpu()
    teacher_cpu = teacher.detach().cpu()
    return {
        "initial_matrix": tensor_to_list(initial_cpu),
        "final_matrix": tensor_to_list(final_cpu),
        "teacher_matrix": tensor_to_list(teacher_cpu),
        "initial": affine_matrix_stats(initial_cpu),
        "final": affine_matrix_stats(final_cpu),
        "teacher": affine_matrix_stats(teacher_cpu),
        "delta_final_vs_initial": matrix_delta(final_cpu, initial_cpu),
        "delta_final_vs_teacher": matrix_delta(final_cpu, teacher_cpu),
        "delta_initial_vs_teacher": matrix_delta(initial_cpu, teacher_cpu),
    }


def affine_matrix_stats(matrix: torch.Tensor) -> Dict[str, Any]:
    linear = matrix[..., :-1]
    translation = matrix[..., -1]
    singular_values = torch.linalg.svdvals(linear.float())
    determinant = torch.linalg.det(linear.float())
    return {
        "determinant": tensor_to_list(determinant),
        "singular_values": tensor_to_list(singular_values),
        "translation_norm": tensor_to_list(torch.linalg.vector_norm(translation.float(), dim=-1)),
    }


def matrix_delta(left: torch.Tensor, right: torch.Tensor) -> Dict[str, float]:
    diff = left.float() - right.float()
    return {
        "frobenius": float(torch.linalg.vector_norm(diff).item()),
        "max_abs": float(diff.abs().max().item()),
    }


def summarize_syn_diagnostics(
    syn: SyNRegistration,
    fixed_batch: BatchedImages,
    moving_batch: BatchedImages,
    interpolation_device: Optional[torch.device],
    scale_final_losses: Dict[str, float],
) -> Dict[str, Any]:
    fwd_warp = syn.fwd_warp.get_warp().detach().cpu()
    rev_warp = syn.rev_warp.get_warp().detach().cpu()
    with torch.no_grad():
        params = syn.get_warp_parameters(
            fixed_batch,
            moving_batch,
            interpolation_device=interpolation_device,
        )
    composed = params["grid"].detach().cpu()
    return {
        "forward_warp": warp_stats(fwd_warp),
        "reverse_warp": warp_stats(rev_warp),
        "composed_warp": warp_stats(composed),
        "updates": summarize_syn_update_diagnostics(getattr(syn, "update_diagnostics", [])),
        "scale_final_losses": scale_final_losses,
    }


def summarize_syn_update_diagnostics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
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
            "max_forward_grad_l2": max(float(record["forward_grad_l2"]) for record in scale_records),
            "max_reverse_grad_l2": max(float(record["reverse_grad_l2"]) for record in scale_records),
            "max_forward_update_l2": max(float(record["forward_update_l2"]) for record in scale_records),
            "max_reverse_update_l2": max(float(record["reverse_update_l2"]) for record in scale_records),
            "last_forward_warp_l2": float(scale_records[-1]["forward_warp_l2_after"]),
            "last_reverse_warp_l2": float(scale_records[-1]["reverse_warp_l2_after"]),
        }
    return {"count": len(records), "by_scale": summaries}


def warp_stats(warp: torch.Tensor) -> Dict[str, float]:
    array = warp.detach().float().cpu()
    magnitude = torch.linalg.vector_norm(array, dim=-1)
    return {
        "min": float(array.min().item()),
        "max": float(array.max().item()),
        "mean": float(array.mean().item()),
        "std": float(array.std(unbiased=False).item()),
        "l2": float(torch.linalg.vector_norm(array).item()),
        "magnitude_min": float(magnitude.min().item()),
        "magnitude_max": float(magnitude.max().item()),
        "magnitude_mean": float(magnitude.mean().item()),
    }


def tensor_to_list(tensor: torch.Tensor) -> Any:
    return tensor.detach().cpu().tolist()


class SynProgressRecorder:
    def __init__(self) -> None:
        self._loss_by_scale: Dict[str, float] = {}

    def __call__(self, event: Dict[str, Any]) -> None:
        if event.get("event") == "iteration" and "loss" in event and "scale" in event:
            self._loss_by_scale[str(event["scale"])] = float(event["loss"])

    def scale_final_losses(self) -> Dict[str, float]:
        return dict(self._loss_by_scale)


def teacher_profile_summary() -> Dict[str, Any]:
    return {
        "source_script": "/Users/ddharmap/gitRepo/ANTs/ants_toRef.sh",
        "source_profile": "/Users/ddharmap/gitRepo/ANTs/.agents/references/zebrafish-registration-profile.md",
        "stage_order": ["Rigid", "Affine", "SyN"],
        "global_options": {
            "dimensionality": 3,
            "float": 1,
            "interpolation": "WelchWindowedSinc",
            "winsorize": [0.05, 0.95],
            "histogram_matching": True,
            "initial_moving_transform": "center_of_mass",
        },
        "rigid": {
            "transform": "Rigid[0.1]",
            "metric": "MI[fixed,moving,1,32,Regular,0.25]",
            "iterations": [200, 200, 200, 0],
            "shrink_factors": [12, 8, 4, 2],
            "smoothing_sigmas_vox": [4, 3, 2, 1],
        },
        "affine": {
            "transform": "Affine[0.1]",
            "metric": "MI[fixed,moving,1,32,Regular,0.25]",
            "iterations": [200, 200, 200, 0],
            "shrink_factors": [12, 8, 4, 2],
            "smoothing_sigmas_vox": [4, 3, 2, 1],
        },
        "syn": {
            "transform": "SyN[0.25,6,0.1]",
            "metric": "CC[fixed,moving,1,4]",
            "iterations": [200, 200, 200, 200, 10],
            "shrink_factors": [12, 8, 4, 2, 1],
            "smoothing_sigmas_vox": [4, 3, 2, 1, 0],
        },
    }


def strict_trend_gate(stages: List[Dict[str, Any]]) -> Dict[str, Any]:
    checks = []
    passed = True
    for index, stage in enumerate(stages):
        stage_passed = bool(stage["finite"] and stage["non_constant"] and stage["geometry_matches_fixed"])
        if index > 0:
            previous = stages[index - 1]
            fixed_ok = (
                stage["metrics_vs_fixed"]["ncc"] >= previous["metrics_vs_fixed"]["ncc"] - 1e-6
                and stage["metrics_vs_fixed"]["mse"] <= previous["metrics_vs_fixed"]["mse"] + 1e-6
                and stage["metrics_vs_fixed"]["mae"] <= previous["metrics_vs_fixed"]["mae"] + 1e-6
            )
            teacher_ok = (
                stage["metrics_vs_teacher"]["ncc"] >= previous["metrics_vs_teacher"]["ncc"] - 1e-6
                and stage["metrics_vs_teacher"]["mse"] <= previous["metrics_vs_teacher"]["mse"] + 1e-6
                and stage["metrics_vs_teacher"]["mae"] <= previous["metrics_vs_teacher"]["mae"] + 1e-6
            )
            stage_passed = bool(stage_passed and fixed_ok and teacher_ok)
        checks.append({"stage": stage["stage"], "passed": stage_passed})
        passed = bool(passed and stage_passed)
    return {"passed": passed, "checks": checks}


def summarize_stage(
    stage: str,
    seconds: float,
    moved: torch.Tensor,
    fixed_batch: BatchedImages,
    teacher_batch: BatchedImages,
    warped_path: Optional[Path],
    transform_path: Optional[Path],
) -> StageResult:
    fixed = fixed_batch().detach().cpu()
    teacher = teacher_batch().detach().cpu()
    moved_cpu = moved.detach().cpu()
    return StageResult(
        stage=stage,
        seconds=float(seconds),
        warped_path=warped_path,
        transform_path=transform_path,
        finite=bool(torch.isfinite(moved_cpu).all().item()),
        non_constant=not tensor_is_constant(moved_cpu),
        geometry_matches_fixed=warped_path is not None and image_geometry_matches(warped_path, fixed_batch),
        metrics_vs_fixed=pair_metrics(fixed, moved_cpu),
        metrics_vs_teacher=pair_metrics(teacher, moved_cpu),
    )


def tensor_is_constant(tensor: torch.Tensor, atol: float = 1e-7) -> bool:
    tensor = tensor.detach()
    return bool(torch.isclose(tensor.amin(), tensor.amax(), rtol=0.0, atol=atol).item())


def pair_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> Dict[str, float]:
    reference = robust_normalize(reference)
    candidate = robust_normalize(candidate)
    if tuple(candidate.shape[2:]) != tuple(reference.shape[2:]):
        candidate = device_aware_interpolate(
            candidate,
            size=reference.shape[2:],
            mode="trilinear" if reference.ndim == 5 else "bilinear",
            align_corners=True,
        )
    diff = candidate - reference
    mse = torch.mean(diff.square()).item()
    mae = torch.mean(diff.abs()).item()
    ref_centered = reference - reference.mean()
    cand_centered = candidate - candidate.mean()
    denom = torch.sqrt(torch.sum(ref_centered.square()) * torch.sum(cand_centered.square())).item()
    ncc = 0.0 if denom == 0.0 else torch.sum(ref_centered * cand_centered).item() / denom
    return {"mse": float(mse), "mae": float(mae), "ncc": float(ncc)}


def robust_normalize(tensor: torch.Tensor, max_samples: int = 1_000_000) -> torch.Tensor:
    array = tensor.detach().float().cpu()
    sample = sampled_flatten(array, max_samples=max_samples)
    lo = torch.quantile(sample, 0.01)
    hi = torch.quantile(sample, 0.99)
    if (hi - lo).abs().item() < 1e-6:
        hi = lo + 1.0
    return torch.clamp((array - lo) / (hi - lo), 0.0, 1.0)


def image_summary(path: Path) -> Dict[str, Any]:
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayViewFromImage(image)
    return {
        "path": str(path),
        "size_xyz": list(image.GetSize()),
        "shape_zyx": list(array.shape),
        "spacing_xyz": list(image.GetSpacing()),
        "origin_xyz": list(image.GetOrigin()),
        "direction": list(image.GetDirection()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def image_geometry_matches(path: Path, fixed_batch: BatchedImages) -> bool:
    if not path.exists():
        return False
    image = sitk.ReadImage(str(path))
    fixed = fixed_batch.images[0].itk_image
    return (
        tuple(image.GetSize()) == tuple(fixed.GetSize())
        and values_close(image.GetSpacing(), fixed.GetSpacing())
        and values_close(image.GetOrigin(), fixed.GetOrigin())
        and values_close(image.GetDirection(), fixed.GetDirection())
    )


def values_close(left: Iterable[float], right: Iterable[float], atol: float = 1e-6) -> bool:
    return all(abs(float(a) - float(b)) <= atol for a, b in zip(left, right))


def transform_readable(path: Path) -> bool:
    if not path.exists():
        return False
    lower_name = path.name.lower()
    try:
        if lower_name.endswith((".nii", ".nii.gz", ".nrrd", ".mha", ".mhd")):
            sitk.ReadImage(str(path))
        else:
            sitk.ReadTransform(str(path))
    except RuntimeError:
        return False
    return True


def stage_to_dict(stage: StageResult) -> Dict[str, Any]:
    return {
        "stage": stage.stage,
        "seconds": stage.seconds,
        "warped_path": str(stage.warped_path) if stage.warped_path else "",
        "transform_path": str(stage.transform_path) if stage.transform_path else "",
        "transform_readable": transform_readable(stage.transform_path) if stage.transform_path else "",
        "finite": stage.finite,
        "non_constant": stage.non_constant,
        "geometry_matches_fixed": stage.geometry_matches_fixed,
        "metrics_vs_fixed": stage.metrics_vs_fixed,
        "metrics_vs_teacher": stage.metrics_vs_teacher,
    }


def write_summary(output_dir: Path, summary: Dict[str, Any]) -> None:
    metrics_json = output_dir / "metrics.json"
    metrics_csv = output_dir / "metrics.csv"
    metrics_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rows = flatten_stage_rows(summary)
    with metrics_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def flatten_stage_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for stage in summary["stages"]:
        rows.append(
            {
                "stage": stage["stage"],
                "seconds": f"{stage['seconds']:.6f}",
                "device": summary["device"],
                "warped_path": stage["warped_path"],
                "transform_path": stage["transform_path"],
                "transform_readable": stage["transform_readable"],
                "finite": stage["finite"],
                "non_constant": stage["non_constant"],
                "geometry_matches_fixed": stage["geometry_matches_fixed"],
                "mse_vs_fixed": f"{stage['metrics_vs_fixed']['mse']:.6f}",
                "mae_vs_fixed": f"{stage['metrics_vs_fixed']['mae']:.6f}",
                "ncc_vs_fixed": f"{stage['metrics_vs_fixed']['ncc']:.6f}",
                "mse_vs_teacher": f"{stage['metrics_vs_teacher']['mse']:.6f}",
                "mae_vs_teacher": f"{stage['metrics_vs_teacher']['mae']:.6f}",
                "ncc_vs_teacher": f"{stage['metrics_vs_teacher']['ncc']:.6f}",
            }
        )
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
