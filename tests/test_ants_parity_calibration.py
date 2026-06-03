import csv
import json
from concurrent.futures import ThreadPoolExecutor as RealThreadPoolExecutor
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from fireants.scripts import ants_parity_calibration as calibration
from fireants.scripts import ants_parity_overnight as overnight


def _write_image(path: Path, offset: int = 0) -> None:
    array = np.zeros((32, 32, 32), dtype=np.float32)
    array[9 + offset : 23 + offset, 10:22, 10:22] = 1.0
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(image, str(path))


def test_pair_metrics_prefers_identical_tensor():
    reference = torch.zeros((1, 1, 8, 8, 8), dtype=torch.float32)
    reference[:, :, 2:6, 2:6, 2:6] = 1.0
    shifted = torch.roll(reference, shifts=1, dims=2)

    identical = calibration.pair_metrics(reference, reference)
    different = calibration.pair_metrics(reference, shifted)

    assert identical["mse"] == pytest.approx(0.0)
    assert identical["mae"] == pytest.approx(0.0)
    assert identical["ncc"] > different["ncc"]


def test_winsorize_tensor_clamps_quantiles():
    tensor = torch.arange(100, dtype=torch.float32)

    actual = calibration.winsorize_tensor(tensor, 0.1, 0.9)

    assert actual.min().item() == pytest.approx(torch.quantile(tensor, 0.1).item())
    assert actual.max().item() == pytest.approx(torch.quantile(tensor, 0.9).item())


def test_run_calibration_tiny_cpu_smoke(tmp_path):
    fixed = tmp_path / "fixed.mha"
    moving = tmp_path / "moving.mha"
    teacher = tmp_path / "teacher.mha"
    output = tmp_path / "out"
    teacher_affine = tmp_path / "teacher.mat"
    _write_image(fixed)
    _write_image(moving, offset=1)
    _write_image(teacher)
    sitk.WriteTransform(sitk.AffineTransform(3), str(teacher_affine))

    args = Namespace(
        fixed=fixed,
        moving=moving,
        teacher=teacher,
        teacher_affine=teacher_affine,
        teacher_warp=teacher_affine,
        output_dir=output,
        device="cpu",
        warped_extension=".nii.gz",
        rigid_scales="1",
        rigid_iterations="1",
        rigid_smoothing_sigmas="0",
        affine_scales="1",
        affine_iterations="1",
        affine_smoothing_sigmas="0",
        syn_scales="1",
        syn_iterations="1",
        syn_smoothing_sigmas="0",
        rigid_lr=0.01,
        affine_lr=0.01,
        rigid_optimizer="Adam",
        affine_optimizer="Adam",
        rigid_around_center=True,
        affine_around_center=True,
        affine_init="rigid",
        syn_lr=0.01,
        syn_cc_kernel_size=3,
        syn_smooth_warp_sigma=0.0,
        syn_smooth_grad_sigma=0.0,
        syn_optimizer="SGD",
        mi_bins=16,
        winsorize="0.05,0.95",
        histogram_matching=False,
        include_syn=False,
        payload=None,
        skip_default_payloads=True,
        progress_bar=False,
    )

    summary = calibration.run_calibration(args)

    assert (output / "initial_resampled_moving.nii.gz").exists()
    assert (output / "rigid_moving_warped.nii.gz").exists()
    assert (output / "rigid_0GenericAffine.mat").exists()
    assert (output / "rigid_affine_moving_warped.nii.gz").exists()
    assert (output / "rigid_affine_0GenericAffine.mat").exists()
    assert (output / "metrics.json").exists()
    assert (output / "metrics.csv").exists()
    assert summary["teacher_affine_readable"] is True
    assert summary["teacher_profile"]["stage_order"] == ["Rigid", "Affine", "SyN"]
    assert summary["rigid_cache_dir"] == ""
    assert summary["command_provenance"]["module"] == "fireants.scripts.ants_parity_calibration"
    assert "affine_diagnostics" in summary
    assert summary["affine_diagnostics"]["delta_final_vs_teacher"]["frobenius"] >= 0.0
    assert summary["strict_trend_gate"]["checks"]
    assert summary["strict_trend_gate"]["checks"][0]["passed"] is True
    assert [stage["stage"] for stage in summary["stages"]] == ["initial", "rigid", "rigid_affine"]
    assert all(stage["finite"] for stage in summary["stages"])
    assert all(stage["non_constant"] for stage in summary["stages"])
    assert all(stage["geometry_matches_fixed"] for stage in summary["stages"])
    assert summary["stages"][-1]["transform_readable"] is True

    written_summary = json.loads((output / "metrics.json").read_text())
    assert written_summary["device"] == "cpu"
    with (output / "metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[-1]["stage"] == "rigid_affine"
    assert rows[-1]["ncc_vs_teacher"] != ""


def test_new_calibration_args_parse():
    args = calibration.parse_args(
        [
            "--warped-extension",
            ".nii.gz",
            "--rigid-optimizer",
            "SGD",
            "--affine-optimizer",
            "SGD",
            "--no-rigid-around-center",
            "--no-affine-around-center",
            "--affine-init",
            "teacher",
            "--rigid-cache-dir",
            "/tmp/rigid-cache",
            "--stop-after-rigid",
        ]
    )

    assert args.warped_extension == ".nii.gz"
    assert args.rigid_cache_dir == Path("/tmp/rigid-cache")
    assert args.stop_after_rigid is True
    assert args.rigid_optimizer == "SGD"
    assert args.affine_optimizer == "SGD"
    assert args.rigid_around_center is False
    assert args.affine_around_center is False
    assert args.affine_init == "teacher"


def test_teacher_affine_loads_to_fireants_tensor(tmp_path):
    affine_path = tmp_path / "teacher.mat"
    transform = sitk.AffineTransform(3)
    transform.SetMatrix((1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0))
    transform.SetTranslation((4.0, 5.0, 6.0))
    transform.SetCenter((1.0, 2.0, 3.0))
    sitk.WriteTransform(transform, str(affine_path))

    tensor = calibration.load_affine_transform_tensor(affine_path, 3, "cpu", torch.float32)

    assert tensor.shape == (1, 3, 4)
    assert tensor[0, :, :3].flatten().tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0])
    assert tensor[0, :, 3].tolist() == pytest.approx([4.0, 3.0, 0.0])


@pytest.mark.parametrize("affine_init", ["rigid", "identity", "cof", "teacher"])
def test_affine_init_modes_run_on_tiny_data(tmp_path, affine_init):
    fixed = tmp_path / "fixed.mha"
    moving = tmp_path / "moving.mha"
    teacher = tmp_path / "teacher.mha"
    output = tmp_path / f"out_{affine_init}"
    teacher_affine = tmp_path / "teacher.mat"
    _write_image(fixed)
    _write_image(moving, offset=1)
    _write_image(teacher)
    sitk.WriteTransform(sitk.AffineTransform(3), str(teacher_affine))

    args = Namespace(
        fixed=fixed,
        moving=moving,
        teacher=teacher,
        teacher_affine=teacher_affine,
        teacher_warp=teacher_affine,
        output_dir=output,
        device="cpu",
        warped_extension=".nii.gz",
        rigid_scales="1",
        rigid_iterations="0",
        rigid_smoothing_sigmas="0",
        affine_scales="1",
        affine_iterations="0",
        affine_smoothing_sigmas="0",
        syn_scales="1",
        syn_iterations="1",
        syn_smoothing_sigmas="0",
        rigid_lr=0.01,
        affine_lr=0.01,
        rigid_optimizer="Adam",
        affine_optimizer="Adam",
        rigid_around_center=True,
        affine_around_center=True,
        affine_init=affine_init,
        syn_lr=0.01,
        syn_cc_kernel_size=3,
        syn_smooth_warp_sigma=0.0,
        syn_smooth_grad_sigma=0.0,
        syn_optimizer="SGD",
        syn_compose_n=1,
        syn_scaledown=True,
        mi_bins=16,
        winsorize="0.05,0.95",
        histogram_matching=False,
        include_syn=False,
        payload=None,
        skip_default_payloads=True,
        progress_bar=False,
    )

    summary = calibration.run_calibration(args)

    assert summary["affine"]["initialization"] == affine_init
    assert (output / "rigid_affine_0GenericAffine.mat").exists()
    assert summary["stages"][-1]["transform_readable"] is True


def test_rigid_cache_write_and_read_skips_rigid_stage(tmp_path):
    fixed = tmp_path / "fixed.mha"
    moving = tmp_path / "moving.mha"
    teacher = tmp_path / "teacher.mha"
    teacher_affine = tmp_path / "teacher.mat"
    cache_dir = tmp_path / "cache"
    _write_image(fixed)
    _write_image(moving, offset=1)
    _write_image(teacher)
    sitk.WriteTransform(sitk.AffineTransform(3), str(teacher_affine))

    base_args = dict(
        fixed=fixed,
        moving=moving,
        teacher=teacher,
        teacher_affine=teacher_affine,
        teacher_warp=teacher_affine,
        device="cpu",
        warped_extension=".nii.gz",
        rigid_cache_dir=cache_dir,
        rigid_scales="1",
        rigid_iterations="1",
        rigid_smoothing_sigmas="0",
        affine_scales="1",
        affine_iterations="0",
        affine_smoothing_sigmas="0",
        syn_scales="1",
        syn_iterations="1",
        syn_smoothing_sigmas="0",
        rigid_lr=0.01,
        affine_lr=0.01,
        rigid_optimizer="Adam",
        affine_optimizer="Adam",
        rigid_around_center=True,
        affine_around_center=True,
        affine_init="rigid",
        syn_lr=0.01,
        syn_cc_kernel_size=3,
        syn_smooth_warp_sigma=0.0,
        syn_smooth_grad_sigma=0.0,
        syn_optimizer="SGD",
        syn_compose_n=1,
        syn_scaledown=True,
        mi_bins=16,
        winsorize="0.05,0.95",
        histogram_matching=False,
        include_syn=False,
        payload=None,
        skip_default_payloads=True,
        progress_bar=False,
    )

    prewarm = calibration.run_calibration(Namespace(**base_args, output_dir=tmp_path / "prewarm", stop_after_rigid=True))
    (cache_dir / "rigid_0GenericAffine.mat").unlink()
    cached = calibration.run_calibration(Namespace(**base_args, output_dir=tmp_path / "cached", stop_after_rigid=False))

    assert (cache_dir / "rigid_matrix.pt").exists()
    assert (cache_dir / "rigid_0GenericAffine.mat").exists()
    assert [stage["stage"] for stage in prewarm["stages"]] == ["initial", "rigid"]
    assert [stage["stage"] for stage in cached["stages"]] == ["initial", "rigid", "rigid_affine"]
    assert cached["stages"][1]["seconds"] == pytest.approx(0.0)
    assert cached["stages"][1]["transform_readable"] is True
    assert cached["stages"][1]["metrics_vs_teacher"] == prewarm["stages"][1]["metrics_vs_teacher"]
    assert (tmp_path / "cached" / "rigid_moving_warped.nii.gz").exists()
    assert (tmp_path / "cached" / "rigid_0GenericAffine.mat").exists()


def test_syn_diagnostics_present_on_tiny_data(tmp_path):
    fixed = tmp_path / "fixed.mha"
    moving = tmp_path / "moving.mha"
    teacher = tmp_path / "teacher.mha"
    output = tmp_path / "out_syn"
    teacher_affine = tmp_path / "teacher.mat"
    _write_image(fixed)
    _write_image(moving, offset=1)
    _write_image(teacher)
    sitk.WriteTransform(sitk.AffineTransform(3), str(teacher_affine))

    args = Namespace(
        fixed=fixed,
        moving=moving,
        teacher=teacher,
        teacher_affine=teacher_affine,
        teacher_warp=teacher_affine,
        output_dir=output,
        device="cpu",
        warped_extension=".nii.gz",
        rigid_cache_dir=None,
        stop_after_rigid=False,
        rigid_scales="1",
        rigid_iterations="0",
        rigid_smoothing_sigmas="0",
        affine_scales="1",
        affine_iterations="0",
        affine_smoothing_sigmas="0",
        syn_scales="1",
        syn_iterations="1",
        syn_smoothing_sigmas="0",
        rigid_lr=0.01,
        affine_lr=0.01,
        rigid_optimizer="Adam",
        affine_optimizer="Adam",
        rigid_around_center=True,
        affine_around_center=True,
        affine_init="rigid",
        syn_lr=0.01,
        syn_cc_kernel_size=3,
        syn_smooth_warp_sigma=0.0,
        syn_smooth_grad_sigma=0.0,
        syn_optimizer="SGD",
        syn_compose_n=1,
        syn_scaledown=True,
        mi_bins=16,
        winsorize="0.05,0.95",
        histogram_matching=False,
        include_syn=True,
        payload=None,
        skip_default_payloads=True,
        progress_bar=False,
    )

    summary = calibration.run_calibration(args)

    assert "syn_diagnostics" in summary
    assert summary["syn_diagnostics"]["forward_warp"]["l2"] >= 0.0
    assert summary["syn_diagnostics"]["composed_warp"]["magnitude_mean"] >= 0.0
    assert summary["syn_diagnostics"]["updates"]["count"] == 1


def test_overnight_runner_uses_two_workers_and_starts_syn_after_affine(tmp_path, monkeypatch):
    seen_workers = []
    calls = []

    class RecordingExecutor(RealThreadPoolExecutor):
        def __init__(self, max_workers=None, *args, **kwargs):
            seen_workers.append(max_workers)
            super().__init__(max_workers=max_workers, *args, **kwargs)

    def fake_run(cmd, stdout=None, stderr=None, check=False, env=None):
        output_dir = Path(cmd[cmd.index("--output-dir") + 1])
        include_syn = "--include-syn" in cmd and "--no-include-syn" not in cmd
        calls.append({"candidate": output_dir.name, "phase": output_dir.parent.name, "include_syn": include_syn})
        output_dir.mkdir(parents=True, exist_ok=True)
        stages = [
            _stage("initial", 0.2, 0.2),
            _stage("rigid", 0.1, 0.1),
            _stage("rigid_affine", 0.08, 0.08),
        ]
        if include_syn:
            stages.append(_stage("rigid_affine_syn", 0.07, 0.07))
        summary = {
            "stages": stages,
            "strict_trend_gate": {"passed": True, "checks": [{"stage": stage["stage"], "passed": True} for stage in stages]},
        }
        (output_dir / "metrics.json").write_text(json.dumps(summary), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(overnight, "ThreadPoolExecutor", RecordingExecutor)
    monkeypatch.setattr(overnight.subprocess, "run", fake_run)

    exit_code = overnight.main(
        [
            "--output-root",
            str(tmp_path),
            "--device",
            "cpu",
            "--max-workers",
            "2",
            "--stop-after-hours",
            "1",
            "--warped-extension",
            ".nii.gz",
        ]
    )

    assert exit_code == 0
    assert 2 in seen_workers
    assert any(call["phase"] == "syn" and call["include_syn"] for call in calls)
    first_syn_index = next(index for index, call in enumerate(calls) if call["phase"] == "syn")
    assert all(call["phase"] == "affine" for call in calls[:first_syn_index])
    assert (tmp_path / "comparison.csv").exists()


def test_targeted_affine_v2_profile_builds_expected_candidate_shape():
    prewarm = overnight.build_targeted_rigid_cache_candidates()
    bounded = overnight.build_targeted_bounded_affine_candidates()
    non_teacher = [candidate for candidate in bounded if "_init_teacher_" not in candidate.name]
    anchors = [candidate for candidate in bounded if "_init_teacher_" in candidate.name]

    assert len(prewarm) == 2
    assert len(non_teacher) == 80
    assert len(anchors) == 12
    assert all(candidate.rigid_seed_name for candidate in prewarm + bounded)
    assert all("--no-include-syn" in candidate.flags for candidate in bounded)

    rows = []
    for index, candidate in enumerate(non_teacher[:30]):
        rows.append(
            {
                "candidate": candidate.name,
                "flags": candidate.flags,
                "status": "complete",
                "strict_gate_passed": index % 2 == 0,
                "affine_teacher_mse": str(0.01 + index * 0.001),
                "affine_fixed_mse": str(0.06 + index * 0.001),
            }
        )

    selected = overnight.select_targeted_full_profiles(rows)
    full = overnight.build_targeted_full_affine_candidates(selected)

    assert len(full) == 24
    assert all("_full_followup" in candidate.name for candidate in full)
    assert all(candidate.flags[candidate.flags.index("--affine-iterations") + 1] == "200,200,200,0" for candidate in full)


def test_targeted_affine_v3_profile_builds_dense_low_lr_candidate_shape():
    candidates = overnight.build_targeted_v3_affine_candidates()
    non_teacher = [candidate for candidate in candidates if "_init_teacher_" not in candidate.name]
    anchors = [candidate for candidate in candidates if "_init_teacher_" in candidate.name]

    assert len(non_teacher) == 324
    assert len(anchors) == 12
    assert any("_sgd_lr0p0001_bounded" in candidate.name for candidate in non_teacher)
    assert any("_sgd_lr0p0015_medium" in candidate.name for candidate in non_teacher)
    assert any("_adam_lr0p002_medium" in candidate.name for candidate in non_teacher)
    assert any("_init_identity_" in candidate.name for candidate in non_teacher)
    assert any(candidate.name.endswith("_zero") for candidate in non_teacher)
    assert all(candidate.rigid_seed_name for candidate in candidates)

    rows = []
    for index, candidate in enumerate(non_teacher[:90]):
        rows.append(
            {
                "candidate": candidate.name,
                "flags": candidate.flags,
                "status": "complete",
                "strict_gate_passed": "true" if index % 2 == 0 else "false",
                "affine_teacher_mse": str(0.01 + index * 0.001),
                "affine_fixed_mse": str(0.06 + index * 0.001),
            }
        )

    selected = overnight.select_targeted_full_profiles(rows, limit=72)
    full = overnight.build_targeted_full_affine_candidates(selected)

    assert len(full) == 72
    assert all("_init_teacher_" not in candidate.name for candidate in full)
    assert all("_full_followup" in candidate.name for candidate in full)
    assert all(candidate.flags[candidate.flags.index("--affine-iterations") + 1] == "200,200,200,0" for candidate in full)


def test_targeted_affine_v4_profile_adds_mi_sampling_and_narrower_followups():
    candidates = overnight.build_targeted_v4_affine_candidates()
    non_teacher = [candidate for candidate in candidates if "_init_teacher_" not in candidate.name]
    anchors = [candidate for candidate in candidates if "_init_teacher_" in candidate.name]

    assert len(non_teacher) == 84
    assert len(anchors) == 4
    assert any("_mi_full_" in candidate.name for candidate in non_teacher)
    assert any("--mi-sampling-fraction" in candidate.flags for candidate in non_teacher)
    assert all(candidate.rigid_seed_name == "rigid_lr005" for candidate in candidates)

    rows = []
    for index, candidate in enumerate(non_teacher[:40]):
        rows.append(
            {
                "candidate": candidate.name,
                "flags": candidate.flags,
                "status": "complete",
                "strict_gate_passed": "true",
                "affine_teacher_mse": str(0.01 + index * 0.001),
                "affine_fixed_mse": str(0.06 + index * 0.001),
            }
        )

    selected = overnight.select_targeted_full_profiles(rows, limit=32)
    full = overnight.build_targeted_full_affine_candidates(selected)

    assert len(full) == 32
    assert all("_full_followup" in candidate.name for candidate in full)
    assert all("--mi-sampling-strategy" in candidate.flags for candidate in full)


def test_targeted_affine_profile_command_adds_rigid_cache_dir(tmp_path):
    candidate = overnight.build_targeted_bounded_affine_candidates()[0]
    args = Namespace(
        output_root=tmp_path,
        device="cpu",
        warped_extension=".nii.gz",
        campaign_profile="targeted-affine-v3",
        threads_per_worker=3,
        progress_bar=False,
    )

    cmd = overnight.build_command(candidate, args, tmp_path / "candidate")

    assert "--rigid-cache-dir" in cmd
    cache_dir = Path(cmd[cmd.index("--rigid-cache-dir") + 1])
    assert cache_dir == tmp_path / "rigid_cache" / candidate.rigid_seed_name
    assert "--skip-default-payloads" in cmd
    assert cmd[cmd.index("--torch-threads") + 1] == "3"


def test_syn_update_diagnostics_are_summarized_by_scale():
    records = [
        {
            "scale": 4.0,
            "loss": 2.0,
            "forward_grad_l2": 1.0,
            "reverse_grad_l2": 2.0,
            "forward_update_l2": 0.1,
            "reverse_update_l2": 0.2,
            "forward_warp_l2_after": 0.3,
            "reverse_warp_l2_after": 0.4,
        },
        {
            "scale": 4.0,
            "loss": 1.5,
            "forward_grad_l2": 3.0,
            "reverse_grad_l2": 1.0,
            "forward_update_l2": 0.5,
            "reverse_update_l2": 0.1,
            "forward_warp_l2_after": 0.6,
            "reverse_warp_l2_after": 0.7,
        },
    ]

    summary = calibration.summarize_syn_update_diagnostics(records)

    assert summary["count"] == 2
    assert summary["by_scale"]["4.0"]["first_loss"] == 2.0
    assert summary["by_scale"]["4.0"]["last_loss"] == 1.5
    assert summary["by_scale"]["4.0"]["max_forward_update_l2"] == 0.5


def _stage(name, fixed_mse, teacher_mse):
    return {
        "stage": name,
        "seconds": 0.1,
        "metrics_vs_fixed": {"mse": fixed_mse, "mae": fixed_mse, "ncc": 1.0 - fixed_mse},
        "metrics_vs_teacher": {"mse": teacher_mse, "mae": teacher_mse, "ncc": 1.0 - teacher_mse},
    }
