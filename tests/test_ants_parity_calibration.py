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
from fireants.scripts import ants_affine_nonlinear_lowres_l395 as lowres
from fireants.scripts import ants_affine_nonlinear_l395_medium_greedy_ambitious_campaign as ambitious_greedy
from fireants.scripts import ants_affine_nonlinear_l395_medium_greedy_campaign as medium_greedy
from fireants.scripts import ants_affine_nonlinear_l395_promotion_campaign as promotion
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


def test_greedy_update_diagnostics_present_on_tiny_data(tmp_path):
    fixed = tmp_path / "fixed.mha"
    moving = tmp_path / "moving.mha"
    _write_image(fixed)
    _write_image(moving, offset=1)
    fixed_batch = calibration.BatchedImages([calibration.Image.load_file(str(fixed), device="cpu")])
    moving_batch = calibration.BatchedImages([calibration.Image.load_file(str(moving), device="cpu")])

    reg = lowres.GreedyRegistration(
        scales=[1],
        iterations=[1],
        fixed_images=fixed_batch,
        moving_images=moving_batch,
        loss_type="mse",
        deformation_type="compositive",
        optimizer="SGD",
        optimizer_lr=0.1,
        smooth_warp_sigma=0.0,
        smooth_grad_sigma=0.0,
        blur=False,
        progress_bar=False,
        record_diagnostics=True,
    )

    reg.optimize()
    summary = lowres.summarize_greedy_update_diagnostics(reg.update_diagnostics)

    assert summary["count"] == 1
    scale_summary = summary["by_scale"]["1.0"]
    assert scale_summary["max_grad_l2"] > 0.0
    assert scale_summary["max_update_l2"] > 0.0
    assert scale_summary["last_warp_l2"] >= scale_summary["max_update_l2"]


def test_lowres_filters_iteration_override_and_teacher_reuse(tmp_path):
    teacher_root = tmp_path / "teachers"
    teacher_root.mkdir()
    teacher_12 = teacher_root / "ants_affine_syn_12.nii.gz"
    teacher_12.touch()
    args = Namespace(
        schedules="12",
        fireants_families="greedy",
        fireants_iterations_override="25",
        reuse_lowres_teachers_from=teacher_root,
        warped_extension=".nii.gz",
    )

    schedules = lowres.selected_schedules(args)
    families = lowres.selected_families(args)
    iterations = lowres.fireants_iterations_for_schedule(args, schedules[0])
    teachers = lowres.reused_lowres_teachers(args, schedules)

    assert [schedule.name for schedule in schedules] == ["12"]
    assert families == ["greedy"]
    assert iterations == [25]
    assert teachers == {"12": teacher_12}


def test_lowres_iteration_override_repeats_single_value_for_multiscale():
    args = Namespace(fireants_iterations_override="25")
    schedule = lowres.SCHEDULES["12x8"]

    assert lowres.fireants_iterations_for_schedule(args, schedule) == [25, 25]


def test_lowres_supports_medium_schedule_and_optional_missing_teacher(tmp_path):
    args = Namespace(
        schedules="12x8x4",
        fireants_iterations_override="25x25x10",
        reuse_lowres_teachers_from=tmp_path,
        warped_extension=".nii.gz",
        allow_missing_lowres_teachers=True,
    )
    schedule = lowres.selected_schedules(args)[0]

    assert schedule.scales == [12, 8, 4]
    assert schedule.smoothing_sigmas == [4, 3, 2]
    assert lowres.fireants_iterations_for_schedule(args, schedule) == [25, 25, 10]
    assert lowres.reused_lowres_teachers(args, [schedule]) == {}


def test_lowres_ants_registration_command_uses_affine_init(tmp_path):
    args = Namespace(
        ants_bin_dir=tmp_path,
        ants_affine=tmp_path / "affine.mat",
        fixed=tmp_path / "fixed.nrrd",
        moving=tmp_path / "moving.nrrd",
    )
    schedule = lowres.SCHEDULES["12x8"]

    cmd = lowres.ants_registration_command(args, schedule, tmp_path / "out_", tmp_path / "warped.nii.gz")

    assert cmd[0] == str(tmp_path / "antsRegistration")
    assert "--initial-moving-transform" in cmd
    assert cmd[cmd.index("--initial-moving-transform") + 1] == str(args.ants_affine)
    assert cmd[cmd.index("--transform") + 1] == "SyN[0.25,6,0.1]"
    assert cmd[cmd.index("--metric") + 1] == f"CC[{args.fixed},{args.moving},1,4]"
    assert cmd[cmd.index("--convergence") + 1] == "[200x200,1e-6,10]"
    assert cmd[cmd.index("--shrink-factors") + 1] == "12x8"
    assert cmd[cmd.index("--smoothing-sigmas") + 1] == "4x3vox"


def test_lowres_fill_tensor_metrics_records_all_teacher_metrics(tmp_path):
    fixed = tmp_path / "fixed.mha"
    _write_image(fixed)
    fixed_batch = calibration.BatchedImages([calibration.Image.load_file(str(fixed), device="cpu")])
    tensor = fixed_batch().detach().cpu()
    output = tmp_path / "candidate.mha"
    calibration.write_fixed_space_image(tensor, fixed_batch, output)
    row = lowres.base_row("candidate", "cpu", "12")

    lowres.fill_tensor_metrics(row, tensor, output, fixed_batch, tensor, tensor, tensor)

    assert row["finite"] is True
    assert row["non_constant"] is True
    assert row["geometry_matches_fixed"] is True
    assert row["mse_vs_fixed"] == pytest.approx(0.0)
    assert row["mse_vs_full_ants_teacher"] == pytest.approx(0.0)
    assert row["mse_vs_matching_lowres_ants_syn_teacher"] == pytest.approx(0.0)


def test_l395_promotion_campaign_candidate_grid_shape():
    candidates = promotion.build_candidates()
    core = [candidate for candidate in candidates if candidate.group == "core"]
    refinement = [candidate for candidate in candidates if candidate.group == "refinement"]

    assert len(candidates) == 343
    assert len(core) == 91
    assert len(refinement) == 252
    assert any(
        candidate.profile == "lowres_best"
        and candidate.family == "greedy"
        and candidate.schedule == "12"
        and candidate.iterations == "200"
        and candidate.lr == 1.0
        and candidate.compose_n == 1
        for candidate in candidates
    )
    assert any(candidate.family == "syn" and candidate.schedule == "12x8" and candidate.iterations == "25x25" for candidate in candidates)


def test_l395_promotion_campaign_command_uses_handoff_flags(tmp_path):
    candidate = promotion.make_candidate("core", "full_best", "syn", "12x8", "25x25", 0.1, 2)
    args = Namespace(
        python="python",
        reuse_lowres_teachers_from=tmp_path / "teachers",
        torch_threads=4,
        warped_extension=".nii.gz",
        device=None,
    )

    cmd = promotion.candidate_command(args, candidate, tmp_path / "candidate")

    assert cmd[:3] == ["python", "-m", "fireants.scripts.ants_affine_nonlinear_lowres_l395"]
    assert "--skip-ants-registration" in cmd
    assert cmd[cmd.index("--schedules") + 1] == "12x8"
    assert cmd[cmd.index("--fireants-families") + 1] == "syn"
    assert cmd[cmd.index("--fireants-iterations-override") + 1] == "25x25"
    assert cmd[cmd.index("--fireants-lr") + 1] == "0.1"
    assert cmd[cmd.index("--fireants-compose-n") + 1] == "2"
    assert "--fireants-scaledown" in cmd
    assert cmd[cmd.index("--fireants-smooth-warp-sigma") + 1] == "0"
    assert cmd[cmd.index("--fireants-smooth-grad-sigma") + 1] == "0"


def test_l395_promotion_campaign_ranks_existing_candidate(tmp_path):
    candidate = promotion.make_candidate("core", "lowres_best", "greedy", "12", "50", 1.0, 1)
    candidate_dir = tmp_path / candidate.name
    candidate_dir.mkdir()
    comparison = candidate_dir / "comparison.csv"
    diagnostics = {
        "updates": {
            "count": 1,
            "by_scale": {
                "12.0": {
                    "max_update_l2": 0.5,
                }
            },
        }
    }
    with comparison.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(lowres.base_row("", "", "").keys()))
        writer.writeheader()
        row = lowres.base_row("fireants_greedy_compositive", "cpu", "12")
        row.update(
            {
                "status": "complete",
                "finite": "True",
                "non_constant": "True",
                "geometry_matches_fixed": "True",
                "mse_vs_fixed": "0.064",
                "mse_vs_full_ants_teacher": "0.0092",
                "mse_vs_matching_lowres_ants_syn_teacher": "0.0087",
                "diagnostics_json": json.dumps(diagnostics),
            }
        )
        writer.writerow(row)
    args = Namespace(
        output_root=tmp_path,
        reuse_lowres_teachers_from=tmp_path / "teachers",
        torch_threads=4,
        warped_extension=".nii.gz",
        python="python",
        device=None,
        limit=1,
    )

    row = promotion.run_or_load_candidate(args, tmp_path, candidate)
    promotion.write_aggregates(tmp_path, args, [candidate], [row], elapsed_seconds=1.0, final=True)
    summary = json.loads((tmp_path / "campaign_summary.json").read_text())

    assert row["campaign_status"] == "skipped_existing"
    assert row["update_l2"] == pytest.approx(0.5)
    assert row["promising"] is True
    assert (tmp_path / "campaign_ranking_lowres.csv").exists()
    assert summary["accepted"] is True
    assert summary["best_lowres"]["name"] == candidate.name


def test_l395_medium_greedy_campaign_grid_and_command(tmp_path):
    candidates = medium_greedy.build_candidates()
    medium = [candidate for candidate in candidates if candidate.schedule == "12x8x4"]

    assert len(candidates) == 20
    assert len(medium) == 10
    assert all(candidate.profile != "" for candidate in candidates)
    assert any(
        candidate.profile == "full_best"
        and candidate.schedule == "12x8x4"
        and candidate.iterations == "25x25x10"
        and candidate.lr == 0.2
        and candidate.compose_n == 1
        for candidate in candidates
    )

    args = Namespace(
        python="python",
        reuse_lowres_teachers_from=tmp_path / "teachers",
        torch_threads=4,
        warped_extension=".nii.gz",
        device=None,
    )
    cmd = medium_greedy.candidate_command(args, medium[0], tmp_path / "candidate")

    assert cmd[:3] == ["python", "-m", "fireants.scripts.ants_affine_nonlinear_lowres_l395"]
    assert "--allow-missing-lowres-teachers" in cmd
    assert cmd[cmd.index("--fireants-families") + 1] == "greedy"
    assert cmd[cmd.index("--fireants-smooth-warp-sigma") + 1] == "0"
    assert cmd[cmd.index("--fireants-smooth-grad-sigma") + 1] == "0"


def test_l395_ambitious_medium_greedy_campaign_grid_shape():
    candidates = ambitious_greedy.build_candidates()
    unique_settings = {(candidate.schedule, candidate.iterations, candidate.lr, candidate.compose_n) for candidate in candidates}
    groups = {candidate.group for candidate in candidates}

    assert len(candidates) == 92
    assert len(unique_settings) == len(candidates)
    assert groups == {
        "full_surface",
        "depth_sweep",
        "fixed_conservative",
        "lowres_carryover",
        "baseline_12x8",
        "baseline_12",
    }
    assert sum(candidate.schedule == "12x8x4" for candidate in candidates) == 78
    assert any(
        candidate.group == "depth_sweep"
        and candidate.schedule == "12x8x4"
        and candidate.iterations == "50x50x50"
        and candidate.lr == 0.075
        and candidate.compose_n == 3
        for candidate in candidates
    )
    assert any(
        candidate.group == "baseline_12x8"
        and candidate.iterations == "100x100"
        and candidate.lr == 0.75
        and candidate.compose_n == 1
        for candidate in candidates
    )


def _stage(name, fixed_mse, teacher_mse):
    return {
        "stage": name,
        "seconds": 0.1,
        "metrics_vs_fixed": {"mse": fixed_mse, "mae": fixed_mse, "ncc": 1.0 - fixed_mse},
        "metrics_vs_teacher": {"mse": teacher_mse, "mae": teacher_mse, "ncc": 1.0 - teacher_mse},
    }
