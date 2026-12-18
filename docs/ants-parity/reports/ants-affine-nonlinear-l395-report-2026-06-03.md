# ANTs Affine Nonlinear L395 Report - 2026-06-03

Purpose: record the L395 nonlinear-after-ANTs-affine comparison and the resulting handoff decision.

## Scope

- Dataset target: L395_f11 round2 confocal GCaMP into 2P anatomy.
- Fixed image: `/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/2p_anatomy/L395_f11_anatomy_2P_GCaMP.nrrd`
- Moving image: `/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/rbest/L395_f11_round2_channel1_GCaMP.nrrd`
- Full ANTs teacher: `/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/aligned/L395_f11_round2_GCaMP_in_2p.nrrd`
- Initializer: existing ANTs affine `/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/transMatrices/L395_f11_round2_GCaMP_to_2p_0GenericAffine.mat`

This slice deliberately bypasses FireANTs rigid/affine. ANTs rigid+affine is the practical global initializer for L395; the question is whether FireANTs nonlinear registration adds quality-per-second after that initializer.

## Run Root

```text
/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_lowres_l395_20260603_174513
```

Primary artifacts:

- `summary.json`
- `comparison.csv`
- `ants_affine_baseline.nii.gz`
- `ants_affine_syn_12.nii.gz`
- `ants_affine_syn_12x8.nii.gz`
- `fireants_syn_compositive_12.nii.gz`
- `fireants_syn_compositive_12x8.nii.gz`
- `fireants_greedy_compositive_12.nii.gz`
- `fireants_greedy_compositive_12x8.nii.gz`

## Harness

New harness:

```bash
python -m fireants.scripts.ants_affine_nonlinear_lowres_l395 \
  --warped-extension .nii.gz \
  --torch-threads 4
```

The harness runs ANTs affine-only, ANTs affine + low-resolution SyN teachers, and FireANTs SyN/Greedy compositive candidates from the same ANTs affine init. It records wall time, output write time when available, finite/nonconstant/fixed-geometry checks, fixed-space metrics, full-teacher metrics, and FireANTs-vs-matching-low-res-ANTs-teacher metrics.

Schedules:

- `12`: SyN/Greedy shrink factor `12`, iterations `200`, smoothing `4vox`.
- `12x8`: shrink factors `12x8`, iterations `200x200`, smoothing `4x3vox`.

ANTs nonlinear settings:

- `SyN[0.25,6,0.1]`
- `CC[fixed,moving,1,4]`
- winsorization `0.05,0.95`
- histogram matching on
- `WelchWindowedSinc` output interpolation

FireANTs nonlinear settings:

- ANTs affine loaded through the calibration affine conversion helper and passed as `init_affine`.
- CC loss, kernel size `9`.
- compositive SyN/Greedy.
- smoothing sigmas matched by schedule where supported.
- optimizer `SGD`, learning rate `0.25`.
- moving input is the original confocal image, not a prewarped moving image.
- device selected by default device detection: MPS on this machine.
- fused ops were unavailable, so FireANTs used baseline implementations.

## Metrics

All outputs were finite, nonconstant, and matched fixed-image geometry.

Lower MSE is better; higher NCC is better.

| Candidate | Schedule | Time (s) | Fixed MSE | Fixed NCC | Full-teacher MSE | Full-teacher NCC | Low-res teacher MSE | Low-res teacher NCC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ANTs affine baseline | affine only | 3.36 | 0.067303 | 0.217829 | 0.011645 | 0.830652 | - | - |
| ANTs affine + SyN | 12 | 10.31 | 0.063008 | 0.278420 | 0.007515 | 0.891852 | - | - |
| ANTs affine + SyN | 12x8 | 32.12 | 0.062307 | 0.292423 | 0.006448 | 0.908300 | - | - |
| FireANTs SyN compositive | 12 | 34.64 | 0.067375 | 0.222000 | 0.010830 | 0.844380 | 0.010870 | 0.841983 |
| FireANTs SyN compositive | 12x8 | 64.15 | 0.067375 | 0.222000 | 0.010830 | 0.844380 | 0.011728 | 0.831775 |
| FireANTs Greedy compositive | 12 | 11.29 | 0.067375 | 0.222000 | 0.010830 | 0.844380 | 0.010870 | 0.841983 |
| FireANTs Greedy compositive | 12x8 | 25.07 | 0.067375 | 0.222000 | 0.010830 | 0.844380 | 0.011728 | 0.831775 |

## Interpretation

ANTs low-resolution SyN adds substantial quality after ANTs affine:

- ANTs affine-only full-teacher MSE/NCC: `0.011645 / 0.830652`.
- ANTs SyN `12`: `0.007515 / 0.891852` in `10.31s`.
- ANTs SyN `12x8`: `0.006448 / 0.908300` in `32.12s`.

FireANTs nonlinear does not add useful quality-per-second in this configuration:

- FireANTs SyN and Greedy outputs cluster near full-teacher MSE/NCC `0.010830 / 0.844380`.
- FireANTs `12x8` does not improve over FireANTs `12`.
- FireANTs SyN is slower than ANTs SyN at both low-resolution schedules while remaining much lower quality.
- FireANTs Greedy `12` has similar wall time to ANTs SyN `12`, but quality is close to the affine-preserving result.

The main result is not yet a proven mathematical local minimum. The measured evidence is stronger for an effective no-op/update-scale problem:

- FireANTs Greedy warp L2 is only about `9e-6`.
- FireANTs SyN post-write full-resolution diagnostics hit MPS memory, but the written output metrics match the Greedy no-op pattern.
- The near-identical FireANTs SyN/Greedy metrics suggest the nonlinear fields barely move from the ANTs affine initialization.

## Decision

For L395, use ANTs rigid+affine as the practical global initializer and ANTs low-resolution SyN as the current quality-per-second nonlinear baseline. Do not invest more time in FireANTs rigid/affine for this case. Do not run broad FireANTs nonlinear sweeps until the no-op/update-scale behavior is understood.

## Next Action

Diagnose FireANTs nonlinear update magnitude before sweeping parameters:

- record gradient/update norms on a tiny controlled deformable case and on a single L395 `12` one-iteration diagnostic;
- inspect CC loss scale, displacement units/normalization, compositive warp optimizer step size, and smoothing interaction;
- separate MPS diagnostic memory from optimizer behavior, possibly by running only a minimal CPU diagnostic;
- keep the saved ANTs `12` and `12x8` outputs as the matching low-resolution teachers for future FireANTs nonlinear tests.

## Validation

Validation performed:

```bash
python -m py_compile fireants/scripts/ants_affine_nonlinear_lowres_l395.py tests/test_ants_parity_calibration.py
python -m pytest -q tests/test_ants_parity_calibration.py
```

Result: `19 passed`.
