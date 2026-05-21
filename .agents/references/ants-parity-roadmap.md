# ANTs-Parity Roadmap

Purpose: guide agents toward robust FireANTs registrations by using a known-good ANTs registration as a teacher before optimizing for GPU speed.

Use this file when a task mentions ANTs parity, ANTs-like registration quality, zebrafish registration, confocal-to-2P alignment, robust GPU registration tuning, profile calibration, or quantitative comparison against prior ANTs outputs.

## Goal

Primary goal: reach quality parity with a known-good ANTs registration first, then recover FireANTs GPU speed.

GPU completion alone is not success. A candidate profile is promising only if it moves toward the ANTs teacher output without degrading fixed-space proxy metrics.

## Teacher Context

Use the ANTs repo as the registration-profile source of truth:

- `/Users/ddharmap/gitRepo/ANTs/ants_toRef.sh`
- `/Users/ddharmap/gitRepo/ANTs/.agents/references/zebrafish-registration-profile.md`

The teacher profile is Rigid -> Affine -> SyN with center-of-mass initialization, Rigid MI, Affine MI, SyN CC, winsorization, histogram matching, shrink factors, smoothing sigmas, and final output in fixed-image space.

## Baseline Case

First calibration target: L395_f11 round2 confocal GCaMP registered into 2P anatomy space.

Fixed image, target space:

```text
/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/2p_anatomy/L395_f11_anatomy_2P_GCaMP.nrrd
```

Moving input:

```text
/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/rbest/L395_f11_round2_channel1_GCaMP.nrrd
```

ANTs teacher output:

```text
/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/aligned/L395_f11_round2_GCaMP_in_2p.nrrd
```

ANTs transforms:

```text
/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/transMatrices/L395_f11_round2_GCaMP_to_2p_0GenericAffine.mat
/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/transMatrices/L395_f11_round2_GCaMP_to_2p_1Warp.nii.gz
/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/transMatrices/L395_f11_round2_GCaMP_to_2p_1InverseWarp.nii.gz
```

ANTs log:

```text
/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/logs/main.log
```

Important geometry:

- Fixed and teacher output: `750 x 750 x 216`, spacing `0.596402486, 0.596402486, 2.0`.
- Raw moving input: `922 x 922 x 40`, spacing `0.327963631, 0.327963631, 3.0`.
- Fixed/moving semantics are mandatory: 2P anatomy is fixed; confocal round2 GCaMP is moving.

## Agent Pipeline

1. Ingest the ANTs teacher command from the log/profile before tuning FireANTs parameters.
2. Treat the aligned ANTs GCaMP output as the teacher image for quantitative comparison, not as the FireANTs moving input.
3. Compare FireANTs incrementally: initial alignment, rigid only, rigid+affine, rigid+affine+deformable, then payload-channel application.
4. Tune global alignment before deformable alignment. Do not tune SyN or Greedy until rigid+affine no longer degrades quality.
5. Investigate semantic gaps before broad parameter search: histogram matching, smoothing sigmas, MI behavior, interpolation, coordinate conventions, and transform application.
6. After semantic gaps are understood, sweep candidate losses, learning rates, scales, iterations, smoothing, optimizer, and full-resolution inclusion.

## Payload Channels

Use payload channels as secondary validation after the GCaMP bridge registration is credible:

```text
/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/rbest/L395_f11_round2_channel2_sst1_2.nrrd
/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/rbest/L395_f11_round2_channel3_tac3b.nrrd
```

Existing ANTs-aligned payload outputs live under:

```text
/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/aligned/
```

## Quantitative Gates

Every candidate FireANTs profile must record:

- output geometry matches the fixed 2P anatomy
- warped image is finite and non-constant
- initial vs final NCC, MSE, and MAE against fixed anatomy
- FireANTs warped output vs ANTs teacher output similarity
- runtime, device, and memory or failure status
- transform files are written and readable

When labels, keypoints, or payload QA are available, add Dice, surface distance, landmark TRE, or payload-channel visual review. Do not replace the required gates with visual inspection alone.

## Handoff Rules

- Record meaningful completed workflow changes in `.agents/references/recent-changes-entrypoints.md` when they affect CLI, GUI, benchmark, or profile workflow behavior.
- Record unresolved calibration blockers in `.agents/references/remaining-work-entrypoints.md` or `.agents/references/remaining-work-core-registration.md`, depending on whether the blocker is orchestration/profile workflow or registration owner behavior.
- Preserve fixed/moving semantics and canonical output comparisons unless the task explicitly asks for a migration.
