# ANTs Parity Stage-Gated Report - 2026-06-03

Purpose: record the L395 rigid-then-affine parity gate that produced an accepted reusable FireANTs rigid cache and a clear Affine outcome from the shared rigid start.

## Run Root

```text
/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_stage_gated_l395_20260603_104153
```

Aggregate artifacts:

- `stage_gated_summary.json`
- `stage_gated_summary.csv`

Accepted rigid cache:

```text
/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_stage_gated_l395_20260603_104153/rigid_cache/rigid_lr005
```

Cache contents:

- `rigid_0GenericAffine.mat`
- `rigid_config.json`
- `rigid_matrix.pt`
- `rigid_moving_warped.nii.gz`
- `rigid_stage.json`

The FireANTs calibration harness now also writes command provenance into `metrics.json`, and rigid cache writes include the readable `rigid_0GenericAffine.mat` transform.

## Inputs

- Fixed: `/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/2p_anatomy/L395_f11_anatomy_2P_GCaMP.nrrd`
- Moving: `/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/00_preprocessing/rbest/L395_f11_round2_channel1_GCaMP.nrrd`
- Teacher output: `/Volumes/dataDrive/dataProcessing/2p_processing/L395_f11/02_reg/01_rbest-2p/aligned/L395_f11_round2_GCaMP_in_2p.nrrd`

## Commands

FireANTs accepted rigid cache:

```bash
python -m fireants.scripts.ants_parity_calibration \
  --output-dir /Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_stage_gated_l395_20260603_104153/fireants_rigid_lr005 \
  --rigid-cache-dir /Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_stage_gated_l395_20260603_104153/rigid_cache/rigid_lr005 \
  --stop-after-rigid \
  --device cpu \
  --torch-threads 4 \
  --warped-extension .nii.gz \
  --rigid-lr 0.005 \
  --no-include-syn \
  --skip-default-payloads
```

ANTs rigid-only used the documented teacher profile's Rigid stage with `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=4` and `OMP_NUM_THREADS=4`.

ANTs affine-only was initialized from the accepted FireANTs rigid transform:

```text
/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_stage_gated_l395_20260603_104153/rigid_cache/rigid_lr005/rigid_0GenericAffine.mat
```

FireANTs affine was run from the same rigid cache in two modes:

- default ANTs-like Affine schedule: Adam, LR `0.1`, iterations `200,200,200,0`, center-on.
- bounded diagnostic profile: SGD, LR `0.0015`, iterations `50,50,0,0`, center-on.

## Metrics

All warped outputs matched fixed-image geometry and were scored with the calibration harness fixed/teacher metric functions.

| Candidate | Fixed MSE | Fixed MAE | Fixed NCC | Teacher MSE | Teacher MAE | Teacher NCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FireANTs rigid `lr005` | 0.068269 | 0.168406 | 0.199869 | 0.016161 | 0.033724 | 0.760825 |
| ANTs rigid-only | 0.068207 | 0.168506 | 0.195663 | 0.015440 | 0.031636 | 0.769482 |
| ANTs affine from FireANTs rigid | 0.068142 | 0.168635 | 0.199007 | 0.014913 | 0.031050 | 0.778633 |
| FireANTs default affine from cache | 0.084579 | 0.199566 | 0.260552 | 0.108285 | 0.208358 | 0.229657 |
| FireANTs SGD `0.0015` bounded affine from cache | 0.068292 | 0.168481 | 0.201065 | 0.016091 | 0.033652 | 0.762758 |

Transform diagnostics:

- FireANTs cached `.mat` vs cached tensor: Frobenius `0.0`, max abs `0.0`.
- ANTs rigid vs FireANTs rigid: Frobenius `14.798801`, max abs `9.272797`.
- ANTs affine-from-FireANTs-rigid vs FireANTs rigid start: Frobenius `10.901916`, max abs `9.913239`.
- FireANTs default affine initial vs cache rigid: Frobenius `0.0000216`, max abs `0.0000153`.
- FireANTs bounded SGD affine initial vs cache rigid: Frobenius `0.0000216`, max abs `0.0000153`.
- FireANTs default affine final vs ANTs affine: Frobenius `132.104401`, max abs `116.270180`.
- FireANTs bounded SGD affine final vs ANTs affine: Frobenius `8.800853`, max abs `8.469543`.

## Decisions

Rigid decision: accepted for reuse. FireANTs rigid `lr005` improves from the initial fixed and teacher metrics, lands in the same useful basin as ANTs rigid-only, writes fixed-space geometry, and now has a reusable cache with transform, tensor, warped image, metrics, preprocessing config, metadata, and command provenance.

Affine decision: not accepted as ANTs parity. ANTs can improve slightly from the accepted FireANTs rigid start, but FireANTs default affine diverges badly from the same starting matrix. The bounded low-LR SGD profile is stable but mostly preserves the rigid result rather than discovering the ANTs affine update.

## Next Action

Do not broaden SyN. The smallest current mismatch is in Affine discovery from the shared rigid start, with priority on parameter update convention, around-center/center convention, composition order, and MI sampling/gradient behavior. The shared-start evidence makes transform readability/application less likely than optimizer/update semantics as the next bug surface.
