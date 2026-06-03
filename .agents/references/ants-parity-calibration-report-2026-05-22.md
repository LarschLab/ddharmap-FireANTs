# ANTs Parity Calibration Report - 2026-05-22

Purpose: summarize the L395 ANTs-teacher calibration evidence collected so far, including the short no-SyN probes, affine diagnostics, the first small overnight grid, the full 7-hour two-worker campaign, and the targeted cached-rigid Affine/SyN diagnostic campaign.

## Scope

- Dataset target: L395 calibration pair under the ANTs parity harness.
- Teacher: ANTs output used as the registration-quality reference.
- Device focus: CPU for reliable long runs. MPS was tested but full SyN exceeded available MPS memory.
- Primary metrics: fixed-space MAE/MSE/NCC and teacher-space MAE/MSE/NCC. Lower MAE/MSE is better; higher NCC is better.

Update: the newer stage-gated rigid/affine checkpoint is summarized in `.agents/references/ants-parity-stage-gated-report-2026-06-03.md`. That run accepts the FireANTs `rigid_lr005` cache for reuse and confirms Affine remains the first non-accepted stage from a shared rigid start.

## Harness and Validation

The calibration harness was extended with:

- `--warped-extension`, with `.nii.gz` used for meaningful geometry checks.
- `--rigid-optimizer {Adam,SGD}` and `--affine-optimizer {Adam,SGD}`.
- `--rigid-around-center/--no-rigid-around-center` and `--affine-around-center/--no-affine-around-center`.
- `--affine-init {rigid,identity,cof,teacher}`.
- A two-worker time-budgeted campaign runner that completes the Affine queue before launching bounded SyN probes.
- `--rigid-cache-dir` and `--stop-after-rigid`, allowing targeted campaigns to prewarm Rigid once per seed and reuse it across Affine candidates.
- Affine matrix diagnostics and SyN warp/loss diagnostics in `metrics.json`.
- A `targeted-affine-v2` campaign profile that runs a narrow non-teacher Affine grid, teacher anchors, top full-schedule follow-ups, and limited SyN diagnostics.

Validation performed:

- `python -m py_compile fireants/scripts/ants_parity_calibration.py fireants/scripts/ants_parity_overnight.py`
- Initial focused tests: `python -m pytest -q tests/test_ants_parity_calibration.py tests/test_gui_runner.py` -> 30 passed.
- Post-campaign harness tests: `python -m pytest -q tests/test_ants_parity_calibration.py tests/test_gui_runner.py` -> 37 passed, 16 warnings.
- Cached-rigid targeted profile tests: `python -m py_compile fireants/scripts/ants_parity_calibration.py fireants/scripts/ants_parity_overnight.py tests/test_ants_parity_calibration.py`; `python -m pytest -q tests/test_ants_parity_calibration.py tests/test_gui_runner.py` -> 41 passed, 16 warnings.

## Run Summary

### Full MPS and CPU SyN probes

- MPS full run:
  `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_calibration_l395_full_mps_20260521_145909`
- Result: failed during SyN scale 2 with MPS out-of-memory. Reported allocations were about 11.28 GB MPS plus 18.92 GB other allocations against a 30.19 GB allowed ceiling.
- CPU full run:
  `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_calibration_l395_full_cpu_20260521_150625`
- Result: stopped at SyN scale 1 because the first full-resolution iteration took about 21.6 minutes, projecting roughly 3.25 hours for that final 10-iteration scale alone. No final full-SyN metrics were collected from this run.

Conclusion: full SyN is too expensive as an exploratory gate until the global-stage behavior is understood. MPS should not be used for this campaign shape.

### Canonical CPU no-SyN run

Path:
`/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_calibration_l395_no_syn_cpu_20260521_160047`

Strict gate status:

- Initial: pass.
- Rigid: pass.
- Rigid + Affine: fail.

Metrics:

| Stage | Seconds | Fixed MAE | Fixed MSE | Fixed NCC | Teacher MAE | Teacher MSE | Teacher NCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | - | 0.246616 | 0.110354 | 0.095467 | 0.288993 | 0.145650 | 0.091830 |
| Rigid | 197.2 | 0.162914 | 0.065507 | 0.239508 | 0.064229 | 0.036434 | 0.458471 |
| Rigid + Affine | 97.5 | 0.192450 | 0.081549 | 0.274043 | 0.180096 | 0.096427 | 0.279123 |

Conclusion: Rigid helps substantially. The default Affine stage regresses against both fixed and teacher metrics.

### Targeted global follow-ups

Paths:

- Lower global LR:
  `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_calibration_l395_global_lr005_cpu_20260521_160757`
- MI 64 bins:
  `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_calibration_l395_global_mi64_cpu_20260521_160757`
- Histogram matching disabled:
  `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_calibration_l395_global_nohist_cpu_20260521_160757`

Rigid + Affine results:

| Candidate | Fixed MSE | Teacher MSE | Teacher NCC | Strict gate |
| --- | ---: | ---: | ---: | --- |
| Lower global LR | 0.084160 | 0.107464 | 0.233484 | fail |
| MI 64 bins | 0.098789 | 0.131217 | 0.168832 | fail |
| No histogram matching | 0.094142 | 0.126447 | 0.215385 | fail |

Conclusion: these small global tuning changes did not rescue Affine. The failure looked structural rather than a simple learning-rate, MI-bin, or histogram-matching setting.

### Affine transform inspection

Path:
`/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_affine_inspect_20260521_164755/affine_inspection.json`

Key metrics:

| Transform applied | Fixed MSE | Fixed NCC | Teacher MSE | Teacher NCC |
| --- | ---: | ---: | ---: | ---: |
| ANTs teacher affine as read | 0.067570 | 0.220497 | 0.011182 | 0.839377 |
| ANTs teacher affine inverse | 0.064531 | 0.000000 | 0.038785 | 0.000000 |
| FireANTs affine as read | 0.082019 | 0.272210 | 0.096723 | 0.276980 |
| FireANTs affine inverse | 0.069997 | -0.045798 | 0.044801 | -0.025222 |

Conclusion: the ANTs affine, as converted into FireANTs tensor form, lands close to the teacher. The FireANTs affine output reproduces the failing canonical behavior. This suggests the application/conversion path can represent the teacher transform, while FireANTs' Affine optimization or initialization path is the main suspect.

### First small overnight affine grid

Path:
`/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_overnight_affine_grid_20260521_164922/comparison.csv`

- Rows: 8.
- Strict passes: 0.
- Caveat: this pass used `.tif`, so geometry checks falsely failed. The metrics are still useful, but the geometry gate is not.

Best candidates by teacher MSE:

| Candidate | Teacher MSE | Teacher MAE | Teacher NCC | Fixed MSE | Delta teacher MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rigid_only_affine_zero` | 0.036434 | 0.064229 | 0.458471 | 0.065507 | 0.000000 |
| `affine_lr_002` | 0.083650 | 0.149130 | 0.269608 | 0.079078 | 0.047216 |
| `affine_lr_0005` | 0.089393 | 0.164303 | 0.244193 | 0.081020 | 0.052959 |
| `affine_lr_001` | 0.094248 | - | - | - | 0.057814 |

Conclusion: in this early grid, doing no Affine optimization beat the tested Affine updates. This reinforced that the Affine stage was degrading a good Rigid result.

### Full 7-hour two-worker campaign

Path:
`/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_campaign_20260521_222022/comparison.csv`

Campaign configuration:

- Device: CPU.
- Workers: 2.
- Time budget: 7 hours.
- Warped output extension: `.nii.gz`.
- Rows completed: 210.
- Affine candidates: 208.
- SyN candidates: 2.
- Strict passes: 9.
- Process status: finished cleanly.

Best Affine candidates by teacher MSE:

| Candidate | Teacher MSE | Teacher MAE | Teacher NCC | Fixed MSE | Delta teacher MSE | Strict gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `affine_rigid_lr010_init_teacher_center_on_sgd_lr0p005_bounded` | 0.010232 | 0.025640 | 0.854977 | 0.067118 | -0.026202 | false |
| `affine_rigid_lr005_init_teacher_center_on_sgd_lr0p005_bounded` | 0.010232 | 0.025640 | 0.854977 | 0.067118 | -0.004293 | false |
| `affine_rigid_lr010_init_teacher_center_on_sgd_lr0p001_bounded` | 0.010613 | 0.025746 | 0.847905 | 0.067300 | -0.025821 | false |
| `affine_rigid_lr010_init_teacher_center_on_zero` | 0.010830 | 0.025914 | 0.844380 | 0.067375 | -0.025604 | false |
| `affine_rigid_lr005_init_teacher_center_on_zero` | 0.010830 | 0.025914 | 0.844380 | 0.067375 | -0.003695 | false |

Strict-gate passing teacher-init examples:

| Candidate | Teacher MSE | Teacher MAE | Teacher NCC | Fixed MSE | Delta teacher MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `affine_rigid_lr005_init_teacher_center_off_sgd_lr0p001_bounded` | 0.010988 | 0.026470 | 0.842778 | 0.067186 | -0.003537 |
| `affine_rigid_lr005_init_teacher_center_off_sgd_lr0p005_bounded` | 0.011203 | 0.026971 | 0.841302 | 0.067078 | -0.003321 |
| `affine_rigid_lr005_init_teacher_center_off_sgd_lr0p005_full` | 0.013449 | 0.030939 | 0.817032 | 0.066778 | -0.001075 |

Bounded SyN probes launched from the best Affine seed:

| Candidate | SyN seconds | SyN teacher MSE | SyN teacher NCC | Delta teacher MSE | Strict gate |
| --- | ---: | ---: | ---: | ---: | --- |
| `affine_rigid_lr010_init_teacher_center_on_sgd_lr0p005_bounded_syn_no_full_res` | 1313.3 | 0.010232 | 0.854977 | -0.000000116 | false |
| `affine_rigid_lr010_init_teacher_center_on_sgd_lr0p005_bounded_syn_short_full_res` | 2141.6 | 0.010232 | 0.854977 | -0.000000025 | false |

Conclusion: the campaign found strong teacher-initialized Affine profiles, especially teacher init + SGD + low learning rate. However, the best teacher-MSE profiles slightly worsened fixed MSE enough to fail the strict gate, while several center-off low-LR teacher-init variants passed. The two SyN probes were effectively no-ops by metrics and need separate diagnosis before more SyN sweep time is useful.

### Targeted cached-rigid Affine/SyN campaign

Path:
`/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_targeted_affine_v2_20260522_063052/comparison.csv`

Campaign configuration:

- Device: CPU.
- Workers: 2.
- Warped output extension: `.nii.gz`.
- Rigid cache candidates: 2.
- Affine candidates completed: 116.
- SyN diagnostics completed: 4.
- Rows completed: 122.
- Strict passes: 10 total; 4 Affine strict passes; 2 non-teacher Affine strict passes.
- Process status: finished cleanly.
- Runtime accounting from completed rows: Rigid cache about 0.09 worker-hours; Affine about 2.13 worker-hours with mean 1.10 minutes per candidate; SyN diagnostics about 2.70 worker-hours with mean 40.47 minutes per candidate.

Best strict-gate non-teacher Affine candidates:

| Candidate | Teacher MSE | Fixed MSE | Delta teacher MSE | Final-vs-teacher Frobenius | Final-vs-initial Frobenius |
| --- | ---: | ---: | ---: | ---: | ---: |
| `affine_rigid_lr005_init_rigid_center_on_sgd_lr0p001_bounded` | 0.014387 | 0.067733 | -0.000138 | 42.300354 | 1.824965 |
| `affine_rigid_lr005_init_rigid_center_on_sgd_lr0p0005_bounded` | 0.014441 | 0.067756 | -0.000084 | 43.029831 | 0.933611 |

Best non-teacher Affine candidates by teacher MSE, regardless of strict gate:

| Candidate | Strict gate | Teacher MSE | Fixed MSE | Delta teacher MSE | Final-vs-teacher Frobenius | Final-vs-initial Frobenius |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `affine_rigid_lr005_init_rigid_center_off_sgd_lr0p002_full_followup` | false | 0.013029 | 0.067679 | -0.001496 | 43.691605 | 0.070422 |
| `affine_rigid_lr005_init_rigid_center_off_adam_lr0p001_bounded` | false | 0.013183 | 0.067519 | -0.001341 | 43.628227 | 0.135300 |
| `affine_rigid_lr005_init_rigid_center_off_sgd_lr0p005_full_followup` | false | 0.013377 | 0.067476 | -0.001147 | 43.691616 | 0.138291 |
| `affine_rigid_lr005_init_rigid_center_off_sgd_lr0p001_full_followup` | false | 0.013763 | 0.067761 | -0.000761 | 43.691635 | 0.038125 |

Best teacher-anchor candidates:

| Candidate | Strict gate | Teacher MSE | Fixed MSE | Delta teacher MSE | Final-vs-teacher Frobenius |
| --- | --- | ---: | ---: | ---: | ---: |
| `affine_rigid_lr005_init_teacher_center_off_sgd_lr0p001_bounded_anchor` | true | 0.010988 | 0.067186 | -0.003537 | 0.011947 |
| `affine_rigid_lr005_init_teacher_center_off_sgd_lr0p005_bounded_anchor` | true | 0.011203 | 0.067078 | -0.003321 | 0.036051 |
| `affine_rigid_lr010_init_teacher_center_on_sgd_lr0p005_bounded_anchor` | false | 0.010232 | 0.067118 | -0.026202 | 4.594597 |
| `affine_rigid_lr005_init_teacher_center_on_sgd_lr0p005_bounded_anchor` | false | 0.010232 | 0.067118 | -0.004293 | 4.594597 |

SyN diagnostics:

| Candidate | Strict gate | SyN teacher MSE | Delta teacher MSE | Composed warp L2 | Elapsed minutes |
| --- | --- | ---: | ---: | ---: | ---: |
| `affine_rigid_lr005_init_rigid_center_on_sgd_lr0p001_bounded_syn_no_full_res` | true | 0.014387 | 0.000000150 | 0.001953 | 37.264450 |
| `affine_rigid_lr005_init_rigid_center_on_sgd_lr0p001_bounded_syn_short_full_res` | true | 0.014387 | 0.000000164 | 0.002137 | 48.227114 |
| `affine_rigid_lr005_init_teacher_center_off_sgd_lr0p001_bounded_anchor_syn_no_full_res` | true | 0.010988 | 0.000000015 | 0.002018 | 33.562274 |
| `affine_rigid_lr005_init_teacher_center_off_sgd_lr0p001_bounded_anchor_syn_short_full_res` | true | 0.010988 | 0.000000014 | 0.002365 | 42.808715 |

Conclusion: cached Rigid reuse worked and reduced Affine candidate runtime to roughly 1.1 minutes on average. The targeted grid found two strict-gate non-teacher Affine passes, both from the `rigid_lr005` seed, rigid initialization, center-on, SGD, and very low LR. The best non-teacher teacher-MSE profiles were center-off and slightly stronger by teacher MSE, but failed the strict trend gate. Teacher anchors remain much closer to the ANTs teacher than discovered non-teacher Affine, so FireANTs can preserve the teacher transform but still does not reliably discover it. The SyN diagnostics confirm the earlier no-op finding: warp L2 is about 0.002 and metric deltas are numerical noise.

### Targeted Affine v3 6-hour execution campaign

Path:
`/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_targeted_affine_v3_20260522_110532/comparison.csv`

Campaign configuration:

- Device: CPU.
- Workers: 2.
- Warped output extension: `.nii.gz`.
- Rows completed: 416.
- Affine rows: 408, including 72 full follow-up rows.
- SyN diagnostics completed: 6.
- Strict passes: 18 Affine strict passes.
- Caveat: this run started before v3 full-followup output names were fixed, so bounded and medium full follow-ups can appear as duplicate rows. The code was fixed after the run for future resume/new campaigns.

Best strict-gate non-teacher Affine candidate:

| Candidate | Teacher MSE | Fixed MSE | Delta teacher MSE | Delta fixed MSE |
| --- | ---: | ---: | ---: | ---: |
| `affine_rigid_lr005_init_rigid_center_on_sgd_lr0p0015_bounded` | 0.014345923 | 0.067756504 | -0.000178760 | -0.000057630 |

Best non-teacher Affine candidates by teacher MSE:

| Candidate | Strict gate | Teacher MSE | Fixed MSE | Delta teacher MSE | Delta fixed MSE |
| --- | --- | ---: | ---: | ---: | ---: |
| `affine_rigid_lr005_init_rigid_center_off_adam_lr0p0002_medium` | false | 0.012713641 | 0.067675367 | -0.001811042 | -0.000138767 |
| `affine_rigid_lr005_init_rigid_center_off_sgd_lr0p003_full_followup` | false | 0.012879070 | 0.067526460 | -0.001645613 | -0.000287674 |
| `affine_rigid_lr005_init_rigid_center_off_sgd_lr0p005_medium` | false | 0.013007048 | 0.067668289 | -0.001517636 | -0.000145845 |

Best teacher anchors remain substantially better:

| Candidate | Strict gate | Teacher MSE | Fixed MSE |
| --- | --- | ---: | ---: |
| `affine_rigid_lr005_init_teacher_center_on_sgd_lr0p005_bounded_anchor` | false | 0.010232142 | 0.067117907 |
| `affine_rigid_lr005_init_teacher_center_off_sgd_lr0p001_bounded_anchor` | true | 0.010987598 | 0.067185774 |

SyN diagnostics:

| Seed | SyN teacher MSE delta | Composed warp L2 |
| --- | ---: | ---: |
| best strict non-teacher, no full-res | -0.000000040 | 0.001953 |
| best strict non-teacher, short full-res | -0.000000017 | 0.002131 |
| teacher anchor, no full-res | +0.000000015 | 0.002018 |
| teacher anchor, short full-res | +0.000000014 | 0.002365 |
| zero Affine baseline, no full-res | -0.000000011 | 0.001949 |
| zero Affine baseline, short full-res | -0.000000014 | 0.002130 |

Conclusion: v3 sharpened but did not resolve the Affine blocker. The best discovered teacher-MSE candidate improved over v2, but still failed the strict trend gate. The best strict non-teacher candidate improved only slightly over v2. Longer full Affine schedules did not rescue the strict-vs-teacher tradeoff. Six SyN diagnostics again showed numerical-noise metric changes and tiny warp magnitude, so SyN breadth should remain paused until its update scaling is inspected.

## Main Conclusions

1. Rigid is not the primary problem. The canonical Rigid stage improves teacher MSE from 0.145650 to 0.036434.

2. Default FireANTs Affine is the first clear failing stage. It degrades teacher MSE from 0.036434 after Rigid to 0.096427 after Rigid + Affine.

3. ANTs teacher affine conversion is credible. Applying the ANTs affine as read gives teacher MSE 0.011182 and NCC 0.839377, close to the best campaign results.

4. `affine-init teacher` is diagnostically powerful but not an independent FireANTs registration result. It uses the ANTs affine as the starting point, so it answers "can FireANTs represent and preserve this transform?" more than "can FireANTs discover it from scratch?"

5. The best teacher-initialized global profiles use teacher Affine initialization, SGD, low Affine learning rate, and bounded or zero Affine schedules. The best teacher MSE observed was about 0.010232.

6. The best discovered non-teacher Affine profiles are much better than the canonical default but still trail teacher initialization. After v3, the best strict-gate non-teacher candidate has teacher MSE 0.014346; the best non-teacher by teacher MSE has 0.012714 but fails the strict gate.

7. Center handling is now a sharper suspect. Teacher anchors that preserve the teacher affine are best with center-off, while the best strict non-teacher discovered profiles are center-on, and the best non-teacher teacher-MSE profiles are center-off but fail the fixed-space trend gate.

8. SyN did not materially improve either teacher-initialized or non-teacher Affine seeds. The targeted diagnostics show composed warp L2 around 0.002 and teacher-MSE deltas around 1e-8 to 1e-7, confirming SyN is effectively a no-op in this profile.

9. `.nii.gz` warped outputs are required for meaningful geometry gates. Earlier `.tif` runs can have false `geometry_matches_fixed=False`.

## Recommended Next Steps

1. Inspect the strict-gate non-teacher output `affine_rigid_lr005_init_rigid_center_on_sgd_lr0p001_bounded` against the best non-teacher teacher-MSE output `affine_rigid_lr005_init_rigid_center_off_sgd_lr0p002_full_followup` and the strict teacher anchor `affine_rigid_lr005_init_teacher_center_off_sgd_lr0p001_bounded_anchor`.

2. Investigate Affine owner semantics:
   - update parameterization,
   - around-center behavior,
   - center coordinate conventions,
   - composition order,
   - save/load transform semantics.

3. Use the ANTs teacher affine as a sanity target. FireANTs can start from and preserve that transform, so the remaining global-stage problem is discovery from Rigid/COF seeds rather than transform representation.

4. Do not expand SyN breadth until the update path is understood. The new diagnostics show effectively zero SyN motion in the tested profiles; next SyN work should inspect loss gradients/update scaling rather than launch another parameter grid.

5. Keep payloads disabled until a global profile passes the metric gate and is selected for real downstream output validation.

6. Continue using CPU with cached Rigid reuse for Affine calibration. Avoid MPS for full SyN on this machine unless the memory profile changes substantially.
