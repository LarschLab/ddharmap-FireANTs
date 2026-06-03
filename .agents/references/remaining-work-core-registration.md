# Remaining Work: Core Registration

Purpose: track unresolved actionable core registration work.

## Template

```
## YYYY-MM-DD - short label

- Status:
- What remains broken:
- Remaining in-slice work:
- Next likely breakpoint:
- Blocking context:
- Validation or rerun needed:
```

## Open items

## 2026-06-03 - L395 rigid-affine practical pipeline decision

- Status: Practical timing/quality comparison now favors ANTs for the rigid+affine section. The clean `ANTs rigid -> ANTs Affine` run scored MSE/NCC versus the ANTs reference `0.011108/0.840582` in about `70.5s` total. The best FireANTs-containing hybrid, `ANTs rigid -> FireANTs MPS Affine`, scored `0.012977/0.815558` in about `44.9s`; it is faster but sacrifices measurable quality. FireANTs MPS rigid with the accepted profile reproduced CPU quality but still trailed ANTs rigid on speed and ANTs-reference similarity.
- What remains broken: FireANTs rigid/affine is not a compelling practical replacement for ANTs rigid/affine on L395. FireANTs Affine can discover useful transforms, and MPS can accelerate the accepted profile, but the quality/speed tradeoff does not justify switching the GUI or production rigid+affine section away from ANTs for this case.
- Remaining in-slice work: Treat FireANTs Affine owner diagnostics as research/semantic cleanup rather than a pipeline blocker. Do not spend more calibration cycles trying to make FireANTs rigid+affine win for L395 unless a new constraint appears, such as batch throughput where the quality loss is accepted or a GPU/fused-op path changes the runtime profile.
- Next likely breakpoint: If the pipeline needs practical registration now, wire or preserve ANTs rigid+affine as the recommended global-stage path, then evaluate downstream payload/SyN behavior from that global transform. Revisit FireANTs rigid/affine only after a new owner-layer semantic fix, fused-op acceleration, or a different dataset changes the tradeoff.
- Blocking context: The comparison deliberately used transform initialization rather than inter-stage warped images for Affine inputs. SyN was not broadened. Existing ANTs binaries are under `/Users/ddharmap/ANTs/antsInstallExample/install/bin`.
- Validation or rerun needed: Use run artifacts under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_ants_rigid_ants_affine_20260603_codex`, `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_ants_rigid_mps_affine_lr0005_20260603_codex`, `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_rigid_mps_lr005_20260603_codex`, and `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_timing_oversight_20260603_codex` for handoff. Rerun only if ANTs version, input preprocessing, or FireANTs owner semantics change.

## 2026-06-03 - Affine acceptance follow-up after cached-rigid discovery

- Status: A focused cached-rigid discovery pass found an accepted L395 FireANTs Affine profile without SyN: `Adam`, LR `0.0005`, center-off, MI regular sampling `0.25`, bins `32`, scalar scales `[12,8,4,2]`, iterations `[200,200,200,0]`, smoothing sigmas `[4,3,2,1]`, from accepted `rigid_lr005`.
- What remains broken: Affine update semantics are not fully explained. Center-off low-LR candidates are clearly stronger than center-on from the shared rigid start, but the best 25-step candidate (`Adam` LR `0.001`, full MI) drifted on the full schedule. The accepted full profile improves over rigid and nearly matches the ANTs affine-from-rigid teacher MSE, but it still trails the ANTs affine-from-rigid MSE `0.014913` by a small margin (`0.015055`).
- Remaining in-slice work: Convert the accepted profile into the calibration/overnight profile path only after deciding whether center-off should become a named Affine parity mode or remain an experimental override. Investigate why full schedule loss can continue while teacher metrics drift for higher center-off LR, and whether a stage stop/trust region should promote the 25-step basin without over-optimizing.
- Next likely breakpoint: Run one narrow follow-up around `center_off + Adam + regular 0.25` with LR bracket `0.0003,0.0005,0.0007`, possibly 25/50/100/200 first-level stops or public-step/teacherless trend gates. Keep SyN disabled until this global profile is wired and accepted in the standard harness path.
- Blocking context: FireANTs registration currently uses scalar multi-resolution scales, so ANTs anisotropic shrink factors remain documented but not implemented in this pass. The discovery run documented this explicitly in `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_affine_discovery_20260603_codex/summary.json`.
- Validation or rerun needed: Re-run `python -m fireants.scripts.ants_parity_affine_discovery --promote-limit 3 --device cpu --torch-threads 4` only if owner semantics change. For a standard calibration confirmation, run `ants_parity_calibration` from the accepted rigid cache with `--affine-optimizer Adam --affine-lr 0.0005 --no-affine-around-center --mi-sampling-strategy regular --mi-sampling-fraction 0.25 --no-include-syn`.

## 2026-06-03 - Affine shared-start semantics after accepted rigid cache

- Status: L395 stage-gated parity completed through Rigid and Affine from a shared accepted rigid start. FireANTs `rigid_lr005` is accepted for reuse and cached under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_stage_gated_l395_20260603_104153/rigid_cache/rigid_lr005`. A follow-up owner-layer pass fixed Affine tensor-init mutation and isolated the next mismatch to update scaling/convention around center.
- What remains broken: Affine parity is still not accepted. From the same FireANTs rigid start, ANTs affine improves teacher MSE from FireANTs rigid `0.016161` to `0.014913`, while FireANTs default Affine degrades to teacher MSE `0.108285`. FireANTs bounded SGD LR `0.0015` remains stable at teacher MSE `0.016091` but mostly preserves the rigid result. A narrow first-level `SGD` LR `0.1` cached-rigid rerun improves fixed MSE/NCC (`0.067278` / `0.247992`) but worsens teacher MSE to `0.024887`.
- Remaining in-slice work: Continue Affine owner update diagnostics: map ANTs Affine gradient-step semantics onto FireANTs parameters, especially around-center linear updates that induce large public translations. Also keep MI sampling/profile differences in view: ANTs used regular sampling `0.25` and anisotropic shrink factors `[12,12,4]`, `[8,8,2]`, `[4,4,1]`, `[2,2,1]`, while the current FireANTs default uses full MI sampling and scalar scales.
- Next likely breakpoint: Add a focused affine update diagnostic or owner option that bounds the public around-center step (or uses an ANTs-like gradient descent convention) and compare first-step/short-run deltas against ANTs affine-from-rigid. The first measured FireANTs `Adam` LR `0.1` step had public transform Frobenius `73.3`, much larger than the full ANTs affine delta Frobenius `10.9`; first `SGD` LR `0.1` was `2.24` but does not yet improve teacher similarity over rigid after 50 coarse iterations.
- Blocking context: SyN remains intentionally out of scope. The current evidence says global Affine discovery is the first blocker; broader SyN tuning would hide the owner-layer mismatch.
- Validation or rerun needed: Use `.agents/references/ants-parity-stage-gated-report-2026-06-03.md` and `stage_gated_summary.json` from the run root for the baseline. Recent diagnostics live under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_affine_direct_fullmi_clonefix_20260603_codex`, `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_affine_direct_reg025_clonefix_20260603_codex`, and `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_affine_diag_sgd_lr01_50_20260603_codex`. Rerun only narrow affine diagnostics from the accepted cache unless cache settings change.

## 2026-05-22 - Affine center/update semantics after v3 campaign

- Status: `targeted-affine-v3` completed enough of the L395 campaign to sharpen the Affine blocker and confirm SyN remains a no-op. Focused synthetic Affine semantics tests pass, so the likely bug is not the basic around-center round trip or metadata composition tested there.
- What remains broken: FireANTs still discovers better teacher similarity with center-off non-teacher profiles that fail the strict trend gate, while the best strict non-teacher profile remains center-on low-LR SGD and trails teacher anchors. Best strict non-teacher v3: teacher MSE `0.014345923`, fixed MSE `0.067756504`. Best non-teacher by teacher MSE: teacher MSE `0.012713641`, fixed MSE `0.067675367`, strict-fail. Teacher anchors still reach about `0.01023-0.01120`.
- Remaining in-slice work: Compare the best strict center-on SGD output against the best center-off Adam/SGD teacher-MSE outputs and teacher anchors. Inspect why the strict gate fails despite fixed MSE improving for some center-off candidates; check stage-gate NCC/MAE behavior, center coordinate convention, parameter update convention, and MI gradient behavior around center-off updates.
- Next likely breakpoint: Explain why `rigid_lr005 + init_rigid + center_off + Adam lr0.0002 medium` gets much closer to the teacher than strict center-on SGD, but still fails the strict gate; decide whether the strict gate is exposing a real fixed-space regression or an overly coarse proxy conflict for this dataset.
- Blocking context: The completed v3 run has duplicate full-followup rows because bounded and medium follow-ups originally collapsed to the same output name; the runner code is fixed for future runs, but interpret the completed v3 full-followup counts with that caveat. Full-quality MPS SyN remains memory-risky; CPU SyN diagnostics are slow and metric no-ops.
- Validation or rerun needed: Rerun a smaller follow-up after the naming fix only if full-followup diversity is needed. Do not broaden SyN before inspecting SyN gradient/update scaling; six v3 SyN diagnostics had warp L2 around `0.00195-0.00236` and teacher-MSE deltas around `1e-8`.

## 2026-05-21 - L395 full-quality ANTs parity calibration

- Status: Full-quality gate executed far enough to identify the first semantic blocker. Rigid passes the strict trend check, canonical Affine fails, cached-rigid targeted Affine found two strict-gate non-teacher passes, and targeted SyN diagnostics remain metric no-ops.
- What remains broken: Canonical no-SyN L395 failed at `rigid_affine`: fixed MSE/MAE worsened from `0.065507/0.162914` to `0.081549/0.192450`, and teacher MSE/MAE worsened from `0.036434/0.064229` to `0.096427/0.180096`. The best strict-gate non-teacher targeted Affine improves to teacher MSE `0.014387`, but teacher-init anchors still reach `0.010988` strict-pass and `0.010232` best teacher-MSE, so FireANTs still preserves the teacher transform better than it discovers it. Targeted SyN has warp L2 around `0.002` and teacher-MSE deltas around `1e-8` to `1e-7`.
- Remaining in-slice work: Investigate Affine owner semantics or optimizer/loss scheduling before additional broad tuning. Compare around-center behavior, center coordinate conventions, parameter update convention, MI gradient behavior, and ANTs affine schedule assumptions against the teacher transform. For SyN, inspect gradient/update scaling rather than launching broader sweeps.
- Next likely breakpoint: The next code-focused pass should explain why `rigid_lr005` + rigid init + center-on + SGD low LR gives the best strict non-teacher result, while center-off gives better teacher MSE but fails the strict fixed-space trend gate.
- Blocking context: Broad owner tests using `tests/test_basic_registration.py` and `tests/test_deformable_registration.py` are currently blocked because required files under `tests/test_data` are absent in this checkout. MPS full-quality SyN remains memory-limited on the 16 GiB machine even after output-time CPU interpolation fallback. The completed 7-hour two-worker CPU campaign is summarized in `.agents/references/ants-parity-calibration-report-2026-05-22.md`.
- Validation or rerun needed: Use `.agents/references/ants-parity-calibration-report-2026-05-22.md` for the completed targeted campaign summary. Rerun default payloads only after selecting a global profile for downstream validation; do not broaden SyN until the no-op update path is understood.
