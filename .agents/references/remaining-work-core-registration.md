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

## 2026-06-03 - Affine shared-start semantics after accepted rigid cache

- Status: L395 stage-gated parity completed through Rigid and Affine from a shared accepted rigid start. FireANTs `rigid_lr005` is accepted for reuse and cached under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_stage_gated_l395_20260603_104153/rigid_cache/rigid_lr005`.
- What remains broken: Affine parity is still not accepted. From the same FireANTs rigid start, ANTs affine improves teacher MSE from FireANTs rigid `0.016161` to `0.014913`, while FireANTs default Affine degrades to teacher MSE `0.108285`. FireANTs bounded SGD LR `0.0015` remains stable at teacher MSE `0.016091` but mostly preserves the rigid result and still fails the strict trend gate because fixed MSE/MAE worsen slightly.
- Remaining in-slice work: Inspect Affine owner update semantics from the shared start: parameter update convention, around-center/center convention, composition order, and MI sampling/gradient behavior. FireANTs affine initial matrix matches the cache rigid matrix within about `2.2e-5` Frobenius, so initialization plumbing is probably not the primary fault.
- Next likely breakpoint: Compare the first FireANTs Affine gradient/update direction against ANTs affine's first effective update from the accepted rigid `.mat`, or build a focused finite-difference MI/update diagnostic around the accepted rigid matrix.
- Blocking context: SyN remains intentionally out of scope. The current evidence says global Affine discovery is the first blocker; broader SyN tuning would hide the owner-layer mismatch.
- Validation or rerun needed: Use `.agents/references/ants-parity-stage-gated-report-2026-06-03.md` and `stage_gated_summary.json` from the run root for the baseline. Rerun only narrow affine diagnostics from the accepted cache unless cache settings change.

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
