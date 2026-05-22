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

## 2026-05-21 - L395 full-quality ANTs parity calibration

- Status: Full-quality gate executed far enough to identify the first semantic blocker. Rigid passes the strict trend check, canonical Affine fails, cached-rigid targeted Affine found two strict-gate non-teacher passes, and targeted SyN diagnostics remain metric no-ops.
- What remains broken: Canonical no-SyN L395 failed at `rigid_affine`: fixed MSE/MAE worsened from `0.065507/0.162914` to `0.081549/0.192450`, and teacher MSE/MAE worsened from `0.036434/0.064229` to `0.096427/0.180096`. The best strict-gate non-teacher targeted Affine improves to teacher MSE `0.014387`, but teacher-init anchors still reach `0.010988` strict-pass and `0.010232` best teacher-MSE, so FireANTs still preserves the teacher transform better than it discovers it. Targeted SyN has warp L2 around `0.002` and teacher-MSE deltas around `1e-8` to `1e-7`.
- Remaining in-slice work: Investigate Affine owner semantics or optimizer/loss scheduling before additional broad tuning. Compare around-center behavior, center coordinate conventions, parameter update convention, MI gradient behavior, and ANTs affine schedule assumptions against the teacher transform. For SyN, inspect gradient/update scaling rather than launching broader sweeps.
- Next likely breakpoint: The next code-focused pass should explain why `rigid_lr005` + rigid init + center-on + SGD low LR gives the best strict non-teacher result, while center-off gives better teacher MSE but fails the strict fixed-space trend gate.
- Blocking context: Broad owner tests using `tests/test_basic_registration.py` and `tests/test_deformable_registration.py` are currently blocked because required files under `tests/test_data` are absent in this checkout. MPS full-quality SyN remains memory-limited on the 16 GiB machine even after output-time CPU interpolation fallback. The completed 7-hour two-worker CPU campaign is summarized in `.agents/references/ants-parity-calibration-report-2026-05-22.md`.
- Validation or rerun needed: Use `.agents/references/ants-parity-calibration-report-2026-05-22.md` for the completed targeted campaign summary. Rerun default payloads only after selecting a global profile for downstream validation; do not broaden SyN until the no-op update path is understood.
