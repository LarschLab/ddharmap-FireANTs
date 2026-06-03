# Recent Changes: Core Registration

Purpose: append completed meaningful core registration work.

## Template

```
## YYYY-MM-DD - short label

- Slice goal:
- Passes completed:
- What changed:
- Rerun implications:
- Validation performed:
```

## Log

## 2026-06-03 - L395 rigid-affine practical timing and quality comparison

- Slice goal: decide whether FireANTs/MPS is worth using for the L395 rigid+affine section when compared against an ANTs rigid+affine baseline, without broadening SyN and without using inter-stage warped images as Affine inputs.
- Passes completed: rescored the old saved MPS rigid output; reran the accepted FireANTs rigid profile on MPS; ran a hybrid `ANTs rigid -> FireANTs MPS Affine` using the best discovered FireANTs Affine profile; ran the missing `ANTs rigid -> ANTs Affine` comparison initialized from the saved ANTs rigid transform.
- What changed: no package code changed. New comparison outputs live under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_rigid_mps_lr005_20260603_codex`, `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_ants_rigid_mps_affine_lr0005_20260603_codex`, and `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_ants_rigid_ants_affine_20260603_codex`. A timing oversight table/plot also lives under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_timing_oversight_20260603_codex`.
- Rerun implications: for L395 rigid+affine, ANTs is the practical winner. `ANTs rigid + ANTs Affine` took about `70.5s` total (`13.5s` rigid + `57.0s` affine) and scored MSE/NCC versus the ANTs reference `0.011108/0.840582`. `ANTs rigid + FireANTs MPS Affine` was faster at about `44.9s` (`13.5s` rigid + `31.4s` affine) but lower quality (`0.012977/0.815558`). FireANTs MPS rigid with the accepted LR `0.005` profile reproduced CPU quality (`0.016153/0.760780` vs CPU `0.016161/0.760825`) in `46.9s`, but ANTs rigid remained both faster and slightly closer to the ANTs reference. FireANTs-only rigid+affine is not competitive for this section.
- Validation performed: output geometry/finite/non-constant checks passed through calibration metric helpers; metrics were written to `metrics.csv/json` in each run directory. `ANTs rigid -> ANTs Affine` used `/Users/ddharmap/ANTs/antsInstallExample/install/bin/antsRegistration` version `2.6.2.post5-g0fc81b7`, single precision, MI bins `32`, regular sampling `0.25`, shrink factors `12x8x4x2`, smoothing sigmas `4x3x2x1vox`, and no SyN.

## 2026-06-03 - Cached-rigid L395 Affine discovery harness

- Slice goal: systematically rank Affine update conventions from the accepted L395 `rigid_lr005` cache without broadening SyN.
- Passes completed: added opt-in Affine owner update diagnostics and public-step bounding hooks; added `fireants.scripts.ants_parity_affine_discovery`; ran 56 cached-rigid Affine candidates through 1/5/25-step gates and promoted only three full Affine schedules.
- What changed: `AffineRegistration` can now record internal/public per-step deltas, first/last loss movement, and optional public Frobenius step caps plus linear/translation gradient scaling for calibration experiments. The discovery harness always starts from `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_stage_gated_l395_20260603_104153/rigid_cache/rigid_lr005`, compares against the ANTs affine-from-FireANTs-rigid transform, explores SGD/Adam, center-on/off, full vs regular MI sampling, bounded public steps, and linear/translation scaling, and writes `candidate_diagnostics.csv/json` plus promoted outputs.
- Rerun implications: the best accepted full Affine profile from this pass is `Adam`, LR `0.0005`, `center_off`, MI regular sampling `0.25`, bins `32`, scalar scales `[12,8,4,2]`, iterations `[200,200,200,0]`, smoothing sigmas `[4,3,2,1]`, from the accepted rigid cache. It improved from rigid teacher MSE `0.016161` to `0.015055`, teacher MAE `0.032506`, teacher NCC `0.787372`, fixed MSE `0.067296`, fixed MAE `0.168010`, fixed NCC `0.227269`; promoted output is under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_affine_discovery_20260603_codex/promoted/adam_lr0.0005_center_off_mi_regular0.25`. Short-run center-off Adam LR `0.001` reached teacher MSE `0.014271` at 25 steps but drifted to `0.018648` on the full schedule, so promote short-run winners cautiously.
- Validation performed: `python -m py_compile fireants/registration/affine.py fireants/scripts/ants_parity_affine_discovery.py tests/test_affine_semantics.py tests/test_ants_parity_calibration.py`; `python -m pytest tests/test_affine_semantics.py -q`; `python -m pytest tests/test_ants_parity_calibration.py -q`; L395 discovery run under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_affine_discovery_20260603_codex`.

## 2026-06-03 - Affine shared-start update diagnostic

- Slice goal: continue L395 Affine parity diagnosis from the accepted `rigid_lr005` cache without broadening SyN.
- Passes completed: inspected Affine owner initialization/update behavior, MI sampling behavior, and first-step update size from the shared rigid start; ran direct full-vs-regular MI coarse-level diagnostics and one narrow cached-rigid harness rerun with Affine `SGD` LR `0.1`.
- What changed: `AffineRegistration` now clones tensor `init_rigid` inputs before around-center parameter conversion, preventing in-place mutation of caller/cache tensors during shared-start diagnostics.
- Rerun implications: the nearest mismatch is update convention/scaling around the fixed center, not transform readability or rigid-cache plumbing. A first `Adam` LR `0.1` step changes internal affine parameters by about `0.1`, which becomes a public transform jump of Frobenius `73.3` around center, while the whole ANTs affine-from-FireANTs-rigid delta is only Frobenius `10.9`. A first `SGD` LR `0.1` step is much smaller (public Frobenius `2.24`) and more teacher-like, but a 50-iteration first-level cached-rigid rerun improved fixed MSE/NCC while worsening teacher MSE (`0.024887` vs rigid `0.016161`), so Affine is still not accepted.
- Validation performed: `python -m pytest tests/test_affine_semantics.py -q`; direct L395 diagnostics under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_affine_direct_fullmi_clonefix_20260603_codex` and `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_affine_direct_reg025_clonefix_20260603_codex`; narrow cached-rigid harness rerun under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_l395_affine_diag_sgd_lr01_50_20260603_codex`.

## 2026-06-03 - L395 stage-gated rigid cache and affine shared-start outcome

- Slice goal: run the L395 ANTs-vs-FireANTs parity workflow stage-gated through accepted Rigid first, then Affine from the same cached rigid start.
- Passes completed: extended the calibration harness so Rigid stages and caches include a readable `rigid_0GenericAffine.mat` plus command provenance; rebuilt the accepted FireANTs `rigid_lr005` cache; ran ANTs rigid-only, ANTs affine-only initialized from the accepted FireANTs rigid transform, FireANTs default Affine from cache, and FireANTs bounded SGD Affine from cache.
- What changed: `ants_parity_calibration` cache writes now include `rigid_0GenericAffine.mat`; cache reads copy that transform into downstream output directories; `metrics.json` includes serializable command provenance. Added `.agents/references/ants-parity-stage-gated-report-2026-06-03.md`.
- Rerun implications: use `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_stage_gated_l395_20260603_104153/rigid_cache/rigid_lr005` as the reusable accepted rigid cache for affine diagnosis. Rigid is accepted for reuse; Affine is not accepted as ANTs parity. ANTs improves slightly from the FireANTs rigid start, FireANTs default Affine diverges, and FireANTs low-LR SGD mostly preserves Rigid rather than discovering the ANTs affine update.
- Validation performed: `python -m py_compile fireants/scripts/ants_parity_calibration.py tests/test_ants_parity_calibration.py`; `python -m pytest -q tests/test_ants_parity_calibration.py`; L395 CPU stage-gated runs under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_stage_gated_l395_20260603_104153`; aggregate comparison written to `stage_gated_summary.json` and `stage_gated_summary.csv`.

## 2026-05-22 - targeted affine v3 ANTs parity campaign

- Slice goal: spend the 6-hour L395 execution window on focused Affine semantics diagnostics before any broader SyN tuning.
- Passes completed: added focused Affine semantic tests, added the `targeted-affine-v3` campaign profile, fixed v3 full-followup naming for future runs, and completed a CPU v3 campaign under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_targeted_affine_v3_20260522_110532`.
- What changed: `ants_parity_overnight --campaign-profile targeted-affine-v3` prioritizes the `rigid_lr005` seed, sweeps dense low-LR SGD/Adam center-on/off candidates across rigid/cof/identity init modes, promotes up to 72 non-teacher full follow-ups, and keeps SyN diagnostic-only. The focused tests cover Affine around-center round trips, identity stability, metadata composition, zero-iteration preservation, and one-step finite updates.
- Rerun implications: the completed v3 run found a best strict non-teacher Affine candidate at teacher MSE `0.014345923` (`rigid_lr005`, `init_rigid`, `center_on`, `SGD`, LR `0.0015`, bounded) and a best non-teacher teacher-MSE candidate at `0.012713641` (`rigid_lr005`, `init_rigid`, `center_off`, `Adam`, LR `0.0002`, medium) that still failed the strict trend gate. Six SyN diagnostics remained no-ops with warp L2 around `0.00195-0.00236` and teacher-MSE deltas around `1e-8`.
- Validation performed: `python -m py_compile fireants/scripts/ants_parity_calibration.py fireants/scripts/ants_parity_overnight.py tests/test_ants_parity_calibration.py tests/test_affine_semantics.py`; `python -m pytest -q tests/test_affine_semantics.py`; `python -m pytest -q tests/test_ants_parity_calibration.py tests/test_gui_runner.py`; `python -m pytest -q tests/test_affine_semantics.py tests/test_ants_parity_calibration.py`; focused v3 runner tests after the full-followup naming fix.

## 2026-05-22 - targeted cached-rigid ANTs parity profile

- Slice goal: prepare the 12-hour L395 follow-up to spend compute on Affine semantics instead of rerunning identical Rigid stages.
- Passes completed: added Rigid cache write/read and `--stop-after-rigid` support, Affine matrix diagnostics, SyN warp/loss diagnostics, the `targeted-affine-v2` overnight campaign profile, and summarized the completed targeted run in the calibration report.
- What changed: `ants_parity_calibration` now accepts `--rigid-cache-dir` and records Affine/SyN diagnostics in `metrics.json`. `ants_parity_overnight --campaign-profile targeted-affine-v2` prewarms two Rigid caches, runs 80 non-teacher bounded Affine candidates plus 12 teacher anchors, promotes the top 24 non-teacher bounded candidates to full Affine schedules, and runs six SyN diagnostics.
- Rerun implications: targeted run completed with two strict-gate non-teacher Affine passes and four SyN diagnostics that were metric no-ops; prioritize Affine center/update semantics and SyN update-gradient diagnosis over broader search.
- Validation performed: `python -m py_compile fireants/scripts/ants_parity_calibration.py fireants/scripts/ants_parity_overnight.py tests/test_ants_parity_calibration.py`; `python -m pytest -q tests/test_ants_parity_calibration.py`; `python -m pytest -q tests/test_gui_runner.py`; launched CPU campaign under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_targeted_affine_v2_20260522_063052` with parent PID `95861`.

## 2026-05-22 - L395 calibration report

- Slice goal: capture the accumulated L395 ANTs-parity calibration evidence in a durable reference before the next owner-layer investigation.
- Passes completed: summarized full MPS/CPU SyN probes, canonical no-SyN metrics, targeted global follow-ups, affine transform inspection, the small affine grid, and the full 7-hour two-worker campaign.
- What changed: added `.agents/references/ants-parity-calibration-report-2026-05-22.md` with run paths, key metrics, conclusions, and recommended next steps.
- Rerun implications: use the report as the baseline for the next Affine owner-semantics pass; prioritize why teacher-initialized affine is strong while FireANTs-discovered affine regresses, and diagnose SyN no-op behavior before broader SyN sweeps.
- Validation performed: documentation-only update; report values were transcribed from the completed calibration outputs and prior run logs.

## 2026-05-21 - Time-budgeted L395 campaign launch

- Slice goal: expand the short Affine-only overnight pass into a 6-8 hour campaign with Affine diagnostics followed by bounded SyN probes.
- Passes completed: added geometry-preserving `.nii.gz` output selection, Rigid/Affine optimizer and around-center switches, Affine initialization modes including ANTs teacher affine loading, and a two-worker time-budgeted campaign scheduler with Affine-first then SyN phase ordering.
- What changed: `ants_parity_calibration` now exposes `--warped-extension`, `--rigid-optimizer`, `--affine-optimizer`, `--rigid-around-center/--no-rigid-around-center`, `--affine-around-center/--no-affine-around-center`, and `--affine-init {rigid,identity,cof,teacher}`. `ants_parity_overnight` now builds the 208-candidate Affine diagnostic queue, ranks global profiles, and starts bounded SyN candidates until the configured time budget expires.
- Rerun implications: use `.nii.gz` warped outputs for calibration gates; previous `.tif` runs can have false geometry-gate failures even when tensors are finite and non-constant.
- Validation performed: `python -m py_compile fireants/scripts/ants_parity_calibration.py fireants/scripts/ants_parity_overnight.py`; `python -m pytest -q tests/test_ants_parity_calibration.py tests/test_gui_runner.py`; launched active 7-hour CPU campaign under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_campaign_20260521_222022` with parent PID `79284`.

## 2026-05-21 - Overnight affine calibration tools

- Slice goal: turn the Affine-first calibration plan into repeatable overnight tooling.
- Passes completed: added an affine inspection helper and an orchestration-only overnight candidate-grid runner; ran affine inspection against the canonical FireANTs no-SyN affine and launched the CPU affine grid.
- What changed: `fireants.scripts.ants_parity_affine_inspect` applies ANTs/FireANTs affine transforms as-read and inverted, writes fixed-space warped images, and scores fixed/teacher metrics. `fireants.scripts.ants_parity_overnight` runs bounded no-SyN affine candidates and incrementally writes `comparison.csv`/`comparison.json`.
- Rerun implications: use the overnight grid output to choose the next Affine owner investigation; the affine inspection result shows ANTs teacher affine as-read scores close to the teacher while FireANTs affine reproduces the failing canonical metrics.
- Validation performed: `python -m py_compile fireants/scripts/ants_parity_overnight.py fireants/scripts/ants_parity_affine_inspect.py`; `python -m pytest -q tests/test_ants_parity_calibration.py tests/test_gui_runner.py`; affine inspection under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_affine_inspect_20260521_164755`; active overnight grid under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_overnight_affine_grid_20260521_164922`.

## 2026-05-21 - L395 quality calibration gate results

- Slice goal: execute the full-quality L395 ANTs-teacher calibration path and isolate the first failing stage.
- Passes completed: preflight tests passed; full MPS run reached SyN scale 2 before MPS OOM; CPU no-SyN canonical run completed with both default payload outputs; targeted global follow-ups covered lower Rigid/Affine LR, MI 64 bins, and disabled histogram matching.
- What changed: no code changed in this pass; calibration evidence now shows Rigid improves strongly but Affine regresses MSE/MAE against both fixed and teacher across all tested global candidates. Full CPU SyN scale 1 is not an interactive gate path on this volume, projecting roughly 3.25 hours for the final 10-iteration scale after the first iteration took about 21.6 minutes.
- Rerun implications: do not spend more cycles tuning SyN until Affine is fixed or bypassed; use no-SyN runs with `--skip-default-payloads` for fast global-stage comparisons, then rerun payloads only for the winning global profile.
- Validation performed: `python -m pytest -q tests/test_ants_parity_calibration.py tests/test_gui_runner.py`; MPS full run under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_calibration_l395_full_mps_20260521_145909`; CPU no-SyN canonical with payloads under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_calibration_l395_no_syn_cpu_20260521_160047`; targeted CPU no-SyN candidates under `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_calibration_l395_global_*_cpu_20260521_160757`.

## 2026-05-21 - ANTs-style smoothing and MPS evaluation fallback

- Slice goal: close owner-layer semantic gaps found while extending ANTs-teacher calibration beyond Rigid+Affine.
- Passes completed: added optional per-scale smoothing sigma support to shared registration setup and Rigid/Affine/SyN optimization, fixed SyN inverse-warp resize composition, and made `evaluate(..., interpolation_device=...)` move affine/grid coordinates as well as input tensors.
- What changed: ANTs-like callers can now pass explicit voxel smoothing sigmas such as `4x3x2x1vox`; MPS output-time CPU interpolation fallback works for affine-style registrations as well as deformable registrations.
- Rerun implications: rerun L395 calibration with explicit teacher smoothing before interpreting profile quality; prior MPS payload application failures from unsupported `grid_sampler_3d` should no longer block output writing.
- Validation performed: `python -m pytest -q tests/test_ants_parity_calibration.py tests/test_gui_runner.py`; `python -m pytest -q tests/test_gui_runner.py::test_run_batch_registration_writes_outputs_on_mps_when_available tests/test_ants_parity_calibration.py`; `python -m pytest -q tests/test_mps_registration_smoke.py`; L395 reduced SyN smoke under `/tmp/fireants_ants_parity_l395_syn_smoke_20260521`; L395 payload smoke under `/tmp/fireants_ants_parity_l395_payload_smoke_20260521_b`. Broader `tests/test_basic_registration.py` and `tests/test_deformable_registration.py` were blocked by missing `tests/test_data` files in this checkout.

## 2026-05-18 - Registration non-finite state guards

- Slice goal: stop Rigid, Affine, and SyN optimization as soon as numerical divergence is detected.
- Passes completed: added finite checks for per-iteration loss and learned transform state in the owner registration loops.
- What changed: non-finite losses, affine/rigid parameters, or SyN warp fields now raise `FloatingPointError` with stage, scale, and iteration context before downstream transform saving.
- Rerun implications: GUI and wrapper callers should see failed rows instead of completed runs with NaN metrics or empty outputs.
- Validation performed: `python -m pytest -q tests/test_gui_runner.py`; `python -m pytest -q tests/test_mps_registration_smoke.py tests/test_moments_registration.py::TestMomentsRegistration3D::test_orientation_preserves_z_direction_by_default tests/test_moments_registration.py::TestMomentsRegistration3D::test_orientation_can_opt_out_of_z_direction_preservation`.

## 2026-05-18 - Moments Z-direction preservation

- Slice goal: prevent 3D Moments orientation initialization from selecting a moving-Z reversing candidate by default.
- Passes completed: added default Z-direction filtering to 3D Moments candidate scoring with an explicit `preserve_z_direction=False` opt-out.
- What changed: `MomentsRegistration` now prefers the best candidate whose centerline maps to increasing moving Z, falling back to unrestricted scoring only if no candidate preserves Z.
- Rerun implications: downstream Affine/Greedy GUI runs should no longer inherit a Z-reversing Moments initialization unless the caller opts out.
- Validation performed: `python -m pytest -q tests/test_moments_registration.py::TestMomentsRegistration3D::test_orientation_preserves_z_direction_by_default tests/test_moments_registration.py::TestMomentsRegistration3D::test_orientation_can_opt_out_of_z_direction_preservation`; `python -m pytest -q tests/test_gui_runner.py`; MPS real-data rerun under `/Users/ddharmap/dataProcessing/testReg/fireants_gui_run_z_preserve_20260518_153448` with `z_orientation_warning=false` for Moments, Affine, and Greedy.

## 2026-05-17 - MPS moments determinant fallback

- Slice goal: keep GUI runner MPS smoke coverage on stock PyTorch without relying on global CPU fallback.
- Passes completed: routed the small Moments rotation determinant calculation through CPU when tensors are on MPS.
- What changed: `MomentsRegistration` avoids the unsupported stock-MPS `torch.linalg.det` path while preserving the resulting determinant value and device placement.
- Rerun implications: fallback-free MPS runs can progress past the Moments determinant blocker; larger runs may still hit later memory limits.
- Validation performed: `python -m pytest -q tests/test_gui_runner.py`.

## 2026-05-17 - full-default GUI gate memory findings

- Slice goal: run the realistic GUI-default profile on full NRRD bridge data and fix owner-layer MPS memory blockers uncovered by the gate.
- Passes completed: routed MPS moments orientation sampling through CPU, chunked MPS 3D grid sampling over Z/Y tiles, and released affine/Greedy per-scale tensors before cache clearing.
- What changed: MPS full-resolution sampling no longer materializes whole-volume trilinear gather tensors; affine/Greedy scale transitions release previous scale tensors explicitly.
- Rerun implications: MPS can progress farther into full-default runs, but full-resolution CC loss still exceeds the 16 GiB machine's MPS memory ceiling; CPU full-default gate completed and exposed registration-quality degradation.
- Validation performed: `python -m pytest -q tests/test_gui_runner.py`; CPU one-pair full-default gate under `/Users/ddharmap/dataProcessing/testReg/fireants_gui_full_defaults_cpu_gate_20260517_160057`.

## 2026-05-17 - MPS full-resolution GUI output fallback

- Slice goal: unblock full-size GUI bridge output writing after MPS registration exposes device-memory limits.
- Passes completed: fixed MPS float64 orientation tensors in moments registration and added CPU interpolation fallback hooks for Greedy transform save/evaluate output paths.
- What changed: `MomentsRegistration` creates orientation candidates in the active float dtype; `AbstractRegistration.evaluate` and `GreedyRegistration.get_warp_parameters` accept an optional interpolation device for explicit output-time fallback.
- Rerun implications: MPS registration can still optimize on MPS while full-resolution transform saving and output warping can be routed through CPU by callers that need it.
- Validation performed: `python -m pytest -q tests/test_gui_runner.py`; one-pair and two-pair MPS reduced real-data probes with fixed-space NRRD outputs.

## 2026-05-17 - registration progress callbacks

- Slice goal: allow user-facing workflows to report per-stage and per-iteration registration progress without changing optimization semantics.
- Passes completed: added optional callback plumbing through `AbstractRegistration` and emitted stage/scale/iteration events from moments, rigid, affine, Greedy, and SyN registration.
- What changed: registration constructors now accept `progress_callback` via existing kwargs paths while preserving current `progress_bar` behavior.
- Rerun implications: UI and orchestration code can consume callback events instead of parsing `tqdm` text.
- Validation performed: `python -m pytest -q tests/test_gui_runner.py`.

## 2026-05-14 - stock PyTorch MPS loss coverage

- Slice goal: keep MPS enablement on stock PyTorch and cover the historical 3D conv blocker through FireANTs loss code.
- Passes completed: added focused MPS tests for 3D separable filtering and LNCC forward/backward.
- What changed: MPS guidance now treats `LalithShiyam/pytorch-mps` as reference-only and records local stock `torch 2.6.0` coverage for 3D conv-backed loss paths.
- Rerun implications: use `PYTORCH_ENABLE_MPS_FALLBACK=0` for MPS validation so unsupported ops fail loudly.
- Validation performed: `PYTORCH_ENABLE_MPS_FALLBACK=0 python -m pytest tests/test_mps_losses.py -q`; `PYTORCH_ENABLE_MPS_FALLBACK=0 python -m pytest tests/test_mps_grid_sample.py tests/test_mps_registration_smoke.py -q`.
