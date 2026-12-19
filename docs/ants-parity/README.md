# ANTs-Parity Calibration

Purpose: make FireANTs registrations as good as a known-good ANTs registration (the "teacher") before optimizing for GPU speed. This file is for both people and agents.

Read this before resuming ANTs-parity work, zebrafish registration tuning, confocal-to-2P alignment, or any quantitative comparison against prior ANTs outputs.

Lab record: `docs/fireants-ants-parity-roadmap.md` in the lab's wikiLogbook repository, not this one (dates, datasets, decisions). Dated evidence lives in `reports/`. The frozen pre-2026-12 agent logs are in `../agent-history/`.

## Status (as of 2026-12-19)

| Stage | Outcome | Evidence |
| --- | --- | --- |
| Rigid | **Accepted.** FireANTs `rigid_lr005` lands in the ANTs rigid basin (teacher NCC 0.761 vs 0.769) and is cached for reuse. | `reports/ants-parity-stage-gated-report-2026-06-03.md` |
| Affine | **An accepted profile exists, but ANTs is still preferred in practice.** Default affine diverges (teacher NCC 0.230). A cached-rigid discovery pass found an accepted profile: `Adam`, LR `0.0005`, center-off, MI regular sampling `0.25`, bins `32`, scales `[12,8,4,2]`, iterations `[200,200,200,0]`, sigmas `[4,3,2,1]`. It reaches teacher MSE `0.015055` vs ANTs affine-from-same-rigid `0.014913`. In the practical timing comparison, `ANTs rigid -> ANTs affine` scored teacher MSE/NCC `0.011108/0.840582` in ~70.5 s, and `ANTs rigid -> FireANTs MPS affine` scored `0.012977/0.815558` in ~44.9 s. **Decision:** keep ANTs rigid+affine as the L395 global initializer. | `../agent-history/remaining-work-core-registration.md` (2026-06-03 entries) |
| Nonlinear (from ANTs affine) | **Math fixes made 2026-12-18; Greedy now matches ANTs in the slab interior, not yet at the confocal z faces; FireANTs SyN not ANTs-faithful.** The 2026-06 "best" Greedy (teacher NCC 0.881) folds ~4% of voxels; NCC hid it. Fixed: SyN smoothing args swapped and variances used as sigma (harness); per-voxel instead of global-max step normalization; scalar instead of per-axis shrink; SyN inverse double-downsampled and final composition missing the affine's linear part; steps taken in normalized moving coordinates (z steps ~6.7x too small on L395). On a 384x384x88 L395 crop vs the saved ANTs crop run: Greedy 29 s vs 1300 s, 85% of interior voxels within 2.5 um of ANTs, 18% within 15 um of a confocal z face (FireANTs pulls both faces inward). | wikiLogbook `datasets/2026-05-14_fireants-ants-parity/04-l395-parity-fixes-crop-qc`; `tests/test_ants_syn_parity_math.py` |
| ANTs-faithful SyN (`fireants/registration/ants_syn.py`) | **Reproduces ANTs SyN (2026-12-18).** Replaying the saved L395 crop run (`SyN[0.25,6,0.1]`, CC r4, 12x8x4, 4x3x2vox, winsorize 0.05/0.95, histogram matching): the same iterations per level (52/53/200, ANTs' convergence rule), metric within 2e-5 of the ANTs log at every iteration, and a final warp within 0.0005 um (p99) of ANTs' `1Warp` (forward and inverse). 288 s on MPS float32 vs 1300 s for ANTs on the same Mac. Deciding detail: ITK's float32 edge test in the image gradient sets the global step scale. | `tests/test_ants_syn_itk.py`; wikiLogbook `datasets/2026-05-14_fireants-ants-parity/05-l395-ants-faithful-syn` |
| Full stack with `ants_syn` (2026-12-19) | **Coarse levels reproduce the full teacher; shrink 2 not yet run.** On the full 750x750x216 L395 stack, levels 12/8/4 follow the teacher's log (16/18/80 vs 16/18/82 iterations, metric within 1.4e-5) in 17 min on MPS, peak 4.8 GB. Against the full 5-level teacher: 93% of slab voxels within 2.5 um (crop runs: 79%), upper confocal face 0.7 um deeper. From an independently fitted ANTs rigid+affine (not the teacher's): 91% within 2.5 um, faces 88%/85%, z bias -0.1/+0.2 um, no folding, forward/inverse cycle p99 0.19 um. Restricting the domain to the slab box (20 um margin) is worse (89%; faces 82%/86%): keep the full grid. After freeing intermediates (bit-identical results), shrink 4 peaks at 3.7 GB and shrink 2 at 12.5 GB (fits in 16 GB; ~46 s per iteration). | wikiLogbook `datasets/2026-05-14_fireants-ants-parity/06-l395-full-stack-ants-syn` |
| Full resolution | Full SyN (autograd path) runs out of memory on MPS; CPU needs ~21.6 min per full-resolution iteration. `ants_syn` at full resolution needs ~34 GB as modelled (Codex): not on the Mac. | `reports/ants-parity-calibration-report-2026-05-22.md` |

## Open work

Do not rerun ANTs SyN unless absolutely necessary (22 min on the crop, ~63 min full volume). Compare against the saved ANTs fields (crop run `ants_syn_12x8x4`, full teacher `1Warp`).

1. **Use `ants_syn` on the full stack, never on crops:** cropping or slab boxes change preprocessing, grids and stopping and lose 4-10 points of agreement at the faces. Start from an independently fitted ANTs rigid+affine (the teacher's affine is a scoring reference only). Next: the full 4-level run (12x8x4x2) from the independent affine, about 90 min on the M2 laptop; computations now run on Linnaeus (M4 Pro, 24 GB, MPS), scored against the teacher by face and interior; the full-resolution level only if shrink 2 leaves a face gap. If memory ever runs short, split one solve into tiles that exchange halos every pass (global step scale and convergence); do not fit tiles independently and blend; then a second fish, with visual QC including payload channels. Speed work after that (it is unoptimized: four warm-started inversions per iteration).
2. **Autograd Greedy/SyN (`greedy.py`, `syn.py`) still differ from ANTs** (overlapping-window CC gradient, sampler-based image gradient, no inverse projection, pull at the confocal z faces). Keep them for their own uses; do not tune them toward ANTs any more, since `ants_syn` reproduces ANTs directly.
3. **Do not raise iterations in the autograd paths to fix z:** at ANTs iteration counts, voxels below half volume rise from 4.4% to 10.8%.
4. **Affine (research only):** unchanged from 2026-06; ANTs rigid+affine stays the initializer.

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

## Calibration Harness

Use the Rigid+Affine harness for the first measurable FireANTs-vs-ANTs pass:

```bash
python -m fireants.scripts.ants_parity_calibration
```

The harness defaults to the L395_f11 fixed, moving, ANTs teacher, teacher affine, teacher warp, and payload-channel paths above. It can write initial, rigid, rigid+affine, and rigid+affine+SyN warped bridge outputs, payload outputs, readable transform artifacts, `metrics.json`, and `metrics.csv` under its output directory. The first interpretation rule is strict: if Rigid+Affine does not improve fixed-space proxy metrics and move toward the ANTs teacher, investigate global-stage semantics before treating SyN tuning as a quality pass.

For targeted Affine semantics campaigns, prefer the cached-rigid profile over the broad grid:

```bash
python -m fireants.scripts.ants_parity_overnight \
  --output-root /Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_parity_targeted_affine_v2_$(date +%Y%m%d_%H%M%S) \
  --device cpu \
  --max-workers 2 \
  --stop-after-hours 11.5 \
  --warped-extension .nii.gz \
  --resume \
  --campaign-profile targeted-affine-v2
```

This profile prewarms two Rigid caches, runs a narrow non-teacher Affine grid with teacher anchors, promotes the top non-teacher bounded candidates to full Affine schedules, then launches only six SyN diagnostics. `ants_parity_calibration` also supports `--rigid-cache-dir` and `--stop-after-rigid`; candidate `metrics.json` includes command provenance, Affine matrix diagnostics, and SyN warp/loss diagnostics. Rigid caches include `rigid_0GenericAffine.mat`, `rigid_matrix.pt`, `rigid_moving_warped<extension>`, `rigid_config.json`, and `rigid_stage.json`.

The latest stage-gated L395 rigid/affine report is:

```text
docs/ants-parity/reports/ants-parity-stage-gated-report-2026-06-03.md
```

For quick pipeline checks without waiting for a full calibration:

```bash
python -m fireants.scripts.ants_parity_calibration \
  --output-dir /tmp/fireants_ants_parity_l395_syn_smoke \
  --rigid-scales 12 --rigid-iterations 1 --rigid-smoothing-sigmas 4 \
  --affine-scales 12 --affine-iterations 1 --affine-smoothing-sigmas 4 \
  --syn-scales 12 --syn-iterations 1 --syn-smoothing-sigmas 4 \
  --skip-default-payloads
```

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

## Recording Results

- Code changes: explain *why* in the commit message body (what was wrong, what the change does, how it was validated). Commit history replaces the old rolling change logs.
- Campaign results and decisions: record them in the wikiLogbook. When a campaign reaches a milestone, add a dated report to `reports/`, and update the Status and Open work sections above.
- Preserve fixed/moving semantics and canonical output comparisons unless the task explicitly asks for a migration.
