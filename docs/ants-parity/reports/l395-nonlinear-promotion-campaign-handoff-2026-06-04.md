# L395 Nonlinear Promotion Campaign Handoff - 2026-06-04

> **Historical, already executed.** This campaign ran on 2026-06-04 with the full 343-candidate grid (the "315" below is the core grid before refinement rows were added). Results and follow-ups are in `../README.md`. The startup files it lists (`coding.md`, `.agents/workflows/*`) and its log-update instructions were retired on 2026-12-18. Kept as provenance; do not execute it again.

Purpose: hand off the next FireANTs nonlinear calibration campaign so a future agent can execute it from a goal command without re-deriving the plan.

## Goal Command Text

Use this objective for a future goal command:

```text
Using /Users/ddharmap/gitRepo/FireANTs/.agents/references/l395-nonlinear-promotion-campaign-handoff-2026-06-04.md, execute the full 250+ candidate L395 nonlinear promotion campaign, generate aggregate rankings, update the core-registration handoff logs, and report whether longer Greedy and SyN preserve the scaledown/no-smoothing coarse-scale gains.
```

## Context

Use the FireANTs routed startup instructions first:

1. `coding.md`
2. `.agents/workflows/fireants-router.md`
3. `.agents/workflows/core-registration-router.md`
4. `.agents/references/ants-parity-roadmap.md`
5. this handoff

Prior evidence:

- ANTs rigid+affine remains the practical L395 global initializer.
- FireANTs nonlinear from ANTs affine was near-static until `scaledown=true` was tested.
- One-iteration CPU/MPS diagnostics matched closely, so the tiny-update issue is not primarily MPS-specific.
- Greedy v1 grid root: `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_l395_greedy_grid_20260603_codex`.
- Greedy v2 grid root: `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_l395_greedy_grid_v2_20260603_codex`.
- Saved ANTs low-res teachers root: `/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_lowres_l395_20260603_174513`.

Key v2 result:

- Best low-res FireANTs Greedy `12`, 25-iteration candidate:
  - `lr=1.0`, `compose_n=1`, `scaledown=true`, smooth-warp/smooth-grad `0/0`.
  - Low-res-teacher MSE/NCC: `0.008793955 / 0.870012`.
  - Full-teacher MSE/NCC: `0.009480105 / 0.861828`.
  - Fixed MSE/NCC: `0.063209392 / 0.275486`.
  - Update L2: `2.7251`.
- Best full-teacher FireANTs Greedy `12`, 25-iteration candidate:
  - `lr=0.1`, `compose_n=2`, `scaledown=true`, smooth-warp/smooth-grad `0/0`.
  - Full-teacher MSE/NCC: `0.009315331 / 0.864707`.
  - Low-res-teacher MSE/NCC: `0.009032316 / 0.867003`.
  - Fixed MSE: `0.064164087`.
  - Update L2: `0.4213`.
- Tiny smoothing values `0.025` and `0.05` were numerically indistinguishable from no smoothing at schedule `12`.
- Current smoothing `6/0.1` is too damped; swapped smoothing `0.1/6` is useful only as an overshoot control.

## Campaign Objective

Run a large promotion campaign, at least 250 candidates, to determine whether the Greedy `scaledown=true`, no-smoothing frontier survives:

1. longer Greedy schedule `12`,
2. SyN schedule `12`,
3. selected `12x8` low-resolution continuation.

This is not another broad smoothing sweep. Collapse all promoted candidates to smooth-warp `0`, smooth-grad `0`.

## Candidate Grid

Run exactly 315 FireANTs candidates.

Fixed settings for all candidates:

- Device: default local MPS unless unavailable.
- `--skip-ants-registration`.
- `--reuse-lowres-teachers-from /Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_lowres_l395_20260603_174513`.
- `--warped-extension .nii.gz`.
- `--torch-threads 4`.
- `--fireants-scaledown`.
- `--fireants-smooth-warp-sigma 0`.
- `--fireants-smooth-grad-sigma 0`.
- `--fireants-diagnostics-level updates`.
- Optimizer: default `SGD`.
- CC kernel size: default `9`.

Promoted LR/compose frontier, 7 settings:

| Profile | LR | compose_n | Why included |
| --- | ---: | ---: | --- |
| `lowres_best` | `1.0` | `1` | Best low-res teacher MSE in v1/v2 |
| `near_lowres_best` | `0.75` | `1` | Close low-res score, slightly gentler |
| `low_lr_high_compose` | `0.1` | `8` | Same effective region through high compose |
| `v1_runner_up` | `0.25` | `4` | Strong v1/v2 low-res candidate |
| `middle_frontier` | `0.15` | `4` | Good low-res/full tradeoff |
| `balanced_full_fixed` | `0.25` | `2` | Good full/fixed balance |
| `full_best` | `0.1` | `2` | Best full-teacher MSE |

Schedules:

1. Greedy schedule `12`, iteration counts `50`, `100`, `200`: `7 * 3 = 21`.
2. SyN schedule `12`, iteration counts `25`, `50`, `100`, `200`: `7 * 4 = 28`.
3. Greedy schedule `12x8`, iteration pairs `25x25`, `50x50`, `100x100`: `7 * 3 = 21`.
4. SyN schedule `12x8`, iteration pairs `25x25`, `50x50`, `100x100`: `7 * 3 = 21`.

Subtotal: `91` core promotion candidates.

Add local refinement around the two best profiles to reach 250+ candidates:

Refined profiles:

- Around `lowres_best`: LR `[0.6, 0.75, 0.9, 1.0, 1.1, 1.25]`, compose `[1, 2]`.
- Around `full_best`: LR `[0.05, 0.075, 0.1, 0.125, 0.15, 0.2]`, compose `[1, 2, 3]`.
- Around `v1_runner_up`: LR `[0.2, 0.25, 0.3, 0.35]`, compose `[3, 4, 5]`.

Run each refined setting as:

- Greedy `12`, iterations `50`, `100`: `(12 + 18 + 12) * 2 = 84`.
- SyN `12`, iterations `25`, `50`: `(12 + 18 + 12) * 2 = 84`.
- Greedy `12x8`, iterations `25x25`: `42`.
- SyN `12x8`, iterations `25x25`: `42`.

Refinement subtotal: `252`.

Total: `91 + 252 = 343` candidates.

If execution time becomes unacceptable, do not shrink the 91 core promotion candidates. First drop the `12x8` refinement subtotal (`84` candidates), leaving `259`.

## Execution Shape

Recommended output root:

```text
/Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_l395_promotion_grid_20260604_codex
```

Implement the runner as a shell-invoked Python loop, similar to the v1/v2 grid runners. It should:

- create one subdirectory per candidate;
- skip candidates whose `comparison.csv` already exists;
- call `python -m fireants.scripts.ants_affine_nonlinear_lowres_l395`;
- append the FireANTs row to `campaign_comparison.csv`;
- write `campaign_summary.json` after every candidate;
- write each candidate stdout to `campaign_stdout.log`;
- generate final rankings after the loop.

Required aggregate outputs:

- `campaign_comparison.csv`
- `campaign_summary.json`
- `campaign_ranking_lowres.csv`
- `campaign_ranking_full_teacher.csv`
- `campaign_ranking_fixed_balanced.csv`
- `campaign_ranking_update_balanced.csv`
- `campaign_ranking.json`

## Command Template

Each candidate command must have this shape:

```bash
python -m fireants.scripts.ants_affine_nonlinear_lowres_l395 \
  --skip-ants-registration \
  --reuse-lowres-teachers-from /Volumes/dataDrive/dataProcessing/FireANTs/testReg/ants_affine_nonlinear_lowres_l395_20260603_174513 \
  --schedules <12 or 12x8> \
  --fireants-families <greedy or syn> \
  --fireants-iterations-override <iterations> \
  --warped-extension .nii.gz \
  --torch-threads 4 \
  --output-dir <candidate_output_dir> \
  --fireants-lr <lr> \
  --fireants-compose-n <compose_n> \
  --fireants-smooth-warp-sigma 0 \
  --fireants-smooth-grad-sigma 0 \
  --fireants-scaledown
```

For `12x8`, pass iteration overrides like `25x25`, `50x50`, or `100x100`.

## Ranking And Promotion Rules

Rank candidates separately by:

1. low-res ANTs SyN teacher MSE ascending,
2. full-teacher MSE ascending,
3. fixed MSE ascending among candidates with low-res MSE below `0.0095`,
4. balanced update size among candidates with update L2 between `0.3` and `5.0`.

Candidate is promising if:

- status is `complete`;
- output is finite, nonconstant, and fixed-geometry;
- low-res-teacher MSE below `0.0088` or full-teacher MSE below `0.0093`;
- fixed MSE below `0.0645`;
- no obvious overshoot: update L2 below `10` unless teacher metrics clearly improve.

Acceptance for this campaign:

- At least one Greedy longer-run or SyN candidate beats the 25-iteration Greedy v2 low-res MSE `0.008793955`, or
- at least one candidate beats the v2 full-teacher MSE `0.009315331`, or
- SyN reaches within `10%` of the best Greedy v2 low-res MSE while preserving fixed MSE below `0.0645`.

## After Execution

Update:

- `.agents/references/recent-changes-core-registration.md`
- `.agents/references/remaining-work-core-registration.md`

The report should answer:

1. Does Greedy improve, plateau, or drift with more iterations?
2. Does SyN preserve the Greedy frontier or need different update strength?
3. Does `12x8` improve over `12`, or does the second scale destabilize?
4. Which profile should be promoted to a future full-quality or CUDA run?

Do not change optimizer math during this campaign. If all promoted SyN candidates fail while Greedy remains good, open a separate owner-layer investigation into SyN forward/reverse update scaling.
