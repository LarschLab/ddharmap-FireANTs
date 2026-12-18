# FireANTs (LarschLab fork)

GPU-accelerated image registration library. This is a fork of upstream FireANTs. Our local additions are Apple MPS support, a bridge-registration GUI (`fireants/gui`), and ANTs-parity calibration tooling for zebrafish brain registration (`fireants/scripts/ants_*`, `docs/ants-parity/`). Keep local additions separate from upstream behaviour so upstream changes stay mergeable.

## How the code fits together

- `fireants/io`: data representation (`Image`, `BatchedImages`, masks, keypoints, transform files). Coordinate and metadata semantics are owned here.
- `fireants/registration`: the stage pipeline. Moments → Rigid → Affine → deformable (Greedy, SyN, distributed Greedy).
  - `AbstractRegistration` owns the shared lifecycle: scales, convergence, loss setup, dtype, masked mode.
  - Each algorithm class owns its own parameters and transform state.
  - `optimizers/` owns warp update rules; `deformation/` owns warp representation and composition.
  - `ants_syn.py` (local addition) is a separate, ITK-faithful SyN: explicit ITK grids, centre-of-window CC forces, discrete-Gaussian field smoothing, warm-started inversion. It reproduces a saved `antsRegistration` SyN run iteration by iteration; check it against that log (`docs/ants-parity/README.md`) and `tests/test_ants_syn_itk.py`, not by tuning.
- `fireants/losses`: the maths of each loss. Registration classes decide *which* loss is used and when.
- `fireants/interpolator` + `fused_ops/`: sampling, warp composition and affine warp. Fused CUDA ops are optional; every path has a pure-PyTorch fallback that must behave the same.
- Wrappers (orchestration only, never the source of algorithm logic): `cli/fireantsRegistration` (ANTs-like CLI), `fireants/gui`, `fireants/scripts/` (template builder, calibration harnesses, paper/dataset scripts), tutorials and docs.

## Invariants

- Preserve registration stage order, coordinate conventions, public names and canonical outputs (file names, tensor layouts, metadata) unless the task is explicitly a migration.
- Fix a bug in the module that owns the behaviour, not in a wrapper or downstream consumer.
- Keep fused and fallback implementations behaviourally aligned.
- In zebrafish work, **2P anatomy is always fixed; confocal is moving.** An ANTs output used as a teacher is a reference for scoring, never an input.
- Validate every behaviour change with the smallest relevant test (`.agents/references/validation-matrix.md`). Static reasoning alone is not validation.

Enforced by tests today: moments Z direction (`tests/test_moments_registration.py`), affine parameter/centering semantics (`tests/test_affine_semantics.py`), fused-vs-fallback parity (`tests/test_fusedops_*.py`, `tests/test_mps_*.py`), calibration-harness fixed/moving/teacher wiring (`tests/test_ants_parity_calibration.py`). Not yet enforced by a test: stage order and canonical output names in the CLI and GUI.

## Before you change…

| If you touch… | Read first | Validate with |
| --- | --- | --- |
| Image loading, spacing/origin/direction, segmentation, batching, keypoints, transform files | `.agents/references/image-transform-semantics.md` | image/keypoint tests, then a small registration test |
| Moments, rigid, affine, Greedy, SyN, optimizers, warp composition | `.agents/references/registration-stage-map.md` | matching `tests/test_*registration*.py`, `tests/test_affine_semantics.py` |
| Losses (CC, MI, MSE), masks, loss selection | `.agents/references/loss-mask-semantics.md` | loss-specific and masked tests |
| `fused_ops`, `fireants/interpolator`, `USE_FFO`, MPS/CUDA dispatch | `.agents/references/fused-ops-semantics.md` | `tests/test_fusedops_*.py`; a non-fused/CPU path where feasible |
| CLI, template builder, GUI, tutorials, paper scripts | `.agents/references/entrypoint-stage-map.md` | parser/CLI smoke, `tests/test_gui_runner.py` |
| ANTs-parity calibration or zebrafish registration tuning | `docs/ants-parity/README.md` (status, open work, gates) | the README's quantitative gates plus the smallest owner test |

## Non-obvious facts

- MPS uses stock PyTorch. Run MPS tests with `PYTORCH_ENABLE_MPS_FALLBACK=0` so that unsupported ops fail loudly. `device_aware_interpolate` routes MPS 3D trilinear resize through FireANTs' own sampler.
- `MomentsRegistration` preserves the moving image's Z direction by default (`preserve_z_direction=False` opts out). This fixed a real Z-flip bug.
- `rigid.py` (quaternion) is the current rigid implementation; `legacyrigid.py` exists only for compatibility.
- Generic-label segmentation interpolation requires fused ops; one-hot mode is the fallback.
- Default FireANTs affine (Adam, LR 0.1) diverges on zebrafish confocal-to-2P data. Deformable stages barely move without `scaledown=true` and zero warp/gradient smoothing. See `docs/ants-parity/README.md`.
- Paper/dataset scripts and template configs contain local paths and assumptions. They are not API authority.
- Several registration test fixtures hard-code CUDA, and `tests/test_moments_scaling.py` skips when its image fixtures are absent. On a Mac, select the CPU-safe tests (e.g. `pytest tests/test_moments_registration.py -k z_direction`) and say which tests could not run.

## Recording work

- Commit messages explain *why*: what was wrong, what changed, and how it was validated. There are no rolling change logs. The old ones are frozen in `docs/agent-history/` for provenance only.
- Experiment results and decisions go in the lab's wikiLogbook. At milestones, add a dated report under `docs/ants-parity/reports/` and update that README's Status and Open work sections.
- If a public API or a convention above changes, update this file or the matching `.agents/references/` doc in the same commit.
