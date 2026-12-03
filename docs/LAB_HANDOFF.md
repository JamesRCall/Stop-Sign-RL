# Lab handoff

## First hour

1. Read [the root README](../README.md) and the research-status section below.
2. Create a Python 3.11+ environment and install `../requirements.txt` from the
   repository root. It is the only maintained dependency list.
3. Run `python -m pytest -q`. Tests verify software contracts, not the paper's ASR.
4. Run `python tools/run_physical_images.py --inventory-only --output runs/my_inventory`.
   This checks local photo labels without loading detectors. If the lab dataset
   is not installed, obtain it; do not substitute synthetic pictures.
5. Pick one workflow and a new output directory. Record the command, Git revision,
   interpreter/package versions, seeds, thresholds, and inputs before a long run.

## Code map: follow the data

```text
train_traffic_sign.py -> train_single_stop_sign.py
                         |
                         v
                 envs/stop_sign_grid_env.py
                 rendering / grid / material / action / query ledger
                         |
                         v
                 envs/attack_objective.py <-> detectors/factory.py + adapters
                 localized success           model outputs / class maps

saved cell trace -> tools/build_dirp_print_kits.py -> four STL quadrants/model
physical photos  -> tools/run_physical_images.py  -> predictions + audit tables
saved predictions -> tools/*physical*figures.py    -> descriptive figures
```

The physical-photo path is separate from the simulation path. Do not copy the
simulator's ROI/eligibility claims onto unannotated photographs.

## Reading the code

Start at the CLI for your task, then follow its shared boundaries. Comments and
docstrings describe assumptions and invariants rather than narrating every line.

| Boundary | Important symbols and contract |
|---|---|
| [Objective](../envs/attack_objective.py) | `summarize_detection`: xyxy boxes in full-image pixels; `aggregate_metrics`: average outcomes separately from scores; `attack_success`: attack-rate predicate only |
| [Simulator](../envs/stop_sign_grid_env.py) | `reset`: matched scene and clean references; `step`: one material/cell edit; `joint_success_components`: adds eligibility/day/area checks; `next_step_detector_query_cost`: image count before inference |
| [Comparison budget](../baselines/budgeted/protocol.py) | `BudgetedEvaluator.evaluate`: reject infeasible proposals before querying; charge observed spending even on backend failures; group IDs prevent multiple materials on one cell |
| [Candidate oracle](../baselines/budgeted/traffic_sign_oracle.py) | `exact_material_limit`: integer alpha-pixel cap; `environment_objective_score`: complete-candidate reward, not a policy action-history return |
| [Modern oracle](../baselines/modern/oracle.py) | `RecordingDetector`, `AttackOracle`: explicitly preserve the older adaptation protocol; do not assume equivalence to the budgeted/localized oracle |
| [Policy features](../train_single_stop_sign.py) | `TrafficSignFeatureExtractor`: checkpoint-compatible class path; normalization state must accompany the selected policy |
| [Physical evaluator](../tools/run_physical_images.py) | `inventory`, `audit_labels`, `read_journal`, `config_differences`: label audit, interruption repair, and prediction reuse without altering source photos |
| [Fabrication](../tools/build_dirp_print_kits.py) | `alpha_geometry`: image-down to CAD-up coordinates; `patch_geometry`: row-major cells; `make_mesh`: installed/print orientation; `generate`: checks and 20-file packaging |
| [Experiment metadata](../utils/experiment_manifest.py) | `file_record`, `build_experiment_manifest`: hashes, versions, and explicit missing inputs; paths alone do not prove local availability |
| [Prototype meta-policy](../patchrl/meta_env.py) | `action_masks`: connected hard-budget additions plus STOP; `step`: bounded potential-difference reward; [callbacks](../patchrl/callbacks.py) use lifetime query counts |

### Units and terms

- A **detector query** is one input image. One batch can spend many queries.
- A simulator box is **xyxy in full-frame pixels**. A grid cell ID is a
  row-major index in the declared grid, not an image pixel or compact list offset.
  Palette action tokens add a separate material index; use the environment decoder.
- A material budget counts **painted alpha-mask pixels**. Older cell-count area
  fractions must retain their historical metric label.
- A fabrication dimension is **millimeters**. Image Y grows downward; CAD Y
  grows upward. Assembly labels refer to the installed paint-side view.
- A dense reward/potential measures progress. Joint success, clean eligibility,
  daylight preservation, and area feasibility are separate predicates.

### Changes and reproducibility

Detector-adapter source bytes participate in physical-run resume fingerprints.
Even a comment-only edit to those files changes that identity; use a new output
directory or review the compatibility contract explicitly. This commenting pass
therefore leaves adapter files byte-for-byte unchanged and documents them here.
The physical evaluator separately uses `INFERENCE_VERSION` to version actual
preparation/scoring changes. Do not bump it merely for explanatory comments.

The source comments added in this pass do not change thresholds, rewards,
actions, detector calls, random seeds, or stored trace selection. Executable AST
fingerprints (excluding docstrings) are checked before/after the pass, alongside
the relevant unit suite. Keep the same discipline for future maintenance.

## Physical-image evaluation

Dataset: `physical_experiment/stop_clean`, `stop_paint`, `stop_spray`; 900 supplied
filename-labeled files. The [detailed guide](PHYSICAL_IMAGE_EVALUATION.md) covers
filename syntax, model choices, decoding, batching, resumption, and audits.

```bash
python tools/run_physical_images.py --inventory-only --output runs/my_inventory
python tools/run_physical_images.py --detectors yolo11 --estimate-only --output runs/my_physical_eval
python tools/run_physical_images.py --detectors yolo11 --output runs/my_physical_eval
```

The default device is `cuda:0`; use `--device cpu` if appropriate. First use of
torchvision/RT-DETR may download weights. Inference caches are tied to image
fingerprints, inference settings, package versions, and source/wrapper hashes.
Never merge incompatible predictions or launch concurrent writers on one output.

Preserved physical-result directories include:

- `runs/physical_images/`: original saved inference outputs.
- `runs/physical_images_corrected_20261115/`: intermediate corrected run.
- `runs/physical_images_replacements_20261115/`: replacement-image run.
- `runs/physical_images_replacements_validated_20261115/`: later validated run.

Inspect each `run_config.json`, `image_inventory.csv`, `label_audit.csv`, and
`predictions.csv` before selecting a version. Do not combine revisions as extra
replicates. Earlier photo archives deliberately remain because some contain
different original bytes/labels from the current extraction.

Generate review figures into a new output, not over the submitted paper:

```bash
python tools/visualize_physical_images.py --input runs/physical_images_replacements_validated_20261115 --output runs/peer_physical_review
python tools/make_physical_publication_figures.py --input runs/physical_images_replacements_validated_20261115 --output runs/peer_publication_review
```

Whole-image low-confidence rates are descriptive. Ground-truth sign boxes and
matched clean eligibility are necessary to claim localized/conditional ASR.
Preserve failures, negative UV effects, and pose/sample denominators.

The cleanup-time inventory found five label-audit rows: one missing/duplicated
daytime clean UV-on repeat at 2 m/+10 degrees, and missing/duplicated nighttime
paint UV-off repeats at 1 m/-20 degrees. The photos were retained unchanged.
Rerun the inventory for exact filenames and inspect the existing correction/run
manifests before treating the numeric repeat suffix as an independent capture.

## Fabrication

See [FABRICATION.md](FABRICATION.md). The five frozen source traces in
`data/patches/dirp_best_available/` produce one mask per model, four quadrants each.
YOLO8 is excluded. Print-size, bridge, border, and unmeasured-hole qualifications
are part of the experiment, not cosmetic details.

```bash
python tools/build_dirp_print_kits.py --output runs/my_print_kit
```

This exports a folder and ZIP, checks all meshes, and performs no inference.
Keep source traces immutable; explicitly use `--discover-saved-runs` if the study
lead approves selecting a different set from a newly available result pool.

## Training and simulation

The original implementation lives in `train_single_stop_sign.py`. The generic
`train_traffic_sign.py` CLI delegates to it and preserves checkpoint import paths.
Its CNN consumes a sign crop plus mask; it is not the newer history-conditioned
`patchrl` policy.

```bash
python train_traffic_sign.py --help
python tools/eval_policy.py --help
python tools/eval_frozen_pattern.py --help
```

Start with a short, explicitly budgeted development run, not a full detector
matrix. Match the sign assets, source/target class map, material palette, grid,
detector settings, and normalization state. A speed-value target requires a
checkpoint with that value in its label map; default COCO weights do not supply
speed-limit-value classes.

Historical PPO checkpoint and VecNormalize paths are recorded in saved summaries
under `runs/paper_data/`. The trained paper policies are not all present locally;
request the exact referenced pairs from the Linux host. Small smoke checkpoints
in `_runs/` are not replacements. Preserving the old Python module/class names
is necessary for deserialization. Do not load untrusted pickle/checkpoint files.

`train_amortized.py`, the matrix runners, and `patchrl/` are research extensions
with separate assumptions. `patchrl/` has tested components but no integrated
training CLI. Do not describe them as the method that produced the historical
paper tables. The legacy support-batch/dual path can be expensive and unstable;
its launchers are not recommended as unattended first-run defaults.

## Baselines

- `baselines/budgeted/` and `tools/run_budgeted_comparison.py` implement explicit
  detector-image and pixel-area budgets. Start with
  [BUDGETED_COMPARISONS.md](BUDGETED_COMPARISONS.md).
- `baselines/modern/` adapts pinned upstream FIPatch/IMPACT kernels to this
  detector/renderer protocol. See [RAPID_MODERN_BASELINES.md](RAPID_MODERN_BASELINES.md).
  They are adaptations, not interchangeable reproductions of the original papers.
- `baselines/random_grid/` and `greedy_grid/` preserve historical comparison paths.

Preserved server bundles are under `results/imported/`, especially
`modern_baselines_v3_results/runs/modern_baselines_v3_rgb/`. Their internal files
were not rewritten. The initial run, v3 run, angle sweep, and all-cells run are
different protocols; keep them separate. Model-specific metrics and accounting
caveats are in [the evidence inventory](DIRP_EVIDENCE_AND_BASELINE_SCOPE_20261116.md).

## Paper and submitted artifacts

- `paper/cvpr2027/`: main LaTeX, bibliography, appendix, referenced figures/data.
- `paper/supplementary/`: separately packaged supplement source.
- `paper/submissions/`: retained submitted PDF snapshots.
- `paper/drafts/`: earlier editable experiment sections and change notes.
- `artifacts/exports/`: unique original data/code/paper ZIPs and checksum sidecars.
- `artifacts/peer_exports/`: prepared clean/day and night image selections.

Compile the LaTeX inside its own folder, following `paper/cvpr2027/README.md`.
Do not regenerate source tables/figures over a submitted version before review.
`tools/audit_cvpr_repository_evidence.py` defaults to a report in `runs/audits/`;
`--annotate-paper` is an explicit opt-in to editing author-only TeX comments.

## Before handing work to another peer

Provide the exact command, new output folder, Git diff/revision, input hashes,
model/checkpoint and normalization identities, and any missing local data. State
whether the result is a unit test, simulation, frozen-pattern evaluation, or
physical measurement. Check the metric definition and denominator before
updating a paper table. Run tests and lint after code changes. Keep secrets and
local `Ultralytics/` settings out of commits.

## Research status

| Component | Status / boundary |
|---|---|
| Original single-task DIRP | Implemented with saved historical evaluations; keep checkpoint import paths and normalizers |
| Physical-photo evaluator | Saved predictions for six detectors; whole-image confidence does not establish localized/conditional ASR |
| Frozen-pattern evaluator and budgeted comparators | Implemented/tested; their stricter contracts do not retroactively change old measurements |
| FIPatch/IMPACT adapters | Saved server runs; adaptations differ from native methods and have separate protocol revisions |
| Five-model print kit | Recoverable traces, border/support modifications; mounting-hole geometry unmeasured |
| Amortized/CVaR/risk extensions | Prototype contracts; synthetic calibration and passing tests are not empirical validation |
| `patchrl/`, `configs/pilot.json`, `configs/paper.json` | Experimental components/configuration, with no complete integrated trainer; not original paper evidence |

The original studies include soft area caps and mean-confidence criteria.
Preserve those definitions when reporting historical numbers; use
[the evidence inventory](DIRP_EVIDENCE_AND_BASELINE_SCOPE_20261116.md) for details.
Renderer constants are not measured fluorescence calibration.

The active stencil is 12 inches wide. Old planning slides considered alternative
scale assumptions; measure the actual sign before choosing camera distances.
1/16 area means 1/4 width. Angular matching does not reproduce flashlight
irradiance or full-size driving optics.

## Less common tools and maintenance

Unified single-image inspection: `tools/debug_detector_image.py`. Simulation
step-through: `tools/debug_grid_env.py`. Area/color and old video analyses retain
their descriptive `area_sweep_*`, `plot_real_world_*`, `tabulate_real_world_*`,
and `replay_*` names in `tools/`. The historical generic stencil exporter is
`tools/export_replica_stencil.py`; the current handoff uses the five-model builder.

Install all maintained dependencies from `requirements.txt`; do not add another
environment list. Explain units, coordinate frames, success predicates, and
detector-image query counting where they enter the code. Preserve policy
module/class names. Run tests and static checks after code changes.

The cleanup moved manuscripts to `paper/`, server bundles to
`results/imported/`, and distribution archives to `artifacts/exports/`.
`_archive/cleanup_20261202/moves.csv` records old/new paths. The duplicate audit
JSON and removal CSV in that folder record seven discarded ZIPs whose payloads
were verified byte-for-byte against retained extractions. Three older photo
archives differed and remain. Raw data, runs, and weights were not wiped.

To recover a moved item, consult the CSV and restore that specific path only if
the old destination is vacant. Removed duplicate ZIP payloads remain in their
extracted folders; ZIP compression metadata need not reproduce identically.
Deleted tracked boilerplate remains available in Git history.
