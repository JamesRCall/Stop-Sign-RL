# DIRP: traffic-sign patch research

Code, saved evidence, and fabrication tools for illumination-dependent physical
patches. **Start with [the lab handoff](docs/LAB_HANDOFF.md)** for workflow details,
saved evidence locations, and the status of experimental extensions.

**Quick links:** [Training](train_single_stop_sign.py) ·
[Simulation](envs/stop_sign_grid_env.py) ·
[Success criteria](envs/attack_objective.py) ·
[Physical evaluation](tools/run_physical_images.py) ·
[STL exporter](tools/build_dirp_print_kits.py) ·
[Frozen patch inputs](data/patches/dirp_best_available/README.md) ·
[Paper](paper/cvpr2027/main.tex) · [Dependencies](requirements.txt)

## Install

Use **Python 3.11 or newer**. There is one dependency list: `requirements.txt`.
Install a PyTorch/torchvision build suitable for your GPU or CPU, then:

```bash
python -m venv .venv
source .venv/bin/activate                 # Linux/macOS
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

On Linux, `bash setup_env.sh` also creates a venv and installs the same list.
Dependencies cover detectors, PPO, baselines, analysis, STL export, slides, and
tests. Reproducing an older run also requires its recorded package versions,
checkpoint, normalization state, assets, and configuration; this list is not a
historical environment lockfile.

## Choose a workflow

Run commands from the repository root. Inspect `--help` before starting a GPU job.

| Task | Code shortcut | Command |
|---|---|---|
| Inventory photos without inference | [Photo evaluator](tools/run_physical_images.py) | `python tools/run_physical_images.py --inventory-only` |
| Evaluate photographs | [Photo evaluator](tools/run_physical_images.py) | `python tools/run_physical_images.py --detectors yolo11 --output runs/my_physical_eval` |
| Build the 20-file spray-mask kit | [STL exporter](tools/build_dirp_print_kits.py) | `python tools/build_dirp_print_kits.py --output runs/my_print_kit` |
| Train single-task PPO | [Training CLI](train_traffic_sign.py) | `python train_traffic_sign.py --help` |
| Evaluate a scene-conditioned policy | [Policy evaluator](tools/eval_policy.py) | `python tools/eval_policy.py --help` |
| Evaluate one frozen pattern | [Fixed-pattern evaluator](tools/eval_frozen_pattern.py) | `python tools/eval_frozen_pattern.py --help` |
| Run budget-matched comparisons | [Budgeted runner](tools/run_budgeted_comparison.py) | `python tools/run_budgeted_comparison.py --help` |
| Run FIPatch/IMPACT adaptations | [Adaptation runner](tools/run_rapid_modern_baselines.py) | `python tools/run_rapid_modern_baselines.py --help` |
| Plot saved server comparisons | [Comparison figures](tools/plot_modern_baseline_comparison.py) | `python tools/plot_modern_baseline_comparison.py --help` |

Full training and matrix runners can consume millions of detector-image queries.
They are not installation checks. Review budgets, source/target labels, scene
splits, and output directories before launching them.

Detailed instructions: [physical images](docs/PHYSICAL_IMAGE_EVALUATION.md),
[fabrication](docs/FABRICATION.md), [budgeted comparisons](docs/BUDGETED_COMPARISONS.md),
[modern adaptations](docs/RAPID_MODERN_BASELINES.md), and
[frozen-pattern protocol](docs/CERTIFICATION_PROTOCOL.md).

## Where to change the logic

| Change | Source of truth | Tests to read |
|---|---|---|
| Attack modes, localization, transform success rates | [attack_objective.py](envs/attack_objective.py) | [Objective tests](tests/test_attack_objective.py) |
| Rendering, cell/material actions, exact area, query costs | [stop_sign_grid_env.py](envs/stop_sign_grid_env.py) | [Environment tests](tests/test_traffic_sign_env.py) |
| Shared hard comparison budgets | [protocol.py](baselines/budgeted/protocol.py), [oracle](baselines/budgeted/traffic_sign_oracle.py) | [Budget tests](tests/test_budgeted_baselines.py) |
| Detector backends and label maps | [factory.py](detectors/factory.py), [class_names.py](detectors/class_names.py) | [Class-name tests](tests/test_class_names.py) |
| Fixed-mask identity and held-out evaluation | [eval_frozen_pattern.py](tools/eval_frozen_pattern.py) | [Frozen-pattern tests](tests/test_eval_frozen_pattern.py) |
| Photo labels, journals, resume, descriptive metrics | [run_physical_images.py](tools/run_physical_images.py) | [Physical pipeline tests](tests/test_physical_images.py) |
| Strict task splits and source identities | [task_manifest.py](utils/task_manifest.py) | [Manifest tests](tests/test_task_manifest.py) |
| Experimental goal/history/budget policy wrapper | [meta_env.py](patchrl/meta_env.py) | [Meta-environment tests](tests/test_meta_patch_env.py) |

The [handoff's code-reading guide](docs/LAB_HANDOFF.md#reading-the-code) explains
the main interfaces, units, and which changes require a new experiment identity.

## Where things live

```text
baselines/           grid search comparators and published-method adaptations
configs/             experiment templates and prototype configurations
data/                sign assets, sample backgrounds, physical reference captures
  patches/           five small frozen DIRP traces needed for stencil export
detectors/           common detector adapters and class-name resolution
envs/                rendering, action masks, attack predicates, amortized prototype
patchrl/             experimental compact/history-conditioned PPO components
tests/               unit tests; no detector training or weights required
tools/               evaluation, fabrication, analysis, and maintenance CLIs
utils/               manifests, materials, calibration, and statistical helpers
docs/                handoff, protocols, limitations, and workflow documentation
paper/               manuscript source, supplementary source, drafts, submitted PDFs
results/imported/    preserved server result bundles (local data; not source code)
runs/, _runs/        saved/local results, traces, logs, and historical build evidence
physical_experiment/ original 900-photo labeled physical dataset (local)
print_handoff/       current one-mask-per-model fabrication package
slides/              current corrected five-slide lab plan and its builder
artifacts/           distribution ZIPs and prepared peer image exports
_archive/            local old versions and reversible cleanup records
weights/             detector checkpoints; trained PPO policies may be server-only
```

Large local folders are ignored by Git. They are not automatically delivered by
a clone: obtain the physical dataset and experiment bundles from the lab owner.
The small [frozen patch traces](data/patches/dirp_best_available/README.md) are kept
with the source so printing does not depend on access to the Linux training host.
For saved evidence paths and missing policies, use [the handoff](docs/LAB_HANDOFF.md).

## Research contracts to preserve

- The simulator's success definitions are in
  [envs/attack_objective.py](envs/attack_objective.py). Localized alternatives must
  overlap the rendered sign; unrelated background predictions do not count.
- Query budgets count **individual detector input images**, not batches or API
  requests. Keep PPO training, search, selection, and final evaluation ledgers.
- `tools/eval_policy.py` constructs scene-dependent layouts; it does not certify
  one fixed stencil. `tools/eval_frozen_pattern.py` evaluates an immutable layout.
- Historical area numbers may count cells; current exact-area logic counts
  alpha-mask pixels. Preserve the metric/version with every result.
- Physical photo summaries currently use whole-image maximum source confidence.
  They are not automatically localized misclassification or clean-conditional ASR.
- Renderer RGB/opacity constants and synthetic calibration fixtures are not
  measurements of real fluorescent spray. See [the evidence caveats](docs/LAB_HANDOFF.md#research-status).
- Keep `train_single_stop_sign.py` and its feature-extractor class names stable:
  historical serialized PPO policies reference those import paths.

## Verification and maintenance

```bash
python -m pytest -q
python -m ruff check .
python tools/cleanup_runs.py             # cache-removal preview
python tools/cleanup_runs.py --yes       # disposable caches only
```

Some integration tests require hash-pinned external baseline source files and
their dependencies; missing optional prerequisites are reported as skips.
Do not delete `runs/` or `_runs/` as a shortcut to cleanup: they contain evidence.
The cache helper refuses research directories and outside-workspace paths.

Local move/removal records are in `_archive/cleanup_20261202/`. Practical handoff
and maintenance notes are consolidated in [LAB_HANDOFF.md](docs/LAB_HANDOFF.md).
