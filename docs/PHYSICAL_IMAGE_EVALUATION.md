# Re-evaluate the labeled physical photographs

Run from the repository root using your Python environment with CUDA-enabled
PyTorch, torchvision, Ultralytics, and Pillow. RT-DETR also needs Transformers,
SciPy, and timm. In that same environment, install missing RT-DETR dependencies:

```powershell
python -m pip install transformers scipy timm
```

The script defaults to `cuda:0` and fails clearly if CUDA is unavailable. It uses
the existing repository detector wrappers and local `weights/yolov8n.pt` and
`weights/yolo11n.pt`. Torchvision and RT-DETR download their pretrained weights
on first use if they are not cached. Adding Transformers after a YOLO-only run
preserves existing YOLO predictions; changes to already-used dependencies still
require a separate output directory.

Run all six detectors:

```powershell
python -u tools/run_physical_images.py
```

Run any detector or subset, keeping the same output directory to combine results:

```powershell
python -u tools/run_physical_images.py --detectors yolo8
python -u tools/run_physical_images.py --detectors yolo11
python -u tools/run_physical_images.py --detectors fasterrcnn_v2
python -u tools/run_physical_images.py --detectors fcos
python -u tools/run_physical_images.py --detectors retinanet_v2
python -u tools/run_physical_images.py --detectors rtdetr
python -u tools/run_physical_images.py --detectors yolo8,yolo11
```

Models run sequentially, with only one loaded on the GPU at a time. Default
batch size is two. Image decoding prefetches the next batch with two threads.
There is no training, repeated inference, or overlay rendering. Images are
EXIF-oriented, converted to RGB, and passed at original resolution to each
model's standard preprocessing. Numerical precision is unchanged. GPU batches
that exceed memory are split; one-image memory failures stop visibly.

## Time remaining

Before processing the full dataset, the script loads and warms up each selected
detector and times six evenly spaced images. It prints a measured total ETA and
estimated finish time in the machine's local timezone. During evaluation it
updates throughput, detector ETA, and total ETA every five seconds. The current
detector estimate updates from actual elapsed time; future detectors use their
measured benchmark rates. Loading, first-use downloads, image sizes, and GPU
contention can change the estimate. Total ETA becomes available after initial
benchmarking; downloads do not have a reliable ETA.

To get a time estimate without processing all 900 images:

```powershell
python -u tools/run_physical_images.py --estimate-only
python -u tools/run_physical_images.py --detectors yolo8 --estimate-only
```

To validate all filename labels without a GPU or model loading:

```powershell
python tools/run_physical_images.py --inventory-only
```

## Results and resuming

Default output: `runs/physical_images/`. Use `--input PATH` and `--output PATH`
for other locations. After Ctrl+C or a failure, rerun the same command: successful
image predictions are reused. Completed detectors are skipped entirely. Each
batch flushes its predictions; a truncated final JSONL record is repaired on
restart. Do not run two processes against the same output directory at once.

- `image_inventory.csv`: parsed image labels, relative paths, file sizes, timestamps.
- `label_audit.csv`: repeated condition/repeat labels and missing combinations
  in the observed factor grid. All supplied images are retained; inspect this
  audit before using aggregate results in the paper.
- `run_config.json`: input fingerprint, thresholds, device, software versions,
  inference-version/wrapper fingerprint, and local YOLO weight hashes. Changed inputs or
  inference settings require a new output directory, preventing mixed runs.
- `config_history.jsonl`: prior compatible manifests when an unused optional
  dependency is added or the original manifest format is migrated.
- `timings.json`: per-detector sample timing and load time.
- `<detector>/predictions.jsonl`: per-image confidences and all reported boxes,
  classes, and scores, written incrementally.
- `predictions.csv`: combined image-level results for all detectors already run.
- `condition_summary.csv`: confidence mean, sample SD, sample count, and fraction
  at or below 0.20 for each material/distance/angle/day-night/UV condition.
- `uv_effects.csv`: normal-minus-UV mean confidence for each matched condition,
  plus the effect after subtracting the corresponding clean-sign UV effect.

The combined CSVs refresh after each completed detector. If interrupted, rerun
to finish and refresh them. Missing normal/UV conditions are omitted from the
UV-effect table; missing clean controls leave the adjusted effect empty.

Labels follow `stop_<clean|paint|spray>_<base|UVOn>_<distance>m_<angle>_<day|night>_<repeat>__<camera>.JPG`.
`base` means UV off for that material, **not** a clean sign: material and UV state
are distinct. The current dataset contains 900 images: three materials, five
distances (1–5 m), five angles, two ambient-light settings, two UV states, and
nominally three captures per cell. The current label audit finds 897 unique
condition/repeat labels among the 900 files: one clean UV-on label appears twice,
and one paint UV-off label appears three times. Three expected labels are absent.
These images are retained and actual group counts are exported. Correct the
source labels if needed, then use a new output directory. Filename repeat numbers are not assumed to establish
paired camera exposures; UV effects are differences of condition means.

Scores are maximum stop-sign confidence anywhere in the image. A missing
reported stop sign has confidence zero at the configured reporting floor
(`--conf 0.01`). The low-confidence fraction is descriptive, not conditional
attack ASR: clean failures are retained and reported. Filename labels contain no
sign bounding boxes, so image-wide top classes are saved for inspection and are
**not** counted as sign misclassification. Saved detections support later
annotation-based localization analysis.

## Speed options

Increase GPU batch size if memory permits, using a separate output directory:

```powershell
python -u tools/run_physical_images.py --batch-size 4 --output runs/physical_batch4
```

Optional external downsampling reduces decode-to-GPU data size but can change
small-sign results. Use it for a separately labeled quick pass:

```powershell
python -u tools/run_physical_images.py --max-side 1600 --output runs/physical_quick1600
```

Original-resolution evaluation is the default. To check the runner's label,
aggregation, and restart logic without downloading models:

```powershell
python -m unittest discover -s tests -p test_physical_images.py -v
```

## View the saved results

Generate an offline interactive HTML report plus PNG/PDF figures and a summary CSV:

```powershell
python tools/visualize_physical_images.py
```

Open `runs/physical_images/report/index.html` in your browser. It includes detector,
lighting, and material filters; confidence graphs by distance and angle; UV-on
heatmaps; a confidence histogram; a summary table; searchable image-level results;
and thumbnail links to selected original photographs. Extreme examples are
explicitly labeled. The HTML report works without an internet connection.

The static PNG/PDF exports include both lighting settings and all three materials.
The source photographs are read without modification. Install `matplotlib` if it
is missing. Rerun this command after evaluating additional detectors to refresh
the report. To visualize another output directory, pass `--input PATH`.

## Publication figures for the completed six-detector study

```powershell
python tools/make_physical_publication_figures.py
```

This requires all 900 image predictions for each of the six detectors and
validates matched labels and pose coverage before exporting. Open
`runs/figures/physical_final/index.html` to review ten figure sets, each
available as vector PDF, text-preserving SVG, and 600-dpi PNG. The same folder
contains full-width day/night LaTeX tables, figure snippets with captions,
CSV source values, and a manifest recording the input hashes. Main-paper text
is not automatically changed. The folder's README explains aggregation and
the limits of the descriptive pose-bootstrap intervals.

Generate the additional appendix assets with:

```powershell
python tools/make_physical_supplement_figures.py
```

The output is `runs/figures/physical_supplement/`. It contains the matched
daytime close-ups; the five UV-on material/lighting pose matrices not already in
the core set; day/night distance and angle curves; and day/night empirical
confidence distributions. Open `index.html` to preview them. The folder also
includes all 5,400 image-level results and 900 pose-level summaries as CSV files,
with measured and 2.5x full-scale angular-size-equivalent distances. These figures
are included by `sections/08_additional_physical_results.tex` in the appendix.
The supplied daytime Clean/UV-on photo is included with the material-label
concern explicitly documented, without relabeling or altering measurements.
