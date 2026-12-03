# DIRP supplementary material

Open `appendix.tex` as the main document in Overleaf and compile with pdfLaTeX.

`figures/supplementary_final/` contains the supplementary physical figures, tables,
and confidence exports. The image-level CSV contains 5,400 scores for 900 images
evaluated by six detectors. `image_id` is shared across detectors. `capture_index`
numbers the three captures within each material, lighting, UV state, and pose.
The pose-level CSV averages captures for each detector and UV state.

`data/supplementary/` contains the digital evaluation summaries and settings,
Random baseline trial records, single-color results, and physical control
comparisons. Random trial batch identifiers preserve grouping within each detector.

Run `python data/supplementary/check_physical_results.py` from the project root
with Python 3.10 or later to check capture coverage and reproduce the pose means
and physical control comparisons. The script uses the Python standard library.

`training/` contains the PPO training and policy evaluation code, rendering
assets, dependencies, and instructions for running a training example. The
physical data exports contain scores and capture conditions. Representative
physical images are shown as sign-centered crops with scene context.

`manifest.csv` lists file sizes and SHA-256 checksums for the archive payload.
