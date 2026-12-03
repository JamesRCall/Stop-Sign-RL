# CVPR 2027 Overleaf project

Upload `CVPR_2027_Overleaf.zip` using **New Project > Upload Project** in Overleaf.
Set **Main document** to `main.tex` and **Compiler** to **pdfLaTeX**.
Use a current TeX Live version and recompile from scratch if switching compilers.

- `main.tex`: anonymous review paper, using the official CVPR 2027 style.
- `appendix.tex`: separate supplementary material; select this as the main document to compile the supplement, then switch back to `main.tex`.
- `llm_usage.tex`: disclosure statement; the author-review notes at the end of `main.tex` identify wording to review before submission.
- `main.bib`: paper bibliography, formatted with the official `ieeenat_fullname.bst`.

The digital results retain the original presentation, with Random recomputed from
all 50 trials per run. The physical section now uses the finalized six-detector
still-image evaluation and three revised core figures; the fourth (pose matrix)
is in the supplement. Nighttime summary results are in the main paper; daytime,
per-distance, and low-confidence tables are in the supplement. The earlier video
results are retained separately in `sections/07_earlier_driving.tex`.

Measured distances are retained on figure axes. The text and physical tables
state the 1/2.5 linear distance reduction and 2.5x full-scale angular-size
conversion (1--5 m measured corresponds to 2.5--12.5 m equivalent). Equivalent
angular size does not establish identical UV lighting or full-scale performance.
The current appendix includes daytime sign crops, distance confidence curves,
and the nighttime Spray pose matrix. Figures and measurement exports are in
`figures/supplementary_final/`.

Unicode apostrophes and en dashes use equivalent LaTeX commands for portability.
The LLM Usage Statement, references, and supplement are separate from the main
text limit. The updated source has been compiled and visually checked locally with
Tectonic 0.17.0. Recheck pagination in Overleaf after changing the TeX Live
version or compiler.

The official `cvpr.sty` and bibliography style are copied without modification
from the supplied `author-kit-CVPR2027-v1-latex` directory. The project uses the
kit's default page geometry, Times typography, review headers and line numbers.
The optional `microtype` package is suggested by the author kit. Physical figures
and tables use the saved finalized experiment results.

The current formatting was compiled with Tectonic 0.17.0 (XeTeX), using T1
Times fonts. The main text and figures fit within the first eight pages in the
local build; references continue afterward. Overleaf pdfLaTeX can produce
small differences in line breaks, so verify the final Overleaf output.

Official sources:
- https://github.com/cvpr-org/author-kit/releases/tag/CVPR2027-v1
- https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines

## Cleanup and evidence notes

The cleaned project retains exactly the 24 graphic files referenced by the main
paper and appendix, plus their required LaTeX tables and source-data manifests.
Unused figure variants and obsolete preview artifacts were moved to a backup
outside this folder. Only referenced PDF/PNG assets are included in the ZIP.

Nonprinting author comments at the end of `main.tex` record additional supporting
analyses and their limitations. `evidence/repository_audit.json` contains exact
values and hashes of the repository artifacts used to compute them. These notes
are not inserted as new claims in the rendered paper and are not new experiments.
The area-cap and disclosure qualifications remain for author review.

## Formatting-only revision

The digital table and example image grid share a tightly spaced, vertically
centered row. Physical plots use column layouts so they stay near their text;
physical tables use the full available width. Float-page spacing no longer
stretches figures apart, and the references begin after all main-paper figures.
The figure-heavy physical supplement uses full-width content in source order.
The official cvpr.sty, document margins, and main text fonts are unchanged.
Prose, captions, algorithm wording, and numerical table entries were verified
against the pre-formatting source in all 17 content TeX files.

## Recent references

Six verified 2025--2026 references were added in the introduction and related
work: FIPatch, ARP, targeted near-infrared evasion, LIMA, CamPI, and SAPatch.
Prose edits clarify the closest prior work and DIRP's gradient-free construction;
figures, tables, results, and other sections were retained. Primary source URLs
and citation locations are recorded in
`evidence/recent_references_2025_2026.json`. The updated local build retains all
main text and figures within eight pages, with references starting on page nine.

## Supplementary material

Select `appendix.tex` as the Main document to build the supplement PDF. The
companion review ZIP contains anonymized measurement exports, digital results,
the physical data checker, and training source.
