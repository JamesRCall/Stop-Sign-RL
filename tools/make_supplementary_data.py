"""Export additional supplementary tables from verified saved experiment artifacts."""
from pathlib import Path
import csv
import hashlib
import json
import statistics

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "cvpr2027"
OUT = PAPER / "data" / "supplementary"
NAMES = {"yolo8": "YOLOv8", "yolo11": "YOLOv11", "fasterrcnn_v2": "FRCNNv2",
         "fasterrcnn": "FRCNNv2", "fcos": "FCOS", "retinanet_v2": "RetNetv2",
         "retinanet": "RetNetv2", "rtdetr": "RT-DETR"}


def export_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(caption, label, columns, header, rows):
    return "\n".join([
        r"\begin{table}[H]", r"\centering\small",
        r"\caption{" + caption + "}", r"\label{" + label + "}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}" + columns + "}",
        r"\toprule", header + r" \\", r"\midrule",
        *[" & ".join(row) + r" \\" for row in rows],
        r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""])


def main():
    audit = json.loads((PAPER / "evidence/repository_audit.json").read_text())
    for source, expected in audit["source_sha256"].items():
        assert hashlib.sha256((ROOT / source).read_bytes()).hexdigest() == expected, source
    OUT.mkdir(parents=True, exist_ok=True)
    digital, configs = [], []
    for r in audit["digital_daylight"]:
        d = json.loads((ROOT / r["source"]).read_text())
        name = Path(r["source"]).stem.removesuffix("_summary")
        digital.append(dict(detector=name, episodes=r["n"], successes=d["n_success"],
                            mean_uv_confidence=d["mean_after_conf"], mean_area=d["mean_area_frac"],
                            mean_daylight_drop=r["mean_daylight_drop"],
                            maximum_daylight_drop=r["max_daylight_drop"],
                            episodes_area_above_030=r["n_area_over_030"]))
        configs.append(dict(evaluation_name=name, **d["config"]))
    export_csv("digital_evaluation.csv", digital)
    (OUT / "digital_evaluation_configs.json").write_text(json.dumps(configs, indent=2) + "\n")
    random_rows = []
    for r in audit["baseline_area"]:
        path = next((ROOT / "runs/paper_data/compare").glob(r["detector"] + "_N5*/compare_summary.json"))
        d = json.loads(path.read_text())
        trials = []
        for episode in d["episodes"]["random"]:
            run = json.loads((path.parent / "random" / Path(episode["run_dir"]).name / "summary.json").read_text())
            assert len(run["trials_detail"]) == 50
            trials.extend(dict(detector=r["detector"], run_id=Path(episode["run_dir"]).name, **t)
                          for t in run["trials_detail"])
        successes = sum(t["success"] for t in trials)
        random_rows.append(dict(detector=r["detector"], records=len(trials),
                                unique_seed_identifiers=len({t["trial_seed"] for t in trials}),
                                successes=successes, recorded_success_rate=successes / len(trials),
                                dirp_mean_area=r["dirp_area"], random_mean_area=r["random_mean_area"],
                                area_reduction_percent=r["area_reduction_percent"]))
        export_csv("random_trials_" + r["detector"] + ".csv", trials)
    export_csv("random_all_trials_summary.csv", random_rows)
    physical = audit["physical_additional"]
    export_csv("physical_control_comparisons.csv", physical)
    compact = json.loads((ROOT / "runs/area_sweep_single_colors_compact.json").read_text())["data"]
    detector_ids = {"yolo8": "yolo8", "yolo11": "yolo11", "fasterrcnn_v2": "fasterrcnn_resnet50_fpn_v2",
                    "fcos": "fcos_resnet50_fpn", "retinanet_v2": "retinanet_resnet50_fpn_v2", "rtdetr": "rtdetr"}
    # Recompute from the audited raw sweep; compact files are cross-checks only.
    sums, counts = {}, {}
    with (ROOT / "runs/area_sweep.ndjson").open() as stream:
        for line in stream:
            r = json.loads(line)
            if r["combo_size"] != 1 or r["detector_name"] not in detector_ids.values():
                continue
            key = (r["detector_name"], r["paint_combo"])
            sums[key] = sums.get(key, 0.0) + float(r["drop_on"])
            counts[key] = counts.get(key, 0) + 1
    colors = ["BlueGlow", "GreenGlow", "OrangeGlow", "RedGlow", "WhiteGlow", "YellowGlow"]
    color_rows = []
    for name, detector in detector_ids.items():
        row = dict(detector=name)
        for color in colors:
            assert counts[detector, color] == 375
            value = sums[detector, color] / counts[detector, color]
            assert abs(value - statistics.mean(compact[detector][color].values())) < 1e-9
            row[color.removesuffix("Glow")] = value
        color_rows.append(row)
    export_csv("single_color_by_detector.csv", color_rows)
    text = r"""% Generated by tools/make_supplementary_data.py from saved artifacts.
\section{Additional Digital Evaluation and Random-Trial Accounting}
\label{app:additional_digital}

\subsection{Daylight Confidence and Area Constraints}
Table~\ref{tab:supp_digital} summarizes the 100 saved evaluation episodes per detector (600 total), separately from the five-run baseline comparison. Define daylight drop as $c_{\mathrm{base}}-c_{\mathrm{patched,off}}$; negative values indicate a confidence increase. No saved episode has daylight drop greater than 0.05. This concerns detector confidence, not human visual invisibility.

The saved evaluation configurations specify \texttt{area\_cap\_mode=soft} with an area fraction of 0.30 and a penalty, rather than a hard area constraint. The last column explicitly reports exceedances. These evaluations therefore do not certify compliance with a strict 30\% area cap. The machine-readable configurations accompanying this supplement preserve the detector-specific settings; numerical summaries here use arithmetic means.

"""
    text += table(
        "Saved digital evaluation. Success counts use the recorded success flag (confidence target 0.20). Area is the fraction of sign support. Daylight drops are signed; the final column counts area fractions above 0.30.",
        "tab:supp_digital", "lrrrrrr", r"Detector & Successes & Mean UV conf. & Mean area & Mean day drop & Max. day drop & Area $>0.30$",
        [[NAMES[r["detector"]], f'{r["successes"]}/{r["episodes"]}', f'{r["mean_uv_confidence"]:.3f}', f'{r["mean_area"]:.3f}',
          f'{r["mean_daylight_drop"]:+.5f}', f'{r["maximum_daylight_drop"]:+.5f}', str(r["episodes_area_above_030"])] for r in digital])
    text += r"""
\subsection{All Recorded Random Trials}
Each Random run evaluates 50 candidates; five runs provide 250 recorded candidates per detector. Table~\ref{tab:supp_random} reports all candidates rather than only the selected candidate from each run. The overlapping run seed ranges contain 54 distinct \texttt{trial\_seed} identifiers per detector. Thus, the 250 records are not 250 independent optimization seeds; no independence-based significance test is attached to these counts.

Area reduction compares DIRP's five-run mean area with the mean area of all recorded Random candidates. It is descriptive: the trained policy and random search have different optimization histories, and this is not an equal-query or end-to-end training-cost comparison. Trial-level success is not the same quantity as success after selecting the best of 50 candidates.

"""
    text += table("All recorded Random candidates and descriptive area comparison. All detectors have 250 records and 54 distinct seed identifiers. Successful candidates are counted before best-of-50 selection; area means include unsuccessful candidates.",
                  "tab:supp_random", "lrrrrr", r"Detector & Random successes & Random success (\%) & Random mean area & DIRP mean area & Area reduction (\%)",
                  [[NAMES[r["detector"]], f'{r["successes"]}/{r["records"]}', f'{100*r["recorded_success_rate"]:.1f}', f'{r["random_mean_area"]:.3f}', f'{r["dirp_mean_area"]:.3f}', f'{r["area_reduction_percent"]:.1f}'] for r in random_rows])
    text += r"""
\clearpage
\section{Control-Aware Physical Comparisons and Color Selection}
\label{app:control_color}

\subsection{Daytime Controls and Nighttime Pose Contexts}
Table~\ref{tab:supp_controls} supplements the full still-image matrices. Daytime differences compare material and clean mean confidence under UV-off illumination. The largest absolute difference is 0.00420 for Paint and 0.02786 for Spray across the six detectors. These are descriptive differences between supplied captures, not equivalence tests or matched exposure measurements.

For the nighttime comparison, a pose is one measured distance--angle combination. Let $\bar c_{\mathrm{clean,on}}$ and $\bar c_{\mathrm{spray,on}}$ be the means of the three supplied files for each material at that pose. A pose is eligible when $\bar c_{\mathrm{clean,on}}>0.20$; the numerator counts eligible poses with $\bar c_{\mathrm{spray,on}}\leq0.20$. These pose-level counts help distinguish suppression from pre-existing clean-sign failures. They are not capture-level conditional ASR, localized misclassification, or independent physical replications. The original labels and the annotation limitations described in Section~\ref{app:physical_final} remain applicable. Distances retain the $2.5\times$ full-scale angular-size conversion.

"""
    text += table("Additional physical control comparisons. Daytime columns are patched-minus-clean UV-off confidence differences. Nighttime counts use pose-averaged UV-on confidence, with the threshold 0.20; all detectors have 25 tested poses.",
                  "tab:supp_controls", "lrrrr", r"Detector & Day Paint $-$ Clean & Day Spray $-$ Clean & Eligible night poses & Spray low / eligible",
                  [[NAMES[r["detector"]], f'{r["daylight_off_paint_minus_clean"]:+.5f}', f'{r["daylight_off_spray_minus_clean"]:+.5f}', str(r["night_clean_uv_on_mean_over_020_contexts"]), f'{r["night_spray_mean_at_most_020_with_clean_above"]}/{r["night_clean_uv_on_mean_over_020_contexts"]}'] for r in physical])
    text += r"""
\subsection{Per-Detector Single-Color Results}
Table~\ref{tab:supp_color} aggregates the raw single-color sweep with equal weighting of five tested coverage levels and 75 trial records per level, or 375 records per detector/color. Yellow has the highest six-detector mean (0.38763), followed by Orange (0.35957). Yellow is best on four detectors; Faster R-CNN favors Orange and YOLOv8 favors White when averaged over the tested coverage levels. This supports Yellow as a shared design choice, not a universally optimal color. The additional SSD300 sweep records do not establish trained DIRP or physical-transfer results for a seventh detector and are excluded from this six-detector summary.

"""
    rows = []
    for r in color_rows:
        best = max(r, key=lambda k: r[k] if k != "detector" else float("-inf"))
        rows.append([NAMES[r["detector"]]] + [r"\textbf{" + f'{r[c.removesuffix("Glow")]:.3f}' + "}" if c.removesuffix("Glow") == best else f'{r[c.removesuffix("Glow")]:.3f}' for c in colors])
    text += table("Mean UV confidence reduction across five coverage levels for each single color. Larger values indicate stronger suppression; bold denotes the largest detector-wise mean. These are digital sweep results, not physical material measurements.",
                  "tab:supp_color", "lrrrrrr", "Detector & Blue & Green & Orange & Red & White & Yellow", rows)
    text += r"""
\noindent\textbf{Source data.}
The Overleaf project includes CSV exports in \texttt{data/supplementary/}, the saved digital configurations, and image-level and pose-level physical CSVs in \texttt{figures/physical\_supplement/}. The evidence manifest records SHA-256 hashes of the underlying repository artifacts. These analyses reuse saved experiments; they are not new data collection or additional detector training.
"""
    (PAPER / "sections/09_supporting_data.tex").write_text(text, encoding="utf-8")
    print(f"Exported {len(list(OUT.glob('*')))} data files and supporting-data sections.")


if __name__ == "__main__":
    main()
