#!/usr/bin/env python3
"""Generate reproducible publication figures for the six-detector physical study."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.visualize_physical_images import read_results
from tools.run_physical_images import audit_labels

DETECTORS = ("yolo8", "yolo11", "fasterrcnn_v2", "fcos", "retinanet_v2", "rtdetr")
NAMES = ("YOLOv8", "YOLOv11", "FRCNNv2", "FCOS", "RetNetv2", "RT-DETR")
MATERIALS = ("clean", "paint", "spray")
LIGHTING = ("day", "night")
STATES = ("off", "on")
COLORS = ("#6B7280", "#0072B2", "#D55E00")
DISTANCES = (1., 2., 3., 4., 5.)
ANGLES = (-20., -10., 0., 10., 20.)
POSES = tuple((d, a) for d in DISTANCES for a in ANGLES)
WIDTH = 7.0  # Two-column figure width in inches; no paper style/margin changes.


def configure_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 9,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": .6, "lines.linewidth": 1.25,
        "lines.markersize": 3.2, "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
        "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600,
    })


def collect(rows, threshold):
    """Keep all captures; reduce within each of the 25 matched pose settings."""
    by_detector = defaultdict(dict)
    buckets = defaultdict(list)
    correction_file = ROOT / "paper/cvpr2027/evidence/physical_label_corrections.json"
    excluded = {r["image"] for r in json.loads(correction_file.read_text())["corrections"]} if correction_file.exists() else set()
    missing_keys = set()
    excluded_count = 0
    for r in rows:
        if r["detector"] not in DETECTORS:
            raise ValueError(f"Unexpected detector: {r['detector']}")
        if r["image"] in by_detector[r["detector"]]:
            raise ValueError(f"Duplicate prediction: {r['detector']} / {r['image']}")
        if not np.isfinite(r["stop_confidence"]) or not 0 <= r["stop_confidence"] <= 1:
            raise ValueError(f"Invalid confidence: {r['image']}")
        by_detector[r["detector"]][r["image"]] = r
        key = tuple(r[k] for k in ("detector", "lighting", "material", "uv_state", "distance_m", "angle_deg"))
        if r["image"] in excluded:
            missing_keys.add(key)
            excluded_count += 1
            continue
        buckets[key].append(float(r["stop_confidence"]))
    expected = set(by_detector[DETECTORS[0]])
    if len(expected) != 900:
        raise ValueError(f"Expected 900 completed images per detector, found {len(expected)}")
    for detector in DETECTORS:
        if set(by_detector[detector]) != expected:
            raise ValueError(f"Incomplete or mismatched image set for {detector}")
        for image, r in by_detector[detector].items():
            base = by_detector[DETECTORS[0]][image]
            for key in ("lighting", "material", "uv_state", "distance_m", "angle_deg", "repeat"):
                if r[key] != base[key]:
                    raise ValueError(f"Mismatched labels for {image}: {key}")
    shape = (6, 2, 3, 2, 25)
    confidence, low, counts = np.empty(shape), np.empty(shape), np.empty(shape, dtype=int)
    for di, detector in enumerate(DETECTORS):
        for li, lighting in enumerate(LIGHTING):
            for mi, material in enumerate(MATERIALS):
                for ui, uv in enumerate(STATES):
                    for pi, (distance, angle) in enumerate(POSES):
                        values = buckets.get((detector, lighting, material, uv, distance, angle), [])
                        if not values:
                            if (detector, lighting, material, uv, distance, angle) in missing_keys:
                                confidence[di, li, mi, ui, pi] = np.nan
                                low[di, li, mi, ui, pi] = 0.0
                                counts[di, li, mi, ui, pi] = 0
                                continue
                            raise ValueError(f"Missing pose cell: {detector} / {lighting} / {material} / UV {uv} / {distance}, {angle}")
                        confidence[di, li, mi, ui, pi] = np.mean(values)
                        low[di, li, mi, ui, pi] = np.mean(np.asarray(values) <= threshold)
                        counts[di, li, mi, ui, pi] = len(values)
    if sum(counts.ravel()) != len(rows) - excluded_count:
        raise ValueError("Unexpected extra conditions outside the declared pose grid")
    return confidence, low, counts, list(by_detector[DETECTORS[0]].values())


def bootstrap_effects(confidence, samples=5000, seed=2027):
    """Resample matched poses, preserving all material/state/detector contrasts."""
    delta = confidence[:, :, :, 0, :] - confidence[:, :, :, 1, :]
    adjusted = delta - delta[:, :, :1, :]
    indices = np.random.default_rng(seed).integers(0, len(POSES), (samples, len(POSES)))
    replicates = adjusted[..., indices].mean(axis=-1)
    return delta, adjusted, np.quantile(replicates, [.025, .975], axis=-1)


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_figure(fig, output, name, caption, figures):
    for suffix in ("pdf", "png", "svg"):
        fig.savefig(output / f"{name}.{suffix}", bbox_inches="tight", pad_inches=.025,
                    metadata={"Creator": "Matplotlib"} if suffix == "pdf" else None)
    plt.close(fig)
    figures.append(dict(name=name, caption=caption))
    print(f"Exported {name}", flush=True)


def annotated_matrix(ax, values, norm, cmap, percent=False, fontsize=7):
    image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    for (y, x), value in np.ndenumerate(values):
        r, g, b, _ = image.cmap(norm(value))
        text_color = "white" if .2126*r+.7152*g+.0722*b < .48 else "#111827"
        # Avoid printing a negative zero after rounding near-zero effects.
        display_value = 0.0 if abs(value) < .005 else value
        label = f"{100*value:.0f}%" if percent else f"{display_value:.2f}"
        ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, color=text_color)
    ax.set_xticks(np.arange(values.shape[1]+1)-.5, minor=True)
    ax.set_yticks(np.arange(values.shape[0]+1)-.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=.8)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def overview(confidence, low, output, figures, threshold):
    for values, name, percent, bar_label, cmap in [
        (confidence.mean(-1), "confidence_overview", False, "Mean stop-sign confidence", "Blues_r"),
        (low.mean(-1), "low_confidence_overview", True, f"Fraction with confidence ≤ {threshold:g}", "Blues"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), layout="constrained")
        for li, ax in enumerate(axes):
            image = annotated_matrix(ax, values[:, li].reshape(6, 6), Normalize(0, 1), cmap, percent)
            ax.set(yticks=range(6), yticklabels=NAMES,
                   xticks=range(6), xticklabels=[f"{m.title()}\nUV {u}" for m in MATERIALS for u in STATES],
                   title=f"({chr(97+li)}) {LIGHTING[li].title()}")
        fig.colorbar(image, ax=axes, shrink=.87, pad=.02, aspect=25, label=bar_label)
        caption = (
            "Physical still-image evaluation across six detectors under daytime and nighttime lighting. "
            "Each entry averages 25 distance–angle settings (1–5 m; −20° to +20°), using all three supplied captures per setting and UV state. "
            + (f"Entries show the fraction of captures with image-wide stop-sign confidence at or below {threshold:g}; this descriptive low-confidence rate includes clean detection failures and is not conditional attack ASR."
               if percent else "Entries show mean image-wide stop-sign confidence. UV-off and UV-on results are reported for the clean sign and both physical patch materials; the common scale permits direct comparisons.")
        )
        save_figure(fig, output, name, caption, figures)


def effect_plot(adjusted, intervals, output, figures):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.65), sharey=True, layout="constrained")
    means = adjusted.mean(-1)
    lo = min(-.12, float(intervals[:, :, :, 1:].min())-.025)
    hi = max(.65, float(intervals[:, :, :, 1:].max())+.025)
    for li, ax in enumerate(axes):
        ax.axhline(0, color="#4B5563", linewidth=.7)
        ax.grid(axis="y", color="#E5E7EB", linewidth=.5)
        for mi, material in enumerate(MATERIALS[1:], 1):
            x = np.arange(6) + (-.13 if mi == 1 else .13)
            y = means[:, li, mi]
            lower, upper = intervals[:, :, li, mi]
            ax.errorbar(x, y, yerr=np.array([np.maximum(0, y-lower), np.maximum(0, upper-y)]),
                        fmt="o" if mi == 1 else "s", capsize=2, linewidth=1,
                        markersize=3.5, color=COLORS[mi], label=material.title(), zorder=3)
        ax.set(xticks=range(6), xticklabels=NAMES, title=f"({chr(97+li)}) {LIGHTING[li].title()}",
               ylim=(lo, hi), xlim=(-.6,5.6))
        ax.tick_params(axis="x", labelrotation=30)
    axes[0].set_ylabel("Clean-adjusted confidence reduction")
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc="upper center",
               bbox_to_anchor=(.53,1.08), ncol=2)
    save_figure(fig, output, "control_adjusted_effects",
                "UV-induced confidence reduction after subtracting the clean-sign UV effect under the same lighting and pose. "
                "Positive values indicate a larger UV-induced reduction for the patch than for the clean sign. "
                "Points average the 25 evaluated distance–angle settings; whiskers are descriptive 95% percentile intervals from 5,000 matched-context bootstrap resamples. "
                "Each resample preserves the material/state/detector contrasts within a pose and retains all captures within that pose. "
                "Intervals characterize variation over the evaluated poses, not independent physical runs or independently fabricated patches.", figures)


def confidence_curves(confidence, output, figures, threshold):
    for field in ("distance", "angle"):
        for li, lighting in enumerate(LIGHTING):
            fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.8), sharex=True, sharey=True)
            for di, ax in enumerate(axes.ravel()):
                for mi, material in enumerate(MATERIALS):
                    for ui, uv in enumerate(STATES):
                        pose_grid = confidence[di, li, mi, ui].reshape(5, 5)
                        y = np.nanmean(pose_grid,axis=1 if field == "distance" else 0)
                        x = DISTANCES if field == "distance" else ANGLES
                        ax.plot(x, y, color=COLORS[mi], linestyle="--" if ui == 0 else "-",
                                marker="o" if ui == 1 else None, alpha=.85 if ui == 0 else 1)
                ax.axhline(threshold, color="#9CA3AF", linestyle=":", linewidth=.65)
                ax.grid(axis="y", color="#E5E7EB", linewidth=.45)
                ax.set(title=f"({chr(97+di)}) {NAMES[di]}", ylim=(-.025, 1.025),
                       xticks=DISTANCES if field == "distance" else ANGLES,
                       yticks=[0,.2,.4,.6,.8,1])
                if field == "angle":
                    ax.set_xticklabels([f"{a:g}°" for a in ANGLES])
            handles = [Line2D([],[],color=c,label=m.title()) for m,c in zip(MATERIALS,COLORS)]
            handles += [Line2D([],[],color="#374151",linestyle="--",label="UV off"),
                        Line2D([],[],color="#374151",marker="o",label="UV on")]
            fig.legend(handles=handles,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.53, -.005))
            fig.supxlabel("Distance (m)" if field == "distance" else "Viewing angle", y=.065, fontsize=8)
            fig.supylabel("Mean stop-sign confidence", x=.008, fontsize=8)
            fig.subplots_adjust(left=.075, right=.995, top=.93, bottom=.20, hspace=.42, wspace=.16)
            averaged = "the five viewing angles" if field == "distance" else "the five distances"
            caption = (f"{lighting.title()} physical stop-sign confidence across six detectors as a function of {field}. "
                       f"Curves average {averaged} and all supplied captures, using the same pose grid for every detector. "
                       "Color denotes material; dashed lines indicate UV off and solid lines with markers indicate UV on. "
                       f"The dotted reference is the {threshold:g} confidence threshold. All panels use identical confidence axes; lines connect the measured settings without smoothing.")
            save_figure(fig, output, f"confidence_{field}_{lighting}", caption, figures)


def pose_matrices(confidence, adjusted, output, figures):
    effect_limit = max(.25, float(np.ceil(np.abs(adjusted[:, 1, 2]).max()*4)/4))
    datasets = [
        (confidence[:, 1, 2, 1], "night_spray_confidence_matrix", Normalize(0,1), "Blues_r",
         "UV-on stop-sign confidence", "Mean UV-on stop-sign confidence for the spray patch at night across distance and viewing angle. Each cell averages all three supplied captures, and all detector panels share a fixed [0,1] scale. Lower values indicate less confident image-wide stop-sign detection."),
        (adjusted[:, 1, 2], "night_spray_effect_matrix", Normalize(-effect_limit,effect_limit), "RdBu_r",
         "Clean-adjusted reduction", "Nighttime spray-patch UV effect after subtracting the clean-sign UV effect separately at each distance and angle. Positive values indicate additional confidence reduction beyond the clean-sign illumination response; negative values indicate the opposite. Each material/state mean uses all supplied captures. "
         f"The shared symmetric color scale spans ±{effect_limit:g}, includes every observed value without clipping, and is centered at zero. A difference of confidence reductions can exceed one (mathematical range [−2,2])."),
    ]
    for values, name, norm, cmap, label, caption in datasets:
        if (values < norm.vmin).any() or (values > norm.vmax).any():
            raise ValueError(f"Color scale would clip observed effects in {name}")
        fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.05), layout="constrained")
        for di, ax in enumerate(axes.ravel()):
            im = annotated_matrix(ax, values[di].reshape(5,5), norm, cmap, fontsize=6.7)
            ax.set(title=f"({chr(97+di)}) {NAMES[di]}",xticks=range(5),xticklabels=[f"{a:g}°" for a in ANGLES],
                   yticks=range(5),yticklabels=[f"{d:g}" for d in DISTANCES])
            if di%3 == 0:
                ax.set_ylabel("Distance (m)")
            if di >= 3:
                ax.set_xlabel("Viewing angle")
        fig.colorbar(im, ax=axes, pad=.015, aspect=35, label=label, shrink=.92)
        save_figure(fig, output, name, caption, figures)


def distribution_plot(rows, output, figures, threshold):
    fig, axes = plt.subplots(2,3,figsize=(WIDTH,3.8),sharex=True,sharey=True)
    for di, ax in enumerate(axes.ravel()):
        for mi, material in enumerate(MATERIALS):
            for ui, uv in enumerate(STATES):
                values=np.sort([r["stop_confidence"] for r in rows if r["detector"]==DETECTORS[di] and r["lighting"]=="night" and r["material"]==material and r["uv_state"]==uv])
                x=np.r_[0,values,1]
                y=np.r_[0,np.arange(1,len(values)+1)/len(values),1]
                ax.step(x,y,where="post",color=COLORS[mi],linestyle="--" if ui==0 else "-",alpha=.85 if ui==0 else 1)
        ax.axvline(threshold,color="#9CA3AF",linestyle=":",linewidth=.65)
        ax.set(title=f"({chr(97+di)}) {NAMES[di]}",xlim=(0,1),ylim=(0,1.02),xticks=[0,.2,.4,.6,.8,1])
        ax.grid(color="#E5E7EB",linewidth=.45)
    handles=[Line2D([],[],color=c,label=m.title()) for m,c in zip(MATERIALS,COLORS)]
    handles += [Line2D([],[],color="#374151",linestyle="--",label="UV off"),Line2D([],[],color="#374151",label="UV on")]
    fig.legend(handles=handles,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.53,-.005))
    fig.supxlabel("Stop-sign confidence",y=.065,fontsize=8)
    fig.supylabel("Fraction of captures at or below confidence",x=.008,fontsize=8)
    fig.subplots_adjust(left=.075,right=.995,top=.93,bottom=.20,hspace=.42,wspace=.16)
    save_figure(fig,output,"night_confidence_distributions",
                "Empirical cumulative distributions of nighttime image-wide stop-sign confidence. Each material/UV curve includes all 75 supplied captures. "
                "At any confidence value, the curve gives the fraction of captures at or below that value. "
                f"The vertical reference marks {threshold:g}; its intersection with a curve is the descriptive low-confidence rate. "
                "Color denotes material and line style denotes UV state. The clean-sign curves expose baseline detection failures and illumination effects.",figures)


def export_data(confidence, low, counts, delta, adjusted, intervals, output):
    records=[]
    pose_records=[]
    for di,detector in enumerate(DETECTORS):
        for li,lighting in enumerate(LIGHTING):
            for mi,material in enumerate(MATERIALS):
                records.append(dict(detector=detector,lighting=lighting,material=material,
                                    n_off=int(counts[di,li,mi,0].sum()),n_on=int(counts[di,li,mi,1].sum()),
                                    confidence_off=float(confidence[di,li,mi,0].mean()),
                                    confidence_on=float(confidence[di,li,mi,1].mean()),
                                    reduction=float(delta[di,li,mi].mean()),
                                    adjusted_reduction=float(adjusted[di,li,mi].mean()),
                                    adjusted_interval_low=float(intervals[0,di,li,mi]),
                                    adjusted_interval_high=float(intervals[1,di,li,mi]),
                                    low_confidence_rate_off=float(low[di,li,mi,0].mean()),
                                    low_confidence_rate_on=float(low[di,li,mi,1].mean())))
                for pi,(distance,angle) in enumerate(POSES):
                    pose_records.append(dict(detector=detector,lighting=lighting,material=material,
                                             distance_m=distance,angle_deg=angle,
                                             n_off=int(counts[di,li,mi,0,pi]),n_on=int(counts[di,li,mi,1,pi]),
                                             confidence_off=float(confidence[di,li,mi,0,pi]),
                                             confidence_on=float(confidence[di,li,mi,1,pi]),
                                             reduction=float(delta[di,li,mi,pi]),
                                             adjusted_reduction=float(adjusted[di,li,mi,pi])))
    write_csv(output/"physical_summary.csv",records)
    write_csv(output/"physical_pose_values.csv",pose_records)
    for li,lighting in enumerate(LIGHTING):
        lines=[r"\begin{table*}[t]",r"\centering",r"\small",r"\setlength{\tabcolsep}{4pt}",
               r"\caption{"+f"{lighting.title()} physical still-image results. Confidence means use 25 matched distance--angle settings and all 75 supplied captures per material and UV state. "
               +r"For Clean, $\Delta=c_{\mathrm{off}}-c_{\mathrm{on}}$; for Paint and Spray, $\widetilde{\Delta}=\Delta_{\mathrm{patch}}-\Delta_{\mathrm{clean}}$.}",
               r"\label{tab:physical_final_"+lighting+r"}",r"\begin{tabular}{lrrrrrrrrr}",r"\toprule",
               r" & \multicolumn{3}{c}{Clean} & \multicolumn{3}{c}{Paint} & \multicolumn{3}{c}{Spray} \\",
               r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
               r"Detector & $c_{\mathrm{off}}$ & $c_{\mathrm{on}}$ & $\Delta$ & $c_{\mathrm{off}}$ & $c_{\mathrm{on}}$ & $\widetilde{\Delta}$ & $c_{\mathrm{off}}$ & $c_{\mathrm{on}}$ & $\widetilde{\Delta}$ \\",r"\midrule"]
        for di,name in enumerate(NAMES):
            cells=[name]
            for mi in range(3):
                cells += [f"{confidence[di,li,mi,0].mean():.3f}",f"{confidence[di,li,mi,1].mean():.3f}",
                          f"{(delta if mi==0 else adjusted)[di,li,mi].mean():.3f}"]
            lines.append(" & ".join("0.000" if cell == "-0.000" else cell for cell in cells)+r" \\")
        lines += [r"\bottomrule",r"\end{tabular}",r"\end{table*}"]
        (output/f"table_{lighting}.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")


def write_gallery(output,figures,manifest):
    items=[]
    for figure in figures:
        name=figure["name"]
        items.append(f'<section><h2>{html.escape(name.replace("_"," ").title())}</h2><a href="{name}.pdf"><img src="{name}.png" alt="{html.escape(name)}"></a><p>{html.escape(figure["caption"])}</p><p><a href="{name}.pdf">Vector PDF</a> · <a href="{name}.png">600-dpi PNG</a> · <a href="{name}.svg">SVG</a></p></section>')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Physical evaluation · paper figures</title><style>body{max-width:1100px;margin:40px auto;padding:0 20px;background:#f3f5f8;color:#18243a;font:15px system-ui}h1{font-size:32px}h2{font-size:19px}section{background:white;border:1px solid #dce3ec;border-radius:10px;padding:24px;margin:24px 0}img{width:100%;height:auto}p{line-height:1.65}a{color:#1559a9}.note{padding:16px;background:#fff8e5;border-left:4px solid #b7791f}</style><h1>Physical evaluation · publication figures</h1><p>All six detectors · 900 images each · 5,400 predictions. Every figure includes the complete relevant detector comparison. Vector PDFs are intended for LaTeX; PNG previews are exported at 600 dpi.</p><p class="note">All supplied captures are retained, including repeated filename labels. Low-confidence rates include clean failures and are not conditional ASR. Bootstrap intervals describe variation across the 25 tested poses, not independent physical trials. See <a href="README.md">methods and caveats</a>.</p><p><a href="physical_summary.csv">Summary CSV</a> · <a href="physical_pose_values.csv">Pose-level data</a> · <a href="table_day.tex">Day table (LaTeX)</a> · <a href="table_night.tex">Night table (LaTeX)</a> · <a href="figure_captions.tex">LaTeX figure snippets</a></p>'''
    (output/"index.html").write_text(page+"".join(items)+"</html>",encoding="utf-8")
    snippets=[]
    for figure in figures:
        caption=figure["caption"].replace("95%","95\\%").replace("−", "-").replace("–", "--").replace("°",r"$^\circ$").replace("≤",r"$\leq$")
        snippets += [r"\begin{figure*}[t]",r"\centering",
                     r"\includegraphics[width=\textwidth]{figures/physical_final/"+figure["name"]+".pdf}",
                     r"\caption{"+caption+"}",r"\label{fig:physical_final_"+figure["name"]+"}",r"\end{figure*}",""]
    (output/"figure_captions.tex").write_text("\n".join(snippets),encoding="utf-8")
    thumbs=[]
    for i,figure in enumerate(figures):
        with Image.open(output/(figure["name"]+".png")) as source:
            tile=Image.new("RGB",(1000,650),"white")
            im=ImageOps.contain(source.convert("RGB"),(980,600))
            tile.paste(im,((1000-im.width)//2,30+(600-im.height)//2))
            ImageDraw.Draw(tile).text((15,8),f"{i+1:02d}  {figure['name']}",fill="#18243a")
            thumbs.append(tile)
    sheet=Image.new("RGB",(2000,650*((len(thumbs)+1)//2)),"#e5e7eb")
    for i,tile in enumerate(thumbs):
        sheet.paste(tile,((i%2)*1000,(i//2)*650))
    sheet.save(output/"all_figures.png")
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"runs/physical_images")
    parser.add_argument("--output",type=Path,default=ROOT/"runs/figures/physical_final")
    args=parser.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    config,rows=read_results(args.input)
    confidence,low,counts,unique=collect(rows,config["threshold"])
    if not np.all(counts==3):
        raise ValueError("This figure set expects three supplied captures per pose; inspect the count audit")
    delta,adjusted,intervals=bootstrap_effects(confidence)
    configure_style()
    figures=[]
    overview(confidence,low,output,figures,config["threshold"])
    effect_plot(adjusted,intervals,output,figures)
    confidence_curves(confidence,output,figures,config["threshold"])
    pose_matrices(confidence,adjusted,output,figures)
    distribution_plot(rows,output,figures,config["threshold"])
    export_data(confidence,low,counts,delta,adjusted,intervals,output)
    manifest=dict(predictions=len(rows),images_per_detector=900,detectors=list(DETECTORS),
                  contexts=[dict(distance_m=d,angle_deg=a) for d,a in POSES],
                  bootstrap=dict(method="paired context percentile",samples=5000,seed=2027,interval=[.025,.975]),
                  input_files={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.input.glob("*/predictions.jsonl")},
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  label_issues=audit_labels(unique),figures=figures)
    write_gallery(output,figures,manifest)
    (output/"README.md").write_text(README,encoding="utf-8")
    print(f"\nCreated {len(figures)} figures, each in PDF/PNG/SVG: {output}")
    print(f"Preview: {output/'index.html'}")


README = """# Final physical-image figures

Regenerate from the repository root:

```powershell
.\\.venv\\Scripts\\python.exe tools/make_physical_publication_figures.py
```

Open `index.html` for the figure gallery, or `all_figures.png` for a contact sheet.
PDFs embed TrueType fonts; plots use serif typography, colorblind-friendly material
colors, matched axes, no curve smoothing, and actual annotated matrix values.
PNG exports use 600 dpi. SVGs retain text. The target width is seven inches,
approximately a two-column figure. A few points of padding are trimmed at export.

`figure_captions.tex` contains standalone figure* environments using
`figures/physical_final/*.pdf`, with original captions. Choose the useful figures
rather than including all ten in the main paper. `table_day.tex` and
`table_night.tex` are full-width booktabs tables. The main CVPR manuscript is not
automatically edited. All numerical values are exported to CSV; `manifest.json`
records source file hashes, detector coverage, label issues, and bootstrap settings.

Suggested main-paper figures: `control_adjusted_effects`,
`confidence_distance_night`, and `night_spray_effect_matrix`. The overview and
remaining curves/matrices provide additional context or supplementary figures.
The complete figure set includes weaker daytime responses and less affected
detectors; the nighttime spray figures are explicitly labeled as that subset.

## Measurement and aggregation

The finalized dataset has 900 supplied images for each of six detectors (5,400
predictions), spanning three materials, two UV states, two ambient-light settings,
five distances (1–5 m), five angles (-20 to +20 degrees), and three supplied files
per condition. Five filename-label issues remain: two repeated repeat labels and
three missing repeat labels. No supplied files are excluded or relabeled. These
issues affect replicate identity; every material/UV/lighting/pose cell still
contains three files. They must be reviewed before publication; repeated files
must not be assumed to be independent physical captures.

All figures use the saved maximum stop-sign confidence anywhere in the image.
There are no ground-truth sign boxes, so localized misclassification is not
measured. The confidence reporting floor is 0.01 at the wrapper interface, subject
to each detector's own internal defaults; absent reported target detections are
zero. Confidence values are not calibrated across architectures. Comparisons
within a detector and UV setting are the direct measurements.

Means first average the supplied captures within each distance–angle cell, then
give each of the 25 poses equal weight. Here each cell has three supplied files,
so pose-balanced means equal image-level means. Curves pool the other pose axis;
their line segments join measurements and do not fit a model. Matrices keep the
five-by-five pose grid explicit. Low-confidence rates use confidence <= 0.20 and
include clean failures. They are descriptive rates, not conditional attack ASR.

Raw UV effect = mean(UV off) - mean(UV on). Clean-adjusted effect = raw patch
effect - raw clean effect, computed at each matched distance and angle before
averaging. Positive values indicate a larger UV-induced confidence reduction for
the patch than for the clean sign. This comparison does not establish matched
camera exposure, causal identification, or independent physical replication.

The point-and-whisker figure uses 5,000 percentile bootstrap resamples of the 25
matched pose settings, seed 2027. Each resample keeps all captures inside a pose
and uses the same pose indices for all materials, UV states, and detectors.
Whiskers describe variation over these evaluated poses; they are not confidence
intervals for new capture sessions or independently fabricated patches. No
replicate-number pairing or significance claims are inferred from filenames.
"""


if __name__=="__main__":
    main()
