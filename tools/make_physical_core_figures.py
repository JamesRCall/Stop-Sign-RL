#!/usr/bin/env python3
"""Four core paper figures: close photographs, overview, pose matrix, UV effects."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image, ImageOps, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.make_physical_publication_figures import (
    ANGLES, DISTANCES, DETECTORS, NAMES, MATERIALS, LIGHTING, STATES, collect,
)
from tools.visualize_physical_images import read_results


def style():
    plt.rcParams.update({
        "font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
        "font.size":8, "axes.titlesize":9, "axes.labelsize":8,
        "xtick.labelsize":7, "ytick.labelsize":7, "legend.fontsize":7,
        "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,
        "lines.linewidth":1.4,"lines.markersize":3.3,"pdf.fonttype":42,
        "svg.fonttype":"none","savefig.facecolor":"white","savefig.dpi":600,
    })


def save(fig,output,name,caption,figures):
    for ext in ("pdf","png","svg"):
        fig.savefig(output/(name+"."+ext),bbox_inches="tight",pad_inches=.04)
    plt.close(fig)
    figures.append(dict(name=name,caption=caption))
    print("Created",name,flush=True)


def matrix(ax,values,vmin=0,vmax=1):
    im=ax.imshow(values,cmap="YlGnBu_r",norm=Normalize(vmin,vmax),aspect="auto",interpolation="nearest")
    for (i,j),v in np.ndenumerate(values):
        label = "N/A" if not np.isfinite(v) else ">0.99" if 0.995 <= v < 1.0 else f"{v:.2f}"
        ax.text(j,i,label,ha="center",va="center",fontsize=7.3,
                color="white" if v<.32 else "#17212d")
    ax.set_xticks(np.arange(values.shape[1]+1)-.5,minor=True)
    ax.set_yticks(np.arange(values.shape[0]+1)-.5,minor=True)
    ax.grid(which="minor",color="white",linewidth=.75)
    ax.tick_params(which="both",length=0)
    for spine in ax.spines.values():spine.set_visible(False)
    return im


def photographs(source,config,output,figures,lighting="night",name="01_physical_examples",angle_deg=0):
    """Fixed capture choice; boxes select a display crop, not inference inputs."""
    full=[json.loads(line) for line in (source/"yolo8/predictions.jsonl").read_text().splitlines()]
    chosen={}
    for r in full:
        if r["distance_m"]==1 and r["angle_deg"]==angle_deg and r["repeat"]==1 and r["lighting"]==lighting:
            key=(r["lighting"],r["material"],r["uv_state"])
            if key in chosen:raise ValueError(f"Ambiguous photo selection: {key}")
            chosen[key]=r
    if len(chosen)!=6:raise ValueError(f"Expected six {lighting} 1-m frontal capture-1 examples")
    boxes=[r["detections"].get("target_box") for r in chosen.values()]
    if any(b is None for b in boxes):raise ValueError("Review sign crop: a selected close-up has no target box")
    # One common square size makes the spatial scale consistent across panels.
    side=int(np.ceil(max(max(b[2]-b[0],b[3]-b[1]) for b in boxes)*1.6))
    fig,axes=plt.subplots(2,3,figsize=(7.0,4.65))
    provenance=[]
    for li,light in enumerate((lighting,)):
        for mi,material in enumerate(MATERIALS):
            for ui,uv in enumerate(STATES):
                row=chosen[light,material,uv]
                path=Path(config["input"])/row["image"]
                box=row["detections"]["target_box"]
                cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
                with Image.open(path) as original:
                    im=ImageOps.exif_transpose(original).convert("RGB")
                    left=max(0,min(im.width-side,round(cx-side/2)))
                    top=max(0,min(im.height-side,round(cy-side/2)))
                    crop=im.crop((left,top,left+side,top+side))
                    ax=axes[ui,mi]
                    ax.imshow(crop)
                    ax.set_xticks([]);ax.set_yticks([])
                    for spine in ax.spines.values():spine.set_visible(False)
                    if ui==0:ax.set_title(material.title(),fontsize=10,fontweight="bold",pad=5)
                    if mi==0:ax.set_ylabel(f"UV {uv}",fontsize=9,labelpad=7)
                provenance.append(dict(image=row["image"],lighting=light,material=material,uv_state=uv,
                                       distance_m=1,angle_deg=angle_deg,repeat=1,crop_xyxy=[left,top,left+side,top+side],
                                       crop_role="display only; detector inference used the original full image",
                                       sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    fig.subplots_adjust(left=.045,right=.995,bottom=.015,top=.94,wspace=.025,hspace=.04)
    save(fig,output,name,
         f"Matched {lighting} close-range examples under the supplied Clean, Paint, and Spray labels, with UV off (top) and on (bottom). "
         f"All six panels use the 1-m, {angle_deg:+g}-degree, capture-1 photographs, chosen by filename conditions without selecting for detector outcomes. "
         "Each panel displays a sign-centered crop of the same pixel size; colors and exposure are unmodified. "
         "Detector evaluation used the original full-resolution photographs, not these display crops. Capture exposure and white balance may differ between photographs.",figures)
    return provenance


def overview(confidence,output,figures,column_layout=False):
    fig,axes=plt.subplots(2 if column_layout else 1,1 if column_layout else 2,
                          figsize=(3.35,4.0) if column_layout else (7.0,2.9),layout="constrained")
    for li,ax in enumerate(axes):
        im=matrix(ax,np.nanmean(confidence[:,li],axis=-1).reshape(6,6))
        ax.set(yticks=range(6),yticklabels=NAMES,xticks=range(6),
               xticklabels=[f"{m.title()}\n{u}" for m in MATERIALS for u in STATES],
               title=f"{LIGHTING[li].title()}")
        ax.tick_params(axis="x",pad=5)
        ax.set_xlabel("Material / UV state",labelpad=5)
    fig.colorbar(im,ax=axes,shrink=.91,pad=.025 if column_layout else .015,
                 aspect=35 if column_layout else 28,orientation="horizontal" if column_layout else "vertical",
                 label="Mean stop-sign confidence")
    save(fig,output,"02_detector_summary",
         "Mean stop-sign confidence across all six detectors for clean, paint, and spray conditions with UV off and on. "
         "Day and night use the same color scale; darker blue indicates lower confidence. Each entry uses the available captures over its measured poses. "
         "This overview includes daytime responses, clean-sign illumination effects, and detectors with weak or absent suppression.",figures)


def pose_matrix(confidence,output,figures):
    fig,axes=plt.subplots(2,3,figsize=(7.0,4.0),layout="constrained")
    for di,ax in enumerate(axes.ravel()):
        im=matrix(ax,confidence[di,1,2,1].reshape(5,5))
        ax.set(title=NAMES[di],xticks=range(5),xticklabels=[f"{a:g}°" for a in ANGLES],
               yticks=range(5),yticklabels=[f"{d:g}" for d in DISTANCES])
        if di%3==0:ax.set_ylabel("Distance (m)")
        if di>=3:ax.set_xlabel("Viewing angle")
    fig.colorbar(im,ax=axes,shrink=.94,aspect=35,pad=.015,label="Mean confidence / spray, night, UV on")
    save(fig,output,"03_night_spray_pose_matrix",
         "Distance–angle matrices for the nighttime spray patch under UV activation. Each cell averages the three supplied captures at that pose. "
         "The same [0,1] confidence scale is used for every detector; darker blue indicates lower stop-sign confidence. "
         "This explicitly labeled subset resolves the pose dependence of the strongest aggregate material/lighting condition; the overview figure reports all materials and both lighting settings.",figures)


def distance_effect(confidence,output,figures,column_layout=False,column_height=3.10):
    delta=confidence[:,:,:,0]-confidence[:,:,:,1]
    adjusted=delta-delta[:,:,:1]
    # Plot the complete observed effect range with a shared y-axis.
    curves=np.nanmean(adjusted[:,:,1:].reshape(6,2,2,5,5),axis=-1)
    lower=min(-.1,float(curves.min())-.05)
    upper=max(.65,float(curves.max())+.05)
    fig,axes=plt.subplots(3 if column_layout else 2,2 if column_layout else 3,
                          figsize=(3.35,column_height) if column_layout else (7.0,3.65),sharex=True,sharey=True)
    for di,ax in enumerate(axes.ravel()):
        for li,light in enumerate(LIGHTING):
            for mi,color in enumerate(("#0072B2","#D55E00")):
                ax.plot(DISTANCES,curves[di,li,mi],color=color,
                        linestyle="--" if li==0 else "-",marker="o" if li==1 else None,
                        alpha=.85 if li==0 else 1)
        ax.axhline(0,color="#64748b",linewidth=.7)
        ax.grid(axis="y",color="#e3e8ee",linewidth=.55)
        ax.set(title=NAMES[di],ylim=(lower,upper),xticks=DISTANCES,
               yticks=np.arange(np.ceil(lower*4)/4,upper+.001,.25))
        if column_layout:
            ax.set_title(NAMES[di],fontsize=7.5,pad=3)
            ax.set_yticks([t for t in (-.5,0,.5) if lower<=t<=upper])
            ax.tick_params(labelsize=6.3,pad=2)
            for line in ax.lines:
                line.set_linewidth(1.0)
                line.set_markersize(2.6)
    handles=[Line2D([],[],color="#0072B2",label="Paint"),Line2D([],[],color="#D55E00",label="Spray"),
             Line2D([],[],color="#475569",linestyle="--",label="Day"),
             Line2D([],[],color="#475569",marker="o",label="Night")]
    fig.legend(handles=handles,loc="lower center",ncol=2 if column_layout else 4,frameon=False,
               bbox_to_anchor=(.56,-.01) if column_layout else (.54,-.005),fontsize=6.3 if column_layout else 7)
    fig.supxlabel("Distance (m)",y=.15 if column_layout else .065,fontsize=7 if column_layout else 8)
    fig.supylabel("Clean-adjusted UV confidence reduction",x=.008,fontsize=7 if column_layout else 8)
    fig.subplots_adjust(left=.17 if column_layout else .08,right=.995,top=.94 if column_layout else .93,
                        bottom=.28 if column_layout else .2,hspace=.55 if column_layout else .4,
                        wspace=.25 if column_layout else .17)
    save(fig,output,"04_uv_effect_by_distance",
         "UV-induced confidence reduction for paint and spray after subtracting the clean-sign UV effect at the same distance and viewing angle. "
         "Positive values indicate additional confidence reduction beyond the clean-sign illumination response. Curves average valid matched-control angles. "
         "Color denotes material; dashed lines show day and solid lines with markers show night. "
         "All detector panels share the same axes; segments connect measured distances without smoothing. These are differences of condition means, not paired-exposure or calibrated causal effects.",figures)


def gallery(output,figures,provenance,source):
    cards=[];snippets=[]
    sheet=Image.new("RGB",(1800,1300),"white")
    for i,f in enumerate(figures):
        name=f["name"]
        cards.append(f'<section><h2>{i+1}. {html.escape(name[3:].replace("_"," ").title())}</h2><a href="{name}.pdf"><img src="{name}.png" alt="{html.escape(name)}"></a><p>{html.escape(f["caption"])}</p><p><a href="{name}.pdf">Vector PDF</a> · <a href="{name}.png">600-dpi PNG</a> · <a href="{name}.svg">SVG</a></p></section>')
        caption=f["caption"].replace("–","--").replace("°",r"$^\circ$")
        snippets += [r"\begin{figure*}[t]",r"\centering",r"\includegraphics[width=\textwidth]{figures/physical_core/"+name+".pdf}",
                     r"\caption{"+caption+"}",r"\label{fig:physical_core_"+name+"}",r"\end{figure*}",""]
        with Image.open(output/(name+".png")) as im:
            thumb=ImageOps.contain(im.convert("RGB"),(870,590))
            x=(i%2)*900;y=(i//2)*650
            sheet.paste(thumb,(x+(900-thumb.width)//2,y+35+(590-thumb.height)//2))
            ImageDraw.Draw(sheet).text((x+12,y+10),name,fill="#17212d")
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Four core physical figures</title><style>body{max-width:1080px;margin:35px auto;padding:0 20px;color:#1e293b;background:#f4f6f8;font:15px Arial,sans-serif}h1{font-size:30px}h2{font-size:20px}section{background:white;padding:24px;margin:24px 0;border:1px solid #dce3eb;border-radius:8px}img{width:100%;height:auto}p{line-height:1.65}a{color:#1559a9}</style><h1>Four core physical-experiment figures</h1><p>Close-up examples → complete detector summary → detailed pose matrix → UV effect beyond clean-sign lighting changes. All six detectors and all 5,400 saved predictions are retained in the quantitative summaries.</p><p><a href="all_four_figures.png">View all four together</a> · <a href="figure_captions.tex">LaTeX snippets</a> · <a href="README.md">Methods and image selection</a></p>'''
    (output/"index.html").write_text(page+"".join(cards)+"</html>",encoding="utf-8")
    (output/"figure_captions.tex").write_text("\n".join(snippets),encoding="utf-8")
    sheet.save(output/"all_four_figures.png")
    manifest=dict(predictions=5400,source_files={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob("*/predictions.jsonl")},
                  selected_images=provenance,figures=figures)
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


def paper_tables(confidence,low,counts,output):
    """Tables use measured distances and explicitly show the 2.5x equivalents."""
    delta=confidence[:,:,:,0]-confidence[:,:,:,1]
    adjusted=delta-delta[:,:,:1]
    def number(v):
        if 0.9995 <= v < 1.0:
            return r"$>0.999$"
        return f"{0.0 if abs(v)<.0005 else v:.3f}"
    def write(name,caption,label,spec,head,body):
        main_table=name=="table_night.tex"
        env="table*" if main_table else "table"
        placement="tbp" if main_table else "H"
        lines=[r"\begin{"+env+"}["+placement+"]",r"\centering",r"\footnotesize",r"\setlength{\tabcolsep}{3pt}",
               r"\caption{"+caption+"}",r"\label{"+label+"}",r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}"+spec+"}",
               r"\toprule"]+head+[r"\midrule"]+body+[r"\bottomrule",r"\end{tabular*}",r"\end{"+env+"}"]
        (output/name).write_text("\n".join(lines)+"\n",encoding="utf-8")
    for li,light in enumerate(LIGHTING):
        caption=(light.title()+r" still-image results over measured distances of 1--5\,m (2.5--12.5\,m full-scale angular-size equivalents) and five viewing angles. "
                 r"Each mean uses all 75 supplied captures per material and UV state. Clean reports $\Delta=c_{\mathrm{off}}-c_{\mathrm{on}}$; Paint and Spray report $\widetilde{\Delta}=\Delta_{\mathrm{patch}}-\Delta_{\mathrm{clean}}$.")
        if li==0 and int(counts[0,0,0,1].sum())<75:
            caption=caption.replace("Each mean uses all 75 supplied captures per material and UV state.", "Means use 75 captures, except Clean/UV-on (60 after excluding frontal Paint duplicates). Daytime differences use the 20 poses with valid clean controls.")
        head=[r" & \multicolumn{3}{c}{Clean} & \multicolumn{3}{c}{Paint} & \multicolumn{3}{c}{Spray} \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
              r"Detector & $c_{\mathrm{off}}$ & $c_{\mathrm{on}}$ & $\Delta$ & $c_{\mathrm{off}}$ & $c_{\mathrm{on}}$ & $\widetilde{\Delta}$ & $c_{\mathrm{off}}$ & $c_{\mathrm{on}}$ & $\widetilde{\Delta}$ \\"]
        body=[]
        for di,name in enumerate(NAMES):
            cells=[name]
            for mi in range(3):
                cells += [number(np.nanmean(confidence[di,li,mi,0])),number(np.nanmean(confidence[di,li,mi,1])),
                          number(np.nanmean((delta if mi==0 else adjusted)[di,li,mi]))]
            body.append(" & ".join(cells)+r" \\")
        write(f"table_{light}.tex",caption,f"tab:physical_final_{light}","lrrrrrrrrr",head,body)
        head=[r" & & \multicolumn{10}{c}{Measured distance / full-scale angular-size equivalent} \\",
              r"\cmidrule(lr){3-12}",
              r"Detector & Material & "+" & ".join(r"\multicolumn{2}{c}{"+f"{d:g} m / {2.5*d:g} m"+"}" for d in DISTANCES)+r" \\",
              " & & "+" & ".join([r"$c_{\mathrm{off}}$ & $c_{\mathrm{on}}$"]*5)+r" \\"]
        body=[]
        for di,name in enumerate(NAMES):
            for mi,material in enumerate(MATERIALS):
                cells=[name if mi==0 else "",material.title()]
                grid=np.nanmean(confidence[di,li,mi].reshape(2,5,5),axis=-1)
                for pi in range(5):cells += [number(grid[0,pi]),number(grid[1,pi])]
                body.append(" & ".join(cells)+r" \\")
            if di<5:body.append(r"\midrule")
        caption=(light.title()+r" confidence by distance. Each entry averages the five measured angles and three supplied captures per angle (15 captures per entry). "
                 r"Distances before the slash are measured; values after the slash are the 2.5$\times$ full-scale angular-size equivalents. All inference uses the original full images.")
        if li==0 and int(counts[0,0,0,1].sum())<75:
            caption=caption.replace("Each entry averages the five measured angles and three supplied captures per angle (15 captures per entry).", "Entries average five angles and three files per angle, except Clean/UV-on, which excludes mislabeled frontal Paint duplicates and uses four angles (12 files).")
        write(f"table_distance_{light}.tex",caption,f"tab:physical_distance_{light}","llrrrrrrrrrr",head,body)
    head=[r" & & \multicolumn{2}{c}{Clean} & \multicolumn{2}{c}{Paint} & \multicolumn{2}{c}{Spray} \\",
          r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
          r"Detector & Lighting & UV off & UV on & UV off & UV on & UV off & UV on \\"]
    body=[]
    for di,name in enumerate(NAMES):
        for li,light in enumerate(LIGHTING):
            cells=[name if li==0 else "",light.title()]
            for mi in range(3):
                for ui in range(2):
                    n=int(counts[di,li,mi,ui].sum())
                    k=int(round(np.sum(low[di,li,mi,ui]*counts[di,li,mi,ui])))
                    cells.append(f"{k}/{n} ({100*k/n:.1f}"+r"\%)")
            body.append(" & ".join(cells)+r" \\")
        if di<5:body.append(r"\midrule")
    low_caption=r"Low-confidence counts and rates ($c\leq0.20$) over 75 captures per condition, except daytime Clean/UV-on (60 after excluding confirmed Paint duplicates). Clean detection failures are included; these descriptive rates are not conditional attack success or localized misclassification rates."
    if np.all(counts==3):
        low_caption=low_caption.replace("over 75 captures per condition, except daytime Clean/UV-on (60 after excluding confirmed Paint duplicates).", "over all 75 supplied captures per condition.")
    write("table_low_confidence.tex",low_caption,"tab:physical_low_confidence","llrrrrrr",head,body)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"runs/physical_images")
    parser.add_argument("--output",type=Path,default=ROOT/"runs/figures/physical_core")
    args=parser.parse_args();source=args.input.resolve();output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    config,rows=read_results(source)
    confidence,low,counts,_=collect(rows,config["threshold"])
    if not np.all((counts==3)|(counts==0)):raise ValueError("Review unequal pose counts before producing these figures")
    style();figures=[]
    provenance=photographs(source,config,output,figures)
    overview(confidence,output,figures,column_layout=True)
    pose_matrix(confidence,output,figures)
    distance_effect(confidence,output,figures,column_layout=True)
    gallery(output,figures,provenance,source)
    paper_tables(confidence,low,counts,output)
    (output/"README.md").write_text(README,encoding="utf-8")
    print("Preview:",output/"index.html")


README="""# Four core figures

Regenerate with `.venv\\Scripts\\python.exe tools/make_physical_core_figures.py`.
Open index.html or all_four_figures.png. Each figure is available as PDF, SVG,
and 600-dpi PNG. figure_captions.tex contains standalone LaTeX figure snippets.
The manuscript itself is not automatically changed.

1. Physical examples: all six nighttime combinations of clean/paint/spray and
   UV off/on at 1 m, frontal angle, capture 1. The choice is fixed by condition,
   not selected for low confidence. All display crops use the same square size,
   centered on the sign using the saved YOLOv8 box. Only the display is cropped;
   the detector results came from the unmodified full photographs. No exposure,
   contrast, color, or white-balance adjustment is applied. The source paths and
   exact crop rectangles are in manifest.json. Separate camera exposures are not
   presumed to be matched or calibrated.
   SOURCE-LABEL REVIEW: the daytime 1-m frontal image labeled clean/UV on visibly
   contains patch-like markings. The clean/UV-off daytime example does not show
   those markings. This possible material-label inconsistency needs source review
   before publication. The photo figure uses nighttime examples; all quantitative
   plots retain the supplied labels and all saved predictions without correction.
2. Detector summary: original confidence means across all conditions, with the
   earlier blue/green/yellow matrix palette. Dark blue means lower confidence.
3. Pose matrix: the same palette and axes, showing the strongest aggregate
   condition (nighttime spray, UV on) for all six detectors. Each cell averages
   three supplied files, including the existing filename-label issues.
4. UV effect versus distance: paint and spray confidence reduction minus the
   clean-sign reduction at each matched pose, averaged over the five angles.
   Day and night are both shown; line segments do not smooth or fit the data.

All 5,400 predictions are retained. The dataset still has five filename-label
issues (two repeated labels and three missing labels); each coarse pose cell
contains three files. No claim of independently replicated physical trials is
made. Scores are image-wide maximum stop-sign confidence, not ground-truth-box
localized measures. Detector scores are not calibrated across architectures.
Means pool captures within poses and give the 25 poses equal weight. The
clean-adjusted comparison describes additional UV response; it does not by
itself establish a causal material effect or matched camera exposure.
"""

if __name__=="__main__":main()
