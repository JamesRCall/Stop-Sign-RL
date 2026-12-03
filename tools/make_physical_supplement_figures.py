#!/usr/bin/env python3
"""Additional physical study figures and source values for the paper appendix."""
from __future__ import annotations

import argparse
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
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.make_physical_core_figures import style,matrix,photographs,save
from tools.make_physical_publication_figures import (
    ANGLES,DISTANCES,DETECTORS,NAMES,MATERIALS,LIGHTING,STATES,collect,confidence_curves,
)
from tools.visualize_physical_images import read_results


def remaining_matrices(confidence,output,figures):
    for li,light in enumerate(LIGHTING):
        for mi,material in enumerate(MATERIALS):
            if light=="night" and material=="spray":
                continue  # The existing appendix already includes this matrix.
            fig,axes=plt.subplots(2,3,figsize=(7,4),layout="constrained")
            for di,ax in enumerate(axes.ravel()):
                im=matrix(ax,confidence[di,li,mi,1].reshape(5,5))
                ax.set(title=NAMES[di],xticks=range(5),xticklabels=[f"{a:g}°" for a in ANGLES],
                       yticks=range(5),yticklabels=[f"{d:g}" for d in DISTANCES])
                if di%3==0:ax.set_ylabel("Measured distance (m)")
                if di>=3:ax.set_xlabel("Viewing angle")
            fig.colorbar(im,ax=axes,shrink=.94,aspect=35,pad=.015,label=f"Mean confidence / {material}, {light}, UV on")
            note=(" The supplied daytime Clean/UV-on labels contain a visible material-label inconsistency; the original labels are retained pending review." if light=="day" and material=="clean" and not np.all(np.isfinite(confidence[:,li,mi,1])) else "")
            caption=(f"{light.title()} {material.title()} stop-sign confidence under UV activation across six detectors. "
                     "Each cell averages the three supplied files at that distance and angle. All pose matrices use the same [0,1] scale; darker blue indicates lower confidence. "
                     "Measured distances of 1–5 m correspond to full-scale angular-size equivalents of 2.5–12.5 m."+note)
            save(fig,output,f"pose_{light}_{material}",caption,figures)


def distributions(rows,output,figures,threshold):
    colors=("#6B7280","#0072B2","#D55E00")
    for light in LIGHTING:
        fig,axes=plt.subplots(2,3,figsize=(7,3.8),sharex=True,sharey=True)
        for di,ax in enumerate(axes.ravel()):
            for mi,material in enumerate(MATERIALS):
                for ui,uv in enumerate(STATES):
                    values=np.sort([r["stop_confidence"] for r in rows if r["detector"]==DETECTORS[di] and r["lighting"]==light and r["material"]==material and r["uv_state"]==uv])
                    ax.step(np.r_[0,values,1],np.r_[0,np.arange(1,len(values)+1)/len(values),1],
                            where="post",color=colors[mi],linestyle="--" if ui==0 else "-")
            ax.axvline(threshold,color="#9CA3AF",linestyle=":",linewidth=.65)
            ax.set(title=NAMES[di],xlim=(0,1),ylim=(0,1.02),xticks=[0,.2,.4,.6,.8,1])
            ax.grid(color="#e3e8ee",linewidth=.5)
        handles=[Line2D([],[],color=c,label=m.title()) for m,c in zip(MATERIALS,colors)]
        handles += [Line2D([],[],color="#475569",linestyle="--",label="UV off"),Line2D([],[],color="#475569",label="UV on")]
        fig.legend(handles=handles,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.53,-.005))
        fig.supxlabel("Stop-sign confidence",y=.065,fontsize=8)
        fig.supylabel("Fraction of captures at or below confidence",x=.008,fontsize=8)
        fig.subplots_adjust(left=.075,right=.995,top=.93,bottom=.2,hspace=.42,wspace=.16)
        save(fig,output,f"confidence_distribution_{light}",
             f"{light.title()} empirical confidence distributions across all six detectors. Each material/UV curve contains all 75 supplied captures over the 25 poses. "
             f"The vertical line marks confidence {threshold:g}; the curve height there is the descriptive low-confidence rate, including clean failures. "
             "Colors denote materials; dashed and solid lines show UV off and on. These are image-wide confidence distributions, not localized misclassification or conditional attack success rates.",figures)


def export_values(rows,confidence,output):
    correction_file=ROOT/"paper/cvpr2027/evidence/physical_label_corrections.json"
    corrections={r["image"]:r for r in json.loads(correction_file.read_text())["corrections"]} if correction_file.exists() else {}
    flat=[]
    for row in rows:
        flat.append({k:row[k] for k in ("detector","image","material","lighting","uv_state","repeat","distance_m","angle_deg","stop_confidence")})
        flat[-1]["equivalent_distance_m"]=2.5*row["distance_m"]
        flat[-1]["included_in_corrected_analysis"]=row["image"] not in corrections
        flat[-1]["verified_material"]=corrections[row["image"]]["verified_material"] if row["image"] in corrections else row["material"]
    with (output/"image_level_results.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    records=[]
    for di,detector in enumerate(DETECTORS):
        for li,light in enumerate(LIGHTING):
            for mi,material in enumerate(MATERIALS):
                for pi,(distance,angle) in enumerate(( (d,a) for d in DISTANCES for a in ANGLES )):
                    records.append(dict(detector=detector,lighting=light,material=material,distance_m=distance,
                                        equivalent_distance_m=distance*2.5,angle_deg=angle,
                                        confidence_off=float(confidence[di,li,mi,0,pi]),
                                        confidence_on=float(confidence[di,li,mi,1,pi]) if np.isfinite(confidence[di,li,mi,1,pi]) else ""))
    with (output/"pose_level_results.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)


def gallery(output,figures,provenance,source):
    items=[]
    for f in figures:
        name=f["name"]
        items.append(f'<section><h2>{html.escape(name.replace("_"," ").title())}</h2><a href="{name}.pdf"><img loading="lazy" src="{name}.png" alt="{html.escape(name)}"></a><p>{html.escape(f["caption"])}</p><p><a href="{name}.pdf">PDF</a> · <a href="{name}.png">PNG</a> · <a href="{name}.svg">SVG</a></p></section>')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Additional physical evaluation results</title><style>body{max-width:1080px;margin:35px auto;padding:0 20px;background:#f4f6f8;color:#1e293b;font:15px Arial}p{line-height:1.65}section{background:white;border:1px solid #dce3eb;border-radius:8px;padding:24px;margin:24px 0}h2{font-size:20px}img{width:100%;height:auto}a{color:#1559a9}</style><h1>Physical evaluation · additional appendix figures</h1><p>Daytime close-ups, remaining UV-on pose matrices, complete UV-off/on distance and angle curves, and confidence distributions. All quantitative plots retain the original labels and all supplied results. The existing appendix contains the nighttime Spray pose matrix, completing the material/lighting grid.</p><p><b>Source-label note:</b> the daytime frontal image labeled Clean / UV on visibly contains patch-like markings. It is included as labeled, without altering the image or measurements, and flagged for source review.</p><p><a href="image_level_results.csv">All 5,400 image-level values</a> · <a href="pose_level_results.csv">All 900 pose/material/lighting values</a></p>'''
    (output/"index.html").write_text(page+"".join(items)+"</html>",encoding="utf-8")
    manifest=dict(predictions=5400,source_files={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob("*/predictions.jsonl")},
                  selected_images=provenance,figures=figures)
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"runs/physical_images")
    parser.add_argument("--output",type=Path,default=ROOT/"runs/figures/physical_supplement")
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    config,rows=read_results(args.input)
    confidence,_,counts,_=collect(rows,config["threshold"])
    if not np.all((counts==3)|(counts==0)):raise ValueError("Unequal pose counts require review")
    style();figures=[]
    provenance=photographs(args.input,config,output,figures,lighting="day",name="day_physical_examples",angle_deg=10)
    remaining_matrices(confidence,output,figures)
    confidence_curves(confidence,output,figures,config["threshold"])
    distributions(rows,output,figures,config["threshold"])
    export_values(rows,confidence,output)
    gallery(output,figures,provenance,args.input)
    print(f"Created {len(figures)} supplementary figure sets: {output/'index.html'}")


if __name__=="__main__":main()
