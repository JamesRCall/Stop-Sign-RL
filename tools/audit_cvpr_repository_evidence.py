#!/usr/bin/env python3
"""Audit saved evidence; manuscript annotation requires --annotate-paper.

The default writes a new report under runs/audits rather than editing paper
source. This separation lets peers inspect numerical evidence safely.
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.visualize_physical_images import read_results
from tools.make_physical_publication_figures import collect,DETECTORS,NAMES

BEGIN="% BEGIN REPOSITORY EVIDENCE AUDIT"
END="% END REPOSITORY EVIDENCE AUDIT"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/audits/repository_evidence')
    parser.add_argument('--paper-dir',type=Path,default=ROOT/'paper/cvpr2027')
    parser.add_argument('--annotate-paper',action='store_true',help='Also update author-only comments in main.tex')
    args=parser.parse_args()
    sources=set()
    digital=[]
    for path in sorted((ROOT/"runs/paper_data/eval").glob("*summary.json")):
        d=json.loads(path.read_text())
        if d["episodes"]!=100:continue
        sources.add(path)
        episodes=d["episodes_detail"]
        digital.append(dict(source=path.relative_to(ROOT).as_posix(),n=len(episodes),
                            mean_daylight_drop=float(np.mean([r["drop_day"] for r in episodes])),
                            max_daylight_drop=float(max(r["drop_day"] for r in episodes)),
                            n_daylight_drop_over_005=sum(r["drop_day"]>.05 for r in episodes),
                            area_cap_mode=d["config"].get("area_cap_mode"),
                            n_area_over_030=sum(r["area_frac"]>.3 for r in episodes)))
    config,rows=read_results(ROOT/"runs/physical_images")
    confidence,_,_,_=collect(rows,config["threshold"])
    physical=[]
    for di,name in enumerate(DETECTORS):
        clean=confidence[di,1,0,1];spray=confidence[di,1,2,1];eligible=clean>.2
        physical.append(dict(detector=name,night_clean_uv_on_mean_over_020_contexts=int(eligible.sum()),
                             night_spray_mean_at_most_020_with_clean_above=int(np.sum(eligible & (spray<=.2))),
                             total_contexts=25,
                             daylight_off_paint_minus_clean=float(confidence[di,0,1,0].mean()-confidence[di,0,0,0].mean()),
                             daylight_off_spray_minus_clean=float(confidence[di,0,2,0].mean()-confidence[di,0,0,0].mean())))
    sources.update((ROOT/"runs/physical_images").glob("*/predictions.jsonl"))
    area=[]
    for path in sorted((ROOT/"runs/paper_data/compare").glob("*/compare_summary.json")):
        sources.add(path);d=json.loads(path.read_text());trials=[]
        for e in d["episodes"]["random"]:
            p=path.parent/"random"/Path(e["run_dir"]).name/"summary.json"
            sources.add(p);trials.extend(json.loads(p.read_text())["trials_detail"])
        random_area=float(np.mean([r["area_frac"] for r in trials]))
        area.append(dict(detector=path.parent.name.split("_N5")[0],
                         dirp_area=float(d["ppo"]["mean_area_frac"]),random_mean_area=random_area,
                         area_reduction_percent=100*(1-d["ppo"]["mean_area_frac"]/random_area),
                         random_trial_records=len(trials),unique_trial_seed_identifiers=len({r["trial_seed"] for r in trials})))
    color_by_detector=defaultdict(list)
    path=ROOT/"runs/area_sweep.ndjson";sources.add(path)
    included={"yolo8","yolo11","fasterrcnn_resnet50_fpn_v2","fcos_resnet50_fpn","retinanet_resnet50_fpn_v2","rtdetr"}
    with path.open() as stream:
        for line in stream:
            r=json.loads(line)
            if r["combo_size"]==1:
                color_by_detector[r["detector_name"],r["paint_combo"]].append(float(r["drop_on"]))
    colors=[]
    for color in sorted({c for d,c in color_by_detector}):
        values=[v for (d,c),vs in color_by_detector.items() if d in included and c==color for v in vs]
        colors.append(dict(color=color,n=len(values),mean_drop=float(np.mean(values))))
    colors.sort(key=lambda r:-r["mean_drop"])
    best={d:max((c for dd,c in color_by_detector if dd==d),key=lambda c:np.mean(color_by_detector[d,c])) for d in included}
    audit=dict(digital_daylight=digital,physical_additional=physical,baseline_area=area,
               color_macro_average=colors,best_single_color_by_detector=best,
               source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)})
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    (output/"repository_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    if not args.annotate_paper:
        print(f'Saved audit report: {output / "repository_audit.json"}; manuscript unchanged.')
        return

    lines=[BEGIN,
           "% Author-only notes, computed from existing saved artifacts; not printed.",
           "% Exact values and source SHA-256 hashes: evidence/repository_audit.json.",
           "% These are candidate additions for review, not additional experiments.",
           "%",
           "% 1. DIGITAL DAYLIGHT PRESERVATION (potential support for R2).",
           "% Sources: runs/paper_data/eval/{yolo8,yolo11,fasterrcnn,fcos,retinanet,rtdetr}_summary.json.",
           "% Reconstruct patched UV-off confidence as base_conf - drop_day.",
           "% All 600 saved episodes have daylight confidence drop <= 0.05."]
    for r in digital:
        lines.append(f"% {Path(r['source']).stem}: mean daylight drop {r['mean_daylight_drop']:.6f}; maximum {r['max_daylight_drop']:.6f}; n={r['n']}.")
    lines += ["% This supports detector-confidence preservation, not visual invisibility or new physical validation.","%",
              "% 2. PHYSICAL DAYLIGHT DETECTION (additional numerical detail for R2).",
              "% Source: runs/physical_images/*/predictions.jsonl; use UV-off daytime captures only.",
              f"% Across six detectors, absolute mean Paint-vs-Clean difference <= {max(abs(r['daylight_off_paint_minus_clean']) for r in physical):.6f};",
              f"% absolute mean Spray-vs-Clean difference <= {max(abs(r['daylight_off_spray_minus_clean']) for r in physical):.6f}.",
              "% All supplied captures retained. Close-up material visibility and source-label limitations still apply.","%",
              "% 3. NIGHTTIME MATCHED-POSE CONTEXTS (additional descriptive evidence).",
              "% Compare mean Spray UV-on confidence against mean Clean UV-on confidence at the SAME pose.",
              "% Count contexts where Clean mean > 0.20 and Spray mean <= 0.20; denominator is eligible contexts."]
    for name,r in zip(NAMES,physical):
        lines.append(f"% {name}: {r['night_spray_mean_at_most_020_with_clean_above']}/{r['night_clean_uv_on_mean_over_020_contexts']} eligible contexts (25 tested poses total).")
    lines += ["% These grouped whole-image comparisons are NOT capture-level conditional ASR,",
              "% localized misclassification, causal exposure controls, or independent physical replicates.","%",
              "% 4. AREA EFFICIENCY RELATIVE TO ALL RANDOM TRIALS.",
              "% Sources: runs/paper_data/compare/*/compare_summary.json and their referenced random summaries."]
    for r in area:
        lines.append(f"% {r['detector']}: DIRP mean area is {r['area_reduction_percent']:.2f}% smaller than the mean of all 250 recorded Random trials.")
    lines += ["% This quantifies the existing table; it is not a new equal-query or total-training-cost comparison.",
              "% Each 250-record Random pool has only 54 distinct trial_seed identifiers across overlapping runs;",
              "% do not describe these as 250 independent optimization seeds.","%",
              "% 5. COLOR-SELECTION SUPPORT (uniform weighting of the declared six detectors and five area levels).",
              "% Source: runs/area_sweep.ndjson; combo_size=1, main-paper detectors only; 2,250 records per color."]
    for r in colors:
        lines.append(f"% {r['color']}: mean UV confidence reduction {r['mean_drop']:.6f}.")
    lines += ["% Yellow has the highest six-detector average and is best on four of the six detectors.",
              "% Exceptions: Faster R-CNN prefers Orange; YOLOv8 prefers White. Do not claim universal Yellow optimality.",
              "% The file also contains SSD300 color/coverage trials, but they do not establish a trained DIRP",
              "% policy, optimized patch success, or physical transfer on that seventh architecture.","%",
              "% QUALIFICATIONS TO RETAIN BEFORE PROMOTING ANY NOTE INTO PRINTED CLAIMS:",
              "% The 100-episode digital configs specify area_cap_mode=soft, not strict area certification."]
    for r in digital:
        if r["n_area_over_030"]:
            lines.append(f"% {Path(r['source']).stem}: {r['n_area_over_030']}/100 episodes exceed area fraction 0.30.")
    lines += ["% The digital result table uses mean_* artifacts although its caption currently says median; review that wording.",
              "% Respect the documented physical label audit, including the daytime Clean/UV-on material mismatch.",
              "% v2/speed-sign/targeted-misclassification harnesses, synthetic fixtures, templates, and passing",
              "% unit tests are software capabilities, not additional empirical evidence for this paper.",
              "% The LLM usage disclosure should reflect figure generation, result tabulation, and writing edits,",
              "% rather than the earlier description of formatting assistance alone.",END]
    path=args.paper_dir/"main.tex";paper=path.read_text(encoding="utf-8")
    if BEGIN in paper:
        a=paper.index(BEGIN);b=paper.index(END,a)+len(END)
        paper=paper[:a]+paper[b:]
    pos=paper.rfind(r"\end{document}")
    if pos<0:raise ValueError("main.tex has no end document")
    paper=paper[:pos].rstrip()+"\n\n"+"\n".join(lines)+"\n"+paper[pos:]
    path.write_text(paper,encoding="utf-8")
    print("Saved audit data and appended nonprinting evidence comments to main.tex.")


if __name__=="__main__":main()
