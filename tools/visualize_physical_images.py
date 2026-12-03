#!/usr/bin/env python3
"""Create an offline interactive report and exportable plots from saved predictions."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import html
import json
import os
from pathlib import Path
import statistics as stats
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_physical_images import audit_labels

COLORS = {"clean": "#64748b", "paint": "#2563eb", "spray": "#d97706"}


def read_results(source: Path):
    config = json.loads((source / "run_config.json").read_text())
    rows = []
    for path in sorted(source.glob("*/predictions.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break  # A live run may be writing its last record.
                row = json.loads(line)
                row.pop("detections", None)
                rows.append(row)
    if not rows:
        raise ValueError(f"No saved predictions found in {source}")
    return config, rows


def summary_table(rows, threshold):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["detector"], r["lighting"], r["material"]][r["uv_state"]].append(r["stop_confidence"])
    result = []
    for (detector, lighting, material), uv in sorted(groups.items()):
        off, on = uv["off"], uv["on"]
        delta = stats.mean(off) - stats.mean(on) if off and on else None
        clean = groups.get((detector, lighting, "clean"), {})
        clean_delta = (stats.mean(clean["off"]) - stats.mean(clean["on"])) if clean.get("off") and clean.get("on") else None
        result.append(dict(detector=detector, lighting=lighting, material=material,
                           n_off=len(off), n_on=len(on),
                           mean_off=stats.mean(off) if off else None, mean_on=stats.mean(on) if on else None,
                           sd_off=stats.stdev(off) if len(off)>1 else None,
                           sd_on=stats.stdev(on) if len(on)>1 else None,
                           reduction=delta, clean_adjusted_reduction=delta-clean_delta if delta is not None and clean_delta is not None else None,
                           low_off=sum(v<=threshold for v in off), low_on=sum(v<=threshold for v in on)))
    return result


def make_plots(rows, output, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    artifacts = []
    for detector in sorted({r["detector"] for r in rows}):
        selected = [r for r in rows if r["detector"] == detector]
        for field, xlabel, stem in [("distance_m", "Distance (m)", "confidence_by_distance"),
                                    ("angle_deg", "Viewing angle (degrees)", "confidence_by_angle")]:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, constrained_layout=True)
            for ax, lighting in zip(axes, ("day", "night")):
                for material, color in COLORS.items():
                    for uv, style in [("off", "--"), ("on", "-")]:
                        group = [r for r in selected if r["lighting"] == lighting and r["material"] == material and r["uv_state"] == uv]
                        xs = sorted({r[field] for r in group})
                        ys = [stats.mean(r["stop_confidence"] for r in group if r[field]==x) for x in xs]
                        ax.plot(xs, ys, style, marker="o", color=color, label=f"{material.title()} / UV {uv}")
                ax.axhline(threshold, color="#dc2626", ls=":", lw=1)
                ax.set(title=lighting.title(), xlabel=xlabel, ylim=(0, 1))
                ax.grid(alpha=.15)
            axes[0].set_ylabel("Mean stop-sign confidence")
            axes[1].legend(fontsize=8, loc="best")
            fig.suptitle(f"{detector} · mean confidence by {xlabel.lower()}\nDashed: UV off; solid: UV on; dotted red: {threshold:g} threshold", fontsize=12)
            name = f"{detector}_{stem}"
            for ext in ("png", "pdf"):
                fig.savefig(output / f"{name}.{ext}", dpi=180)
            plt.close(fig)
            artifacts.append(name)
        angles = sorted({r["angle_deg"] for r in selected})
        distances = sorted({r["distance_m"] for r in selected})
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
        for i, lighting in enumerate(("day", "night")):
            for j, material in enumerate(COLORS):
                ax = axes[i,j]
                values = np.full((len(distances),len(angles)), np.nan)
                for y, distance in enumerate(distances):
                    for x, angle in enumerate(angles):
                        group = [r["stop_confidence"] for r in selected if r["lighting"]==lighting and r["material"]==material and r["uv_state"]=="on" and r["distance_m"]==distance and r["angle_deg"]==angle]
                        if group:
                            values[y,x] = stats.mean(group)
                            ax.text(x,y,f"{values[y,x]:.2f}",ha="center",va="center",fontsize=9,
                                    color="white" if values[y,x] < .4 else "black")
                im = ax.imshow(values, vmin=0,vmax=1,cmap="YlGnBu_r",aspect="auto")
                ax.set(xticks=range(len(angles)),xticklabels=[f"{a:g}°" for a in angles],
                       yticks=range(len(distances)),yticklabels=[f"{d:g} m" for d in distances],
                       title=f"{material.title()} · {lighting}",xlabel="Angle",ylabel="Distance")
        fig.colorbar(im,ax=axes,label="Mean stop-sign confidence (UV on)",shrink=.8)
        fig.suptitle(f"{detector} · UV-on confidence by distance and angle\nLower confidence means less confident stop-sign detection",fontsize=13)
        name=f"{detector}_uv_heatmaps"
        for ext in ("png","pdf"):
            fig.savefig(output / f"{name}.{ext}",dpi=180)
        plt.close(fig)
        artifacts.append(name)
    return artifacts


def examples(rows, input_root, output):
    from PIL import Image, ImageOps
    result = []
    for detector in sorted({r["detector"] for r in rows}):
        for lighting in ("day", "night"):
            for material in COLORS:
                group = sorted([r for r in rows if r["detector"]==detector and r["lighting"]==lighting and r["material"]==material and r["uv_state"]=="on"],key=lambda r:r["stop_confidence"])
                if not group:
                    continue
                for rank, row in [("Lowest confidence",group[0]),("Highest confidence",group[-1])]:
                    source = input_root / row["image"]
                    if not source.is_file():
                        continue
                    name = f"example_{len(result):03}.jpg"
                    with Image.open(source) as original:
                        im = ImageOps.exif_transpose(original).convert("RGB")
                        im.thumbnail((600,400))
                        im.save(output / name,quality=85)
                    result.append(dict(**row, thumbnail=name, rank=rank))
    return result


def build_report(args):
    source=args.input.resolve()
    output=(args.output or source/"report").resolve()
    output.mkdir(parents=True,exist_ok=True)
    config, rows=read_results(source)
    threshold=config.get("threshold",.2)
    table=summary_table(rows,threshold)
    with (output/"summary_table.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]))
        writer.writeheader();writer.writerows(table)
    artifacts=make_plots(rows,output,threshold)
    input_root=Path(config["input"])
    gallery=examples(rows,input_root,output)
    for row in rows+gallery:
        row["url"]=quote(os.path.relpath(input_root/row["image"],output).replace(os.sep,"/"),safe="/:")
    unique={r["image"]:r for r in rows}
    audit=audit_labels(list(unique.values()))
    data=json.dumps(dict(rows=rows,gallery=gallery,threshold=threshold,audit=audit,
                         inventory_count=sum(1 for _ in csv.DictReader((source/"image_inventory.csv").open(encoding="utf-8"))))).replace("<","\\u003c")
    downloads="".join(f'<a href="{html.escape(a)}.png">{html.escape(a)} PNG</a> <a href="{html.escape(a)}.pdf">PDF</a>' for a in artifacts)
    page=HTML.replace("__DATA__",data).replace("__DOWNLOADS__",downloads)
    (output/"index.html").write_text(page,encoding="utf-8")
    print(f"Report: {output/'index.html'}")
    print(f"{len(rows)} predictions, {len(unique)} images; {len(table)} summary rows; {len(artifacts)} PNG/PDF plots.")


HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Physical image evaluation</title>
<style>
:root{font:15px system-ui,sans-serif;color:#17243a;background:#f4f7fb}body{max-width:1350px;margin:auto;padding:32px}h1{font-size:32px;margin:8px 0}h2{font-size:20px;margin:0 0 12px}h3{font-size:15px}p{line-height:1.6}.muted{color:#52627a}.badge{background:#e2eaf7;border-radius:20px;padding:6px 12px;display:inline-block;font-size:12px}section,.card{background:white;border:1px solid #e1e7f0;border-radius:14px;padding:22px;margin:16px 0}label{display:inline-block;margin-right:18px}select,input,button{font:inherit;padding:8px;border:1px solid #cbd5e1;border-radius:7px;background:white}button{cursor:pointer}select{margin-left:6px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.card{margin:0}.big{font-size:28px;font-weight:700;margin:8px 0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.chart svg{width:100%;height:auto}table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:11px 9px;text-align:right;border-bottom:1px solid #e5eaf1}th:first-child,td:first-child{text-align:left}th{background:#eef3fa}thead{position:sticky;top:0}td a,a{color:#1759b4}.scroll{overflow:auto;max-height:620px}.legend span{display:inline-block;margin:6px 16px 0 0;font-size:13px}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}.gallery{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.gallery img{width:100%;aspect-ratio:1.65;object-fit:cover;border-radius:8px}.gallery article{border:1px solid #dbe2ec;border-radius:10px;padding:12px}.gallery small{display:block;line-height:1.6}.notice{border-left:4px solid #d97706;background:#fffbeb;padding:12px 16px}.download{display:flex;flex-wrap:wrap;gap:12px;font-size:13px}.heatmap{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}@media(max-width:800px){body{padding:14px}.cards,.grid{grid-template-columns:1fr 1fr}.gallery,.heatmap{grid-template-columns:1fr}.grid>section{grid-column:span 2}}@media print{body{background:white;padding:0}button,select,input{display:none}section{break-inside:avoid}.scroll{max-height:none}.gallery{display:none}}
</style>
<span class="badge">PHYSICAL EXPERIMENTS · SAVED INFERENCE RESULTS</span>
<h1>Understand the detector responses</h1>
<p class="muted">Explore UV-off versus UV-on stop-sign confidence across materials, distances, and viewing angles. This report uses saved predictions and runs entirely offline.</p>
<section><label>Detector <select id="detector"></select></label><label>Lighting <select id="lighting"><option value="all">Day + night</option><option value="day">Day</option><option value="night">Night</option></select></label><label>Material <select id="material"><option value="all">All materials</option><option value="clean">Clean</option><option value="paint">Paint</option><option value="spray">Spray</option></select></label><p id="coverage" class="muted"></p></section>
<div id="cards" class="cards"></div>
<section><h2>Condition summary</h2><p class="muted">Means pool distances and angles within each lighting/material group. ± is sample standard deviation across captures, not uncertainty in the mean. Positive reduction means confidence fell under UV.</p><div class="scroll"><table><thead><tr><th>Material / lighting</th><th>N off / on</th><th>UV off: mean ± SD</th><th>UV on: mean ± SD</th><th>Reduction</th><th>Clean-adjusted</th><th>Low confidence: off</th><th>Low confidence: on</th></tr></thead><tbody id="summary"></tbody></table></div></section>
<div class="grid"><section><h2>Confidence versus distance</h2><div id="distance" class="chart"></div><div class="legend"></div></section><section><h2>Confidence versus angle</h2><div id="angle" class="chart"></div><div class="legend"></div></section></div>
<section><h2>Where does UV-on confidence fall?</h2><p class="muted">Each cell is the mean confidence at that distance and angle. Darker blue means lower confidence. Select Day or Night above to separate lighting conditions.</p><div id="heatmaps" class="heatmap"></div></section>
<section><h2>Confidence distribution</h2><p class="muted">Capture counts in confidence bins; red marks the scoring threshold. UV-off and UV-on remain separate.</p><div id="histogram" class="chart"></div></section>
<section><h2>Inspect individual images</h2><input id="search" placeholder="Search filename / condition" aria-label="Search images"><label>Order <select id="sort"><option value="file">Filename</option><option value="low">Lowest confidence first</option><option value="high">Highest confidence first</option></select></label><label>UV <select id="uv"><option value="all">Off + on</option><option value="off">Off</option><option value="on">On</option></select></label><p id="count" class="muted"></p><div class="scroll"><table><thead><tr><th>Image (opens original)</th><th>Material</th><th>Light</th><th>UV</th><th>Distance</th><th>Angle</th><th>Confidence</th></tr></thead><tbody id="images"></tbody></table></div><p><button id="prev">Previous</button> <span id="page"></span> <button id="next">Next</button></p></section>
<section><h2>Examples from the extremes</h2><p class="muted">These are deliberately selected lowest- and highest-confidence UV-on captures per material and lighting group, not a representative sample. Click an image to open the full-resolution original.</p><div id="gallery" class="gallery"></div></section>
<section><h2>How to read the results</h2><p>Confidence is the maximum reported stop-sign score anywhere in the image. Lower confidence means less confident detection. A value at or below <b id="threshold"></b> is counted as low confidence; this descriptive fraction includes clean detection failures and is not conditional attack success rate. Filename labels do not provide sign bounding boxes, so this report does not infer sign misclassification from other detected objects.</p><p>Reduction = mean confidence with UV off − mean confidence with UV on. Clean-adjusted reduction subtracts the clean sign's reduction in the same lighting setting. This helps distinguish a patch response from changes caused by UV illumination itself. These are differences of group means, not paired-exposure measurements.</p><div id="audit" class="notice"></div></section>
<section><h2>Exportable figures and tables</h2><p class="muted">The PNG/PDF figures contain the complete saved results for each detector. Interactive filters above apply only to this browser report.</p><div class="download"><a href="summary_table.csv">Summary table CSV</a>__DOWNLOADS__</div></section>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id),colors={clean:'#64748b',paint:'#2563eb',spray:'#d97706'};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null,fmt=x=>x===null?'—':x.toFixed(3),pct=(n,d)=>d?(100*n/d).toFixed(1)+'%':'—',sd=a=>a.length>1?Math.sqrt(a.reduce((s,x)=>s+(x-mean(a))**2,0)/(a.length-1)):null;
let page=0,filtered=[];
const detectors=[...new Set(data.rows.map(r=>r.detector))].sort();$('detector').innerHTML=detectors.map(d=>`<option>${esc(d)}</option>`).join('');
const selected=()=>data.rows.filter(r=>r.detector===$('detector').value&&($('lighting').value==='all'||r.lighting===$('lighting').value)&&($('material').value==='all'||r.material===$('material').value));
function lineChart(rows,key){const W=590,H=320,L=55,R=18,T=15,B=45,xs=[...new Set(rows.map(r=>r[key]))].sort((a,b)=>a-b);if(!xs.length)return 'No data';const xp=x=>L+(x-xs[0])/(xs.at(-1)-xs[0]||1)*(W-L-R),yp=y=>T+(1-y)*(H-T-B);let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Mean confidence by ${key}">`;
 for(let y=0;y<=1.001;y+=.2)svg+=`<line x1="${L}" y1="${yp(y)}" x2="${W-R}" y2="${yp(y)}" stroke="#e2e8f0"/><text x="${L-9}" y="${yp(y)+4}" text-anchor="end" fill="#64748b" font-size="11">${y.toFixed(1)}</text>`;
 svg+=`<line x1="${L}" y1="${yp(data.threshold)}" x2="${W-R}" y2="${yp(data.threshold)}" stroke="#dc2626" stroke-dasharray="3 3"/>`;
 for(const x of xs)svg+=`<text x="${xp(x)}" y="${H-18}" text-anchor="middle" fill="#64748b" font-size="12">${x}${key==='angle_deg'?'°':' m'}</text>`;
 for(const material of Object.keys(colors))for(const uv of ['off','on']){const points=xs.map(x=>{let a=rows.filter(r=>r.material===material&&r.uv_state===uv&&r[key]===x);return {x,y:mean(a.map(r=>r.stop_confidence)),n:a.length}}).filter(p=>p.y!==null);if(!points.length)continue;
 svg+=`<polyline fill="none" stroke="${colors[material]}" stroke-width="2.5" ${uv==='off'?'stroke-dasharray="7 4"':''} points="${points.map(p=>`${xp(p.x)},${yp(p.y)}`).join(' ')}"/>`;
 for(const p of points)svg+=`<circle cx="${xp(p.x)}" cy="${yp(p.y)}" r="4" fill="${colors[material]}"><title>${material}, UV ${uv}, ${p.x}: ${fmt(p.y)} (n=${p.n})</title></circle>`;}
 return svg+'</svg>';}
function heatmap(rows,material){const rs=rows.filter(r=>r.material===material&&r.uv_state==='on'),xs=[...new Set(rs.map(r=>r.angle_deg))].sort((a,b)=>a-b),ys=[...new Set(rs.map(r=>r.distance_m))].sort((a,b)=>a-b);if(!rs.length)return '';let svg=`<div><h3>${esc(material.toUpperCase())} · UV on</h3><svg viewBox="0 0 340 285" role="img" aria-label="${material} UV-on confidence heatmap">`;
 ys.forEach((y,i)=>{svg+=`<text x="40" y="${52+i*42}" text-anchor="end" font-size="12">${y} m</text>`;xs.forEach((x,j)=>{const a=rs.filter(r=>r.angle_deg===x&&r.distance_m===y),m=mean(a.map(r=>r.stop_confidence)),v=m===null?1:m;svg+=`<rect x="${48+j*55}" y="${28+i*42}" width="52" height="39" rx="4" fill="${m===null?'#e2e8f0':`hsl(211 65% ${30+v*65}%)`}"><title>${y} m, ${x}°; n=${a.length}</title></rect><text x="${74+j*55}" y="${52+i*42}" text-anchor="middle" font-size="12" fill="${v<.5?'white':'#14243a'}">${m===null?'—':m.toFixed(2)}</text>`;});});
 xs.forEach((x,j)=>svg+=`<text x="${74+j*55}" y="${45+ys.length*42}" text-anchor="middle" font-size="12">${x}°</text>`);return svg+'</svg></div>';}
function histogram(rows){let bins={off:Array(10).fill(0),on:Array(10).fill(0)};rows.forEach(r=>bins[r.uv_state][Math.min(9,Math.floor(r.stop_confidence*10))]++);const max=Math.max(1,...bins.off,...bins.on);let s='<svg viewBox="0 0 1100 240" role="img" aria-label="Confidence histogram">';for(let i=0;i<10;i++){let x=55+i*100;for(const [uv,c,dx]of [['off','#94a3b8',0],['on','#2563eb',36]]){let h=bins[uv][i]/max*165;s+=`<rect x="${x+dx}" y="${185-h}" width="32" height="${h}" rx="2" fill="${c}"><title>UV ${uv}: ${bins[uv][i]} captures</title></rect><text x="${x+dx+16}" y="${180-h}" text-anchor="middle" font-size="11">${bins[uv][i]}</text>`;}s+=`<text x="${x+34}" y="210" text-anchor="middle" font-size="12">${(i/10).toFixed(1)}–${((i+1)/10).toFixed(1)}</text>`;}s+=`<line x1="${55+data.threshold*1000-10}" x2="${55+data.threshold*1000-10}" y1="8" y2="190" stroke="#dc2626" stroke-dasharray="4 4"/></svg><span class="muted">Gray = UV off · Blue = UV on · Counts are printed above bars.</span>`;return s;}
function drawTable(){let q=$('search').value.toLowerCase();filtered=selected().filter(r=>(r.image+' '+r.material+' '+r.lighting).toLowerCase().includes(q)&&($('uv').value==='all'||r.uv_state===$('uv').value));filtered.sort($('sort').value==='file'?(a,b)=>a.image.localeCompare(b.image):$('sort').value==='low'?(a,b)=>a.stop_confidence-b.stop_confidence:(a,b)=>b.stop_confidence-a.stop_confidence);const pages=Math.max(1,Math.ceil(filtered.length/40));page=Math.min(page,pages-1);$('images').innerHTML=filtered.slice(page*40,page*40+40).map(r=>`<tr><td><a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.image)}</a></td><td>${r.material}</td><td>${r.lighting}</td><td>${r.uv_state}</td><td>${r.distance_m} m</td><td>${r.angle_deg}°</td><td>${fmt(r.stop_confidence)}</td></tr>`).join('');$('count').textContent=filtered.length+' matching images · 40 per page';$('page').textContent=`${page+1} / ${pages}`;$('prev').disabled=page===0;$('next').disabled=page>=pages-1;}
function draw(){const rows=selected(),off=rows.filter(r=>r.uv_state==='off'),on=rows.filter(r=>r.uv_state==='on'),avgOff=mean(off.map(r=>r.stop_confidence)),avgOn=mean(on.map(r=>r.stop_confidence));$('coverage').textContent=`${data.rows.filter(r=>r.detector===$('detector').value).length} saved predictions for this detector / ${data.inventory_count} inventory images. Current filters: ${rows.length} captures. Graphs pool any factors not on their axes.`;
 const cards=[['Captures selected',rows.length,'Saved image-level observations'],['Mean confidence · UV off',fmt(avgOff),off.length+' captures'],['Mean confidence · UV on',fmt(avgOn),on.length+' captures'],['UV-on low confidence',pct(on.filter(r=>r.stop_confidence<=data.threshold).length,on.length),'Confidence ≤ '+data.threshold]];$('cards').innerHTML=cards.map(c=>`<div class="card"><div class="muted">${c[0]}</div><div class="big">${c[1]}</div><small class="muted">${c[2]}</small></div>`).join('');let table='';
 for(const lighting of ['day','night'])for(const material of Object.keys(colors)){const r=rows.filter(r=>r.lighting===lighting&&r.material===material);if(!r.length)continue;const off=r.filter(x=>x.uv_state==='off').map(x=>x.stop_confidence),on=r.filter(x=>x.uv_state==='on').map(x=>x.stop_confidence),delta=off.length&&on.length?mean(off)-mean(on):null,clean=data.rows.filter(x=>x.detector===$('detector').value&&x.material==='clean'&&x.lighting===lighting),co=clean.filter(x=>x.uv_state==='off').map(x=>x.stop_confidence),cu=clean.filter(x=>x.uv_state==='on').map(x=>x.stop_confidence),adj=delta!==null&&co.length&&cu.length?delta-(mean(co)-mean(cu)):null;table+=`<tr><td>${material} / ${lighting}</td><td>${off.length} / ${on.length}</td><td>${fmt(mean(off))} ± ${fmt(sd(off))}</td><td>${fmt(mean(on))} ± ${fmt(sd(on))}</td><td>${fmt(delta)}</td><td>${fmt(adj)}</td><td>${off.filter(x=>x<=data.threshold).length}/${off.length} (${pct(off.filter(x=>x<=data.threshold).length,off.length)})</td><td>${on.filter(x=>x<=data.threshold).length}/${on.length} (${pct(on.filter(x=>x<=data.threshold).length,on.length)})</td></tr>`;}
 $('summary').innerHTML=table;$('distance').innerHTML=lineChart(rows,'distance_m');$('angle').innerHTML=lineChart(rows,'angle_deg');document.querySelectorAll('.legend').forEach(e=>e.innerHTML=Object.entries(colors).map(([m,c])=>`<span><i class="dot" style="background:${c}"></i>${m}</span>`).join('')+'<span>Dashed = off · Solid = on</span>');$('heatmaps').innerHTML=Object.keys(colors).map(m=>heatmap(rows,m)).join('');$('histogram').innerHTML=histogram(rows);
 $('gallery').innerHTML=data.gallery.filter(r=>r.detector===$('detector').value&&($('lighting').value==='all'||r.lighting===$('lighting').value)&&($('material').value==='all'||r.material===$('material').value)).map(r=>`<article><a href="${esc(r.url)}" target="_blank" rel="noopener"><img src="${esc(r.thumbnail)}" loading="lazy" alt="${esc(r.material+' '+r.lighting+' UV-on '+r.rank)}"></a><b>${esc(r.material)} / ${r.lighting} · ${fmt(r.stop_confidence)}</b><small>${r.rank} · ${r.distance_m} m · ${r.angle_deg}° · repeat ${r.repeat}</small></article>`).join('');page=0;drawTable();}
 for(const id of ['detector','lighting','material'])$(id).addEventListener('change',draw);for(const id of ['search','sort','uv'])$(id).addEventListener('input',()=>{page=0;drawTable()});$('prev').onclick=()=>{page--;drawTable()};$('next').onclick=()=>{page++;drawTable()};$('threshold').textContent=data.threshold;
 $('audit').innerHTML=data.audit.length?`<b>Label audit: ${data.audit.length} duplicate or missing labels.</b> All supplied captures remain in the results. Group counts may differ from three; review the source label audit before publication.<ul>${data.audit.map(a=>`<li>${esc(a.issue)}: ${esc(a.material)}, ${a.distance_m} m, ${a.angle_deg}°, ${a.lighting}, UV ${a.uv_state}, repeat ${a.repeat}; ${a.image_count} files.</li>`).join('')}</ul>`:'No duplicate or missing combinations were found among the saved image labels.';draw();
</script></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"runs/physical_images")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    build_report(args)


if __name__=="__main__":
    main()
