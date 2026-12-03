#!/usr/bin/env python3
"""Bundle all locally available five-method run data without rewriting results."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOP = "DIRP_All_Baseline_Runs"
DETECTORS = ["yolo8", "yolo11", "fasterrcnn_v2", "fcos", "retinanet_v2", "rtdetr"]


def csv_bytes(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/exports/DIRP_All_Baseline_Runs.zip")
    args = parser.parse_args()
    output = ROOT/args.output
    if output.exists():
        raise FileExistsError(f"Choose a new archive name: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    selected = {}

    def add(path, destination, category, required=True):
        if not path.is_file():
            if required:
                raise FileNotFoundError(path)
            return
        if destination in selected:
            raise ValueError(f"Duplicate archive destination: {destination}")
        selected[destination] = (path, category)

    def tree(path, destination, category):
        if not path.is_dir():
            raise FileNotFoundError(path)
        for f in sorted(path.rglob("*")):
            if f.is_file():
                add(f, str(Path(destination)/f.relative_to(path)).replace("\\", "/"), category)

    tree(ROOT/"runs/paper_data/compare", "data/original_three", "original_three")
    tree(ROOT/"results/imported/modern_baselines_results/runs/modern_baselines_14h",
         "data/modern_initial_server", "initial_server")
    tree(ROOT/"results/imported/modern_baselines_v3_results/runs/modern_baselines_v3_rgb",
         "data/modern_v3_server", "v3_server")
    pilots = []
    for path in sorted((ROOT/"runs").iterdir()):
        if path.is_dir() and path.name.startswith(("modern_pilot_", "modern_v3_", "rapid_modern_")):
            if any(f.is_file() for f in path.rglob("*")):
                tree(path, "data/local_pilots/"+path.name, "local_pilots")
                pilots.append(path.name)
    tree(ROOT/"runs/modern_baseline_figures_v3", "figures_and_tables", "figures_and_tables")
    for path in sorted((ROOT/"_runs").glob("modern_baseline_validation*.json")):
        add(path, "audits/"+path.name, "audits")
    for directory in ["baselines", "detectors", "envs", "utils", "patchrl"]:
        for path in sorted((ROOT/directory).rglob("*.py")):
            add(path, "code/current/"+path.relative_to(ROOT).as_posix(), "current_code")
    tools = ["run_rapid_modern_baselines.py", "run_modern_baseline_pilot.py",
             "run_rapid_baselines_linux.sh", "run_rapid_baselines_v3_linux.sh",
             "setup_rapid_baselines_blackwell.sh", "plot_modern_baseline_comparison.py",
             "package_all_baseline_runs.py", "run_baselines_compare.sh", "aggregate_baselines.py",
             "eval_policy.py", "tabulate_angle_compare.py", "make_grid_overlay.py"]
    for name in tools:
        add(ROOT/"tools"/name, "code/current/tools/"+name, "current_code")
    for path in sorted(ROOT.glob("train_*.py")):
        add(path, "code/current/"+path.name, "current_code")
    for path in sorted((ROOT/"configs").rglob("*")):
        if path.is_file() and path.suffix in (".json", ".yaml", ".yml", ".toml"):
            add(path, "code/current/"+path.relative_to(ROOT).as_posix(), "current_code")
    for relative in ["requirements.txt", ".gitattributes",
                     "tests/test_rapid_modern_baselines.py", "tests/test_budgeted_baselines.py",
                     "docs/RAPID_MODERN_BASELINES.md"]:
        add(ROOT/relative, "code/current/"+relative, "current_code")
    add(ROOT/"artifacts/exports/DIRP_Modern_Baselines_Blackwell.zip", "code/initial_runner_bundle.zip", "initial_code")
    for name in ["stop_sign.png", "stop_sign_uv.png", "pole.png"]:
        add(ROOT/"data"/name, "inputs/data/"+name, "benchmark_inputs")
    tree(ROOT/"data/backgrounds", "inputs/data/backgrounds", "benchmark_inputs")
    for name in ["yolov8n.pt", "yolo11n.pt"]:
        add(ROOT/"weights"/name, "inputs/weights/"+name, "benchmark_inputs")

    catalog, missing = [], []
    for detector in DETECTORS:
        folder = ROOT/"runs/paper_data/compare"/f"{detector}_N5_seed1000"
        original = json.loads((folder/"compare_summary.json").read_text())
        for method, key in [("DIRP", "ppo"), ("Greedy", "greedy"), ("Random", "random")]:
            for row in original["episodes"][key]:
                catalog.append(dict(group="original_three", detector=detector, method=method,
                    seed=row["seed"], status="saved_completed", candidates_or_trials=50 if method=="Random" else "",
                    record="data/original_three/"+folder.name+"/compare_summary.json"))
        for key in ["model", "vecnorm"]:
            reference = original["ppo"].get(key)
            if reference:
                path = ROOT/reference
                if path.is_file():
                    add(path, "inputs/"+Path(reference).as_posix().lstrip("./"), "policy_checkpoints")
                else:
                    missing.append(dict(detector=detector, type=key, recorded_path=reference))
    for destination, (path, category) in list(selected.items()):
        if path.name == "result.json" and category in ["initial_server", "v3_server", "local_pilots"]:
            row = json.loads(path.read_text())
            catalog.append(dict(group=category, detector=row.get("detector", ""), method=row.get("method", ""),
                seed=row.get("seed", ""), status=row.get("status", ""),
                candidates_or_trials=row.get("evaluated_candidates", ""), record=destination))

    totals = Counter(category for _, category in selected.values())
    raw_bytes = sum(path.stat().st_size for path, _ in selected.values())
    inventory = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        description="All locally available experiment data for DIRP/Greedy/Random/FIPatch/IMPACT",
        file_counts=dict(totals), payload_files=len(selected), payload_bytes=raw_bytes,
        local_pilot_directories=pilots, missing_policy_artifacts=missing,
        catalog_note="Catalog lists main comparison seed groups and detected modern search results. The file manifest covers every payload file, including extra original runs, auxiliary angle replay, and calibration.",
        # Exact duplicate ZIPs may be discarded after byte verification. The
        # retained extracted evidence is still packaged and hashed below.
        downloaded_archive_sha256={name: hashlib.sha256((ROOT/"artifacts/exports"/name).read_bytes()).hexdigest()
            for name in ["modern_baselines_results.zip", "modern_baselines_v3_results.zip"] if (ROOT/"artifacts/exports"/name).exists()})
    readme = f"""# DIRP: all available five-method baseline run data

## Main results

`data/modern_v3_server/comparison.csv` is the latest five-method comparison.
Its `comparison.md`, `per_seed.csv`, `run_status.json`, and `audit_review.json`
provide the readable results, seed records, completion check, and data audit.
The v3 server run completed all 60 new searches in 5 h 16 min: 1,500 candidate
evaluations per search. DIRP, Greedy, and Random were read from saved records.

## Contents

- `data/original_three/`: the entire available original comparison folder,
  including six detectors' DIRP episode/summary JSONs, Greedy and Random run
  directories, step logs, final images, TensorBoard events, and run lists.
  Extra saved run folders and the auxiliary angle-replay directory are retained.
- `data/modern_initial_server/`: the entire first downloaded server run,
  including the original 0%-ASR results, traces, best patches, calibration,
  source pins, manifests, software settings, and its audit. These are a
  different protocol from revision 3 and must not be pooled with it.
- `data/modern_v3_server/`: the entire final downloaded revision-3 server run.
- `data/local_pilots/`: all {len(pilots)} nonempty local modern pilot/smoke/
  development run directories; these are diagnostic results, not extra
  independent final benchmark replications. Failed/incomplete attempts remain.
- `figures_and_tables/`: all current PNG/PDF figures, CSV/LaTeX/Markdown tables,
  and the figure source-data/provenance files.
- `code/current/`: the current relevant runner, evaluator, optimizer, renderer,
  detector, training, plotting, tests, requirements, and setup sources. This
  snapshot is not claimed to reproduce the original saved DIRP training code.
- `code/initial_runner_bundle.zip`: the original standalone runner bundle,
  retained unchanged as a source/settings snapshot for the first protocol.
- `inputs/`: benchmark sign/pole/background assets and the two available YOLO
  detector weight files. Other detector backbones use the downloads specified
  by their implementations and manifests; cached backbones are not embedded.
- `audits/`: the locally saved implementation/pilot validation reports.

## Inventory and integrity

`archive_manifest.csv` lists every payload path, original repository path,
category, byte size and SHA-256. Generated README/catalog/inventory files are
also hashed; the manifest does not hash itself. `run_catalog.csv` indexes main
saved seed groups and detected modern search records. `dataset_inventory.json`
records counts, source-download checksums and missing original policy files.
Every source payload is copied byte-for-byte; no measurements are rewritten.

There are {len(missing)} referenced DIRP policy/normalization artifacts absent
from this checkout. The original DIRP episode measurements are included, but
the original policy checkpoints and training histories cannot be reconstructed
from summary JSONs. This is all data available locally, not a claim that every
artifact originally generated on the server is present. Terminal/nohup logs
outside the downloaded run folders are not available here. Modern traces save
every candidate's metrics; only the recorded best patches/images were saved.

## Interpretation

- FIPatch and IMPACT are detector/UV adaptations, not native-paper reproductions.
- ASR uses clean-eligible activated confidence <=0.20. New-method Joint ASR also
  checks area <=0.30 and daylight preservation. The original area setting was
  a soft penalty; saved methods' joint success is not established by their ASR.
- Revision 3 has 11/30 IMPACT confidence successes and 0/30 FIPatch successes;
  none satisfies the stricter joint check. Successful IMPACT patches use about
  half the sign. These outcomes are preserved, including unsuccessful runs.
- Random results use all 50 recorded trials per saved seed group, not just the
  selected best-of-50 candidate. Extra run folders are not automatically pooled.
- Random timing is per recorded candidate; other timing is per search/episode.
  DIRP training is excluded and saved/new timings use different hardware.
- Same seed IDs do not establish exact old-scene reproduction. The v3 report
  retains the 38 clean-reference differences above 0.001. The same two new
  methods' scene contracts match each other within each detector/seed.
- Seed 1000 was used for development pilots; those pilots are not independent
  holdout validation. Preserve this provenance when reporting results.

## Regenerate the latest figures from the included CSV

After installing the plotting dependencies, from `code/current/`:

```bash
python tools/plot_modern_baseline_comparison.py \\
  --input ../../data/modern_v3_server/comparison.csv \\
  --output ../../figures_and_tables/regenerated
```

Do not mix or silently substitute the initial and revision-3 protocols. See
`code/current/docs/RAPID_MODERN_BASELINES.md` and each run's manifest for settings.
"""
    generated = {"README.md": readme.encode("utf-8"),
        "dataset_inventory.json": (json.dumps(inventory, indent=2)+"\n").encode(),
        "run_catalog.csv": csv_bytes(catalog, ["group", "detector", "method", "seed", "status", "candidates_or_trials", "record"])}
    manifest = []
    print(f"Packaging {len(selected)} payload files ({raw_bytes/1048576:.1f} MiB).", flush=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for destination, (path, category) in sorted(selected.items()):
            data = path.read_bytes()
            info = zipfile.ZipInfo.from_file(path, TOP+"/"+destination)
            info.compress_type = zipfile.ZIP_DEFLATED
            if path.suffix == ".sh":
                info.create_system = 3
                info.external_attr = 0o100755 << 16
            archive.writestr(info, data, compresslevel=6)
            manifest.append(dict(path=destination, source=path.relative_to(ROOT).as_posix(),
                category=category, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        for destination, data in generated.items():
            archive.writestr(TOP+"/"+destination, data)
            manifest.append(dict(path=destination, source="generated", category="archive_metadata",
                bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        archive.writestr(TOP+"/archive_manifest.csv", csv_bytes(manifest,
            ["path", "source", "category", "bytes", "sha256"]))
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP CRC failure: {bad}")
        assert len(archive.namelist()) == len(manifest)+1
        for row in manifest:
            data = archive.read(TOP+"/"+row["path"])
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise RuntimeError(f"Archived payload hash mismatch: {row['path']}")
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix+".sha256").write_text(checksum+"  "+output.name+"\n")
    print(json.dumps(dict(archive=str(output), size_mib=output.stat().st_size/1048576,
        archived_files=len(manifest)+1, missing_policy_artifacts=len(missing),
        crc_and_payload_hashes="verified", sha256=checksum), indent=2), flush=True)


if __name__ == "__main__":
    main()
