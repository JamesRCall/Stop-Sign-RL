#!/usr/bin/env python3
"""Evaluate filename-labeled physical stills with GPU batching and resume.

Inputs are original full-frame photographs; outputs are append-only prediction
journals plus regenerated CSV summaries. Scores are whole-image source-class
maxima, not ROI-localized or clean-conditional attack success. --inventory-only
checks acquisition labels before importing Torch or loading detector weights.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import gc
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
import csv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = {
    "yolo8": ("yolo", None, "yolov8n.pt"),
    "yolo11": ("yolo", None, "yolo11n.pt"),
    "fasterrcnn_v2": ("torchvision", "fasterrcnn_resnet50_fpn_v2", None),
    "fcos": ("torchvision", "fcos_resnet50_fpn", None),
    "retinanet_v2": ("torchvision", "retinanet_resnet50_fpn_v2", None),
    "rtdetr": ("rtdetr", "PekingU/rtdetr_r50vd", None),
}
LABEL = re.compile(
    r"^stop_(clean|paint|spray)_(base|uvon)_(\d+(?:\.\d+)?)m_"
    r"(-?\d+(?:\.\d+)?)_(day|night)_(\d+)__.+$", re.I
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
GROUP = ("detector", "material", "distance_m", "angle_deg", "lighting")
# Bump this version whenever image preparation, inference, or saved scores change.
INFERENCE_VERSION = "physical-images-v1-exif-rgb-fullprecision"
LEGACY_IMPLEMENTATION = "7e60de92fda61cdbafc9f84bb3c2c59124ad57e1a77f5c165d95cf7472368681"
LEGACY_WRAPPERS = "fad1f79e6ea0e79f590169d4e196cbff187bd81972d481e8d9adea632a756073"


def config_differences(previous: dict, current: dict, completed: set[str], wrapper_hash: str) -> list[str]:
    """Permit unused dependencies to be added without mixing incompatible inference."""
    saved = json.loads(json.dumps(previous))
    if saved.get("implementation_sha256") == LEGACY_IMPLEMENTATION and wrapper_hash == LEGACY_WRAPPERS:
        saved["implementation_sha256"] = current["implementation_sha256"]
    versions = saved.setdefault("versions", {})
    dependencies = {"transformers": {"rtdetr"}, "ultralytics": {"yolo8", "yolo11"}}
    for package, models in dependencies.items():
        if package not in versions and package in current["versions"] and not completed.intersection(models):
            versions[package] = current["versions"][package]
    differences = []
    for key in sorted(set(saved) | set(current)):
        if saved.get(key) == current.get(key):
            continue
        if key == "versions":
            for package in sorted(set(versions) | set(current["versions"])):
                if versions.get(package) != current["versions"].get(package):
                    differences.append(f"versions.{package}: {versions.get(package)!r} -> {current['versions'].get(package)!r}")
        else:
            differences.append(f"{key}: {saved.get(key)!r} -> {current.get(key)!r}")
    return differences


def parse_label(path: Path) -> dict:
    match = LABEL.fullmatch(path.stem)
    if not match:
        raise ValueError(f"Unrecognized image label: {path.name}")
    material, uv, distance, angle, lighting, repeat = match.groups()
    return dict(material=material.lower(), uv_state="on" if uv.lower() == "uvon" else "off",
                distance_m=float(distance), angle_deg=float(angle), lighting=lighting.lower(),
                repeat=int(repeat))


def inventory(root: Path) -> list[dict]:
    """Read labels and file identity without decoding, modifying, or inferring."""
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        labels = parse_label(path)
        stat = path.stat()
        rows.append(dict(image=path.relative_to(root).as_posix(), size=stat.st_size,
                         mtime_ns=stat.st_mtime_ns, **labels))
    if not rows:
        raise ValueError(f"No labeled images found in {root}")
    return rows


def audit_labels(rows: list[dict]) -> list[dict]:
    """Report missing/repeated labels; never infer a relabeling or drop a photo.

    The Cartesian grid is formed from observed factor levels. It detects holes
    inside that grid, not conditions that were absent from the entire dataset.
    """
    fields = ("material", "uv_state", "distance_m", "angle_deg", "lighting", "repeat")
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in fields)].append(row["image"])
    issues = []
    for key in itertools.product(*(sorted({r[k] for r in rows}) for k in fields)):
        images = buckets.get(key, [])
        if len(images) != 1:
            issues.append(dict(issue="missing_label" if not images else "duplicate_label",
                               **dict(zip(fields, key)), image_count=len(images), images=";".join(images)))
    return issues


def atomic_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict]):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    tmp.replace(path)


def read_journal(path: Path) -> list[dict]:
    """Recover only an incomplete final record left by interruption."""
    if not path.exists():
        return []
    rows, valid_end = [], 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            rows.append(json.loads(line))  # Corrupt complete records must fail visibly.
            valid_end = stream.tell()
    # Only an incomplete final write is recoverable automatically. Malformed
    # complete JSON or duplicate image rows above must remain visible errors.
    if valid_end != path.stat().st_size:
        with path.open("r+b") as stream:
            stream.truncate(valid_end)
    if len({r["image"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate predictions in {path}")
    return rows


def aggregate(rows: list[dict], threshold: float) -> tuple[list[dict], list[dict]]:
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in GROUP) + (row["uv_state"],)].append(row["stop_confidence"])
    summaries, index = [], {}
    for key, values in sorted(buckets.items()):
        result = dict(zip(GROUP + ("uv_state",), key))
        result.update(n=len(values), confidence_mean=statistics.mean(values),
                      confidence_sd=statistics.stdev(values) if len(values) > 1 else None,
                      low_confidence_rate=sum(v <= threshold for v in values) / len(values))
        summaries.append(result)
        index[key] = result
    effects = []
    for key in sorted({k[:-1] for k in buckets}):
        normal, uv = index.get(key + ("off",)), index.get(key + ("on",))
        if normal is None or uv is None:
            continue
        delta = normal["confidence_mean"] - uv["confidence_mean"]
        clean_key = (key[0], "clean") + key[2:]
        clean_normal, clean_uv = index.get(clean_key + ("off",)), index.get(clean_key + ("on",))
        adjusted = None
        if clean_normal and clean_uv:
            adjusted = delta - (clean_normal["confidence_mean"] - clean_uv["confidence_mean"])
        effects.append(dict(zip(GROUP, key), n_normal=normal["n"], n_uv=uv["n"],
                            confidence_normal=normal["confidence_mean"], confidence_uv=uv["confidence_mean"],
                            confidence_reduction=delta, clean_adjusted_reduction=adjusted))
    return summaries, effects


def export_results(output: Path, threshold: float):
    rows = []
    for name in MODELS:
        rows.extend(read_journal(output / name / "predictions.jsonl"))
    flat = [{k: v for k, v in row.items() if k != "detections"} for row in rows]
    write_csv(output / "predictions.csv", flat)
    summaries, effects = aggregate(rows, threshold)
    write_csv(output / "condition_summary.csv", summaries)
    write_csv(output / "uv_effects.csv", effects)


def duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def eta(seconds: float) -> str:
    finish = datetime.now().astimezone() + timedelta(seconds=seconds)
    return f"{duration(seconds)} remaining; finish ~{finish:%Y-%m-%d %H:%M:%S %Z}"


def load_image(path: Path, max_side: int):
    from PIL import Image, ImageOps
    with Image.open(path) as source:
        original = ImageOps.exif_transpose(source)
        size = original.size
        image = original.convert("RGB")
        if max_side and max(image.size) > max_side:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image, size


def batches(rows: list[dict], batch_size: int, workers: int, root: Path, max_side: int):
    # Prefetch one batch, bounding memory even for full-resolution photographs.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def submit(chunk):
            return [(r, pool.submit(load_image, root / r["image"], max_side)) for r in chunk]
        pending = submit(rows[:batch_size])
        for offset in range(0, len(rows), batch_size):
            current = [(r, future.result()) for r, future in pending]
            pending = submit(rows[offset + batch_size:offset + 2 * batch_size])
            yield current


def infer(detector, images, torch, device):
    """Split OOM batches without changing precision, image sizes, or scoring."""
    try:
        with torch.inference_mode():
            result = detector.infer_detections_batch(images)
        if len(result) != len(images):
            raise RuntimeError("Detector output count does not match input count")
        return result
    except torch.cuda.OutOfMemoryError:
        if len(images) == 1:
            raise
    except RuntimeError as exc:
        # The YOLO wrapper preserves CUDA OOM as the cause of RuntimeError.
        if not isinstance(exc.__cause__, torch.cuda.OutOfMemoryError) or len(images) == 1:
            raise
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    mid = len(images) // 2
    print(f"GPU memory limit: splitting batch {len(images)} -> {mid}+{len(images)-mid}", flush=True)
    return infer(detector, images[:mid], torch, device) + infer(detector, images[mid:], torch, device)


def make_detector(name: str, args):
    from detectors.factory import build_detector
    kind, model, weights = MODELS[name]
    return build_detector(detector_type=kind, detector_model=model,
                          yolo_weights=str(args.weights_dir / weights) if weights else None,
                          device=args.device, conf=args.conf, iou=args.iou)


def release(torch, device):
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def run(args) -> int:
    root, output = args.input.resolve(), args.output.resolve()
    records = inventory(root)
    label_issues = audit_labels(records)
    names = list(MODELS) if args.detectors == "all" else args.detectors.split(",")
    if not names or any(n not in MODELS for n in names) or len(names) != len(set(names)):
        raise ValueError("--detectors must be all or a comma-separated selection of: " + ", ".join(MODELS))
    print(f"Found {len(records)} labeled images; selected: {', '.join(names)}", flush=True)
    if label_issues:
        print(f"Label audit: {len(label_issues)} duplicate/missing condition-repeat labels. "
              "Every supplied image is retained; review label_audit.csv before reporting results.", flush=True)
    if args.inventory_only:
        print("Labels valid. Materials: " + ", ".join(sorted({r['material'] for r in records})))
        print(f"Distance (m): {sorted({r['distance_m'] for r in records})}; angles: {sorted({r['angle_deg'] for r in records})}")
        for issue in label_issues:
            print(json.dumps(issue))
        return 0

    import torch
    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda":
        args.device = "cuda:0"
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this Python environment. Use a CUDA-enabled PyTorch installation or --device cpu.")
        gpu = torch.cuda.get_device_name(torch.device(args.device))
    elif args.device == "cpu":
        gpu = "CPU"
    else:
        raise ValueError("--device must be auto, cpu, cuda, or cuda:N")
    if "rtdetr" in names and importlib.util.find_spec("transformers") is None:
        raise ValueError("RT-DETR requires transformers. Install with: python -m pip install transformers scipy timm")
    for name in names:
        weights = MODELS[name][2]
        if weights and not (args.weights_dir / weights).is_file():
            raise ValueError(f"Missing local weights: {args.weights_dir / weights}")

    output.mkdir(parents=True, exist_ok=True)
    # Keep Ultralytics' incidental settings/cache writes alongside this run.
    yolo_config = output / ".ultralytics"
    yolo_config.mkdir(exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_config))
    fingerprint = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    versions = {}
    for package in ("torch", "torchvision", "ultralytics", "transformers", "Pillow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    wrappers = [ROOT / "detectors" / f for f in
                ("factory.py", "class_names.py", "yolo_wrapper.py", "torchvision_wrapper.py", "transformers_detr_wrapper.py")]
    # Adapter source is part of the resume identity, even for comment-only
    # edits. INFERENCE_VERSION separately versions this file's inference logic;
    # change it when preparation/scoring changes, not for explanatory comments.
    wrapper_bytes = b"".join(p.read_bytes() for p in wrappers)
    wrapper_hash = hashlib.sha256(wrapper_bytes).hexdigest()
    config = dict(schema_version=1, input=str(root), inventory_sha256=fingerprint,
                  conf=args.conf, iou=args.iou, threshold=args.threshold, max_side=args.max_side,
                  batch_size=args.batch_size, device=args.device, hardware=gpu, versions=versions,
                  weights_dir=str(args.weights_dir.resolve()),
                  weights_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in args.weights_dir.glob("*.pt")},
                  implementation_sha256=hashlib.sha256(INFERENCE_VERSION.encode() + wrapper_bytes).hexdigest())
    manifest = output / "run_config.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        completed = {n for n in MODELS if (output / n / "predictions.jsonl").exists()
                     and (output / n / "predictions.jsonl").stat().st_size > 0}
        differences = config_differences(previous, config, completed, wrapper_hash)
        if differences:
            raise ValueError("Output contains incompatible saved results:\n  " + "\n  ".join(differences) +
                             "\nChoose a new --output directory for changed inference settings.")
        if previous != config:
            with (output / "config_history.jsonl").open("a", encoding="utf-8") as history:
                history.write(json.dumps(previous) + "\n")
            print("Compatible dependency/manifest update; existing predictions will be reused.", flush=True)
    atomic_json(manifest, config)
    write_csv(output / "image_inventory.csv", records)
    write_csv(output / "label_audit.csv", label_issues)
    # Resume by image identity, not last batch number: completed rows survive an
    # interruption and are never bought from the detector again on this run.
    done = {name: {r["image"] for r in read_journal(output / name / "predictions.jsonl")} for name in names}
    todo = {name: [r for r in records if r["image"] not in done[name]] for name in names}
    pending_names = [name for name in names if todo[name]]
    print(f"Device: {args.device} ({gpu}). Remaining: {sum(map(len, todo.values()))} image-detector evaluations.", flush=True)
    if not pending_names:
        export_results(output, args.threshold)
        print(f"Already complete. CSV summaries refreshed: {output}")
        return 0

    # Calibrate every selected model before the full run so total ETA uses measured
    # rates for all architectures, rather than extrapolating YOLO speed to R-CNN.
    timings = {}
    sample = [records[round(i * (len(records) - 1) / max(1, min(args.benchmark_images, len(records)) - 1))]
              for i in range(min(args.benchmark_images, len(records)))]
    for name in pending_names:
        print(f"Benchmarking {name} ({len(sample)} images); first-use weight downloads can take extra time...", flush=True)
        started = time.perf_counter()
        det = make_detector(name, args)
        load_seconds = time.perf_counter() - started
        image, _ = load_image(root / sample[0]["image"], args.max_side)
        infer(det, [image], torch, args.device)  # Warm up once per detector, not per image.
        image.close()
        started = time.perf_counter()
        for batch in batches(sample, args.batch_size, args.workers, root, args.max_side):
            infer(det, [item[1][0] for item in batch], torch, args.device)
            for _, (image, _) in batch:
                image.close()
        timings[name] = dict(seconds_per_image=(time.perf_counter() - started) / len(sample), load_seconds=load_seconds)
        del det
        release(torch, args.device)
        print(f"  {name}: {timings[name]['seconds_per_image']:.3f} s/image", flush=True)
    atomic_json(output / "timings.json", timings)
    remaining = sum(len(todo[n]) * timings[n]["seconds_per_image"] + timings[n]["load_seconds"] for n in pending_names)
    print(f"Estimated selected workload: {eta(remaining)} (measured sample; loading/I/O may vary).", flush=True)
    if args.estimate_only:
        return 0

    started_run = time.perf_counter()
    for index, name in enumerate(pending_names):
        print(f"Loading {name} [{index+1}/{len(pending_names)}]...", flush=True)
        det = make_detector(name, args)
        folder = output / name
        folder.mkdir(exist_ok=True)
        processed, elapsed, last_print = 0, 0.0, 0.0
        with (folder / "predictions.jsonl").open("a", encoding="utf-8") as journal:
            started = time.perf_counter()
            for batch in batches(todo[name], args.batch_size, args.workers, root, args.max_side):
                detections = infer(det, [item[1][0] for item in batch], torch, args.device)
                for (record, (image, original_size)), detection in zip(batch, detections):
                    row = dict(detector=name, **{k: v for k, v in record.items() if k not in ("size", "mtime_ns")},
                               width=original_size[0], height=original_size[1], input_width=image.width,
                               input_height=image.height, stop_confidence=float(detection["target_conf"]),
                               top_label=det.id_to_name.get(detection.get("top_class"), ""),
                               top_confidence=float(detection["top_conf"]), detections=detection)
                    journal.write(json.dumps(row, allow_nan=False) + "\n")
                    image.close()
                journal.flush()
                processed += len(batch)
                elapsed = time.perf_counter() - started
                if elapsed - last_print >= args.progress_seconds or processed == len(todo[name]):
                    rate = elapsed / processed
                    remaining_model = (len(todo[name]) - processed) * rate
                    remaining_total = remaining_model + sum(len(todo[n]) * timings[n]["seconds_per_image"] +
                                                           timings[n]["load_seconds"] for n in pending_names[index+1:])
                    print(f"[{name}] {len(done[name])+processed}/{len(records)} | {1/rate:.2f} images/s | "
                          f"detector ETA {duration(remaining_model)} | total {eta(remaining_total)}", flush=True)
                    last_print = elapsed
        del det
        release(torch, args.device)
        export_results(output, args.threshold)
        print(f"{name} complete; results saved.", flush=True)
    print(f"Finished in {duration(time.perf_counter()-started_run)}. Results: {output}", flush=True)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "physical_experiment")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/physical_images")
    parser.add_argument("--detectors", default="all", help="all or comma-separated: " + ",".join(MODELS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2, help="Image decoding/prefetch threads")
    parser.add_argument("--conf", type=float, default=0.01, help="Detection reporting floor; below the 0.20 scoring threshold")
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--max-side", type=int, default=0, help="Optional input resize, 0 preserves originals; use a separate output for changed settings")
    parser.add_argument("--benchmark-images", type=int, default=6)
    parser.add_argument("--progress-seconds", type=float, default=5)
    parser.add_argument("--estimate-only", action="store_true", help="Benchmark selected detectors and print total ETA without evaluating the full dataset")
    parser.add_argument("--inventory-only", action="store_true", help="Validate filename labels without loading models")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.workers, args.benchmark_images) < 1 or args.max_side < 0 or args.progress_seconds <= 0:
        parser.error("batch-size/workers/benchmark-images/progress-seconds must be positive; max-side must be nonnegative")
    if not 0 <= args.conf < args.threshold <= 1 or not 0 < args.iou <= 1:
        parser.error("Require 0 <= conf < threshold <= 1 and 0 < iou <= 1")
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nInterrupted. Completed predictions are saved; rerun the same command to resume.", flush=True)
        return 130
    except (ValueError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
