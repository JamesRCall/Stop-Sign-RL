"""Verify the supplementary physical confidence exports using Python 3.10+."""

import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
PHYSICAL = ROOT / "figures" / "supplementary_final"
DETECTORS = ("yolo8", "yolo11", "fasterrcnn_v2", "fcos", "retinanet_v2", "rtdetr")
LIGHTING = ("day", "night")
MATERIALS = ("clean", "paint", "spray")
STATES = ("off", "on")
DISTANCES = (1, 2, 3, 4, 5)
ANGLES = (-20, -10, 0, 10, 20)
CAPTURE_INDICES = (1, 2, 3)
THRESHOLD = 0.20


def records(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pose_key(row):
    return (row["detector"], row["lighting"], row["material"],
            float(row["distance_m"]), float(row["angle_deg"]))


def verify_image_scores(rows):
    expected = set(product(DETECTORS, LIGHTING, MATERIALS, DISTANCES, ANGLES,
                           STATES, CAPTURE_INDICES))
    image_ids_by_capture = defaultdict(set)
    scores = defaultdict(list)
    for row in rows:
        pose = pose_key(row)
        state = row["uv_state"]
        capture = (*pose[1:], state, int(row["capture_index"]))
        key = (pose[0], *capture)
        require(key in expected, f"Unexpected or duplicate measurement: {key}")
        expected.remove(key)
        score = float(row["stop_confidence"])
        require(0 <= score <= 1, f"Confidence outside [0, 1]: {key}")
        require(float(row["equivalent_distance_m"]) == 2.5 * pose[3],
                f"Invalid equivalent distance: {key}")
        image_ids_by_capture[capture].add(row["image_id"])
        scores[(*pose, state)].append(score)

    require(not expected, f"Missing {len(expected)} detector measurements")
    require(all(len(ids) == 1 for ids in image_ids_by_capture.values()),
            "Detectors disagree on image IDs for the same capture")
    expected_ids = {f"img_{number:04d}" for number in range(1, 901)}
    require(set().union(*image_ids_by_capture.values()) == expected_ids,
            "Image IDs must identify 900 distinct captures")
    return scores


def verify_pose_means(rows, scores):
    means = {key: mean(values) for key, values in scores.items()}
    remaining = set(means)
    for row in rows:
        pose = pose_key(row)
        require(float(row["equivalent_distance_m"]) == 2.5 * pose[3],
                f"Invalid equivalent distance: {pose}")
        for state in STATES:
            key = (*pose, state)
            require(key in remaining, f"Unexpected or duplicate pose: {key}")
            remaining.remove(key)
            require(int(row[f"captures_{state}"]) == len(scores[key]),
                    f"Capture count mismatch: {key}")
            require(isclose(float(row[f"confidence_{state}"]), means[key], abs_tol=1e-12),
                    f"Confidence mean mismatch: {key}")
    require(not remaining, f"Missing {len(remaining)} pose-state means")
    return means


def verify_control_comparisons(rows, means):
    remaining = set(DETECTORS)
    for row in rows:
        detector = row["detector"]
        require(detector in remaining, f"Unexpected or duplicate detector: {detector}")
        remaining.remove(detector)
        poses = list(product(DISTANCES, ANGLES))
        day_means = {
            material: mean(means[detector, "day", material, *pose, "off"] for pose in poses)
            for material in MATERIALS
        }
        eligible = [pose for pose in poses
                    if means[detector, "night", "clean", *pose, "on"] > THRESHOLD]
        low = sum(means[detector, "night", "spray", *pose, "on"] <= THRESHOLD
                  for pose in eligible)
        for material in ("paint", "spray"):
            difference = day_means[material] - day_means["clean"]
            require(isclose(float(row[f"daylight_off_{material}_minus_clean"]),
                            difference, abs_tol=1e-12), f"Daytime control mismatch: {detector}")
        require(int(row["total_contexts"]) == len(poses)
                and int(row["night_clean_uv_on_mean_over_020_contexts"]) == len(eligible)
                and int(row["night_spray_mean_at_most_020_with_clean_above"]) == low,
                f"Nighttime control mismatch: {detector}")
    require(not remaining, f"Missing control comparisons for {sorted(remaining)}")


def main():
    images = records(PHYSICAL / "image_level_results.csv")
    poses = records(PHYSICAL / "pose_level_results.csv")
    controls = records(Path(__file__).with_name("physical_control_comparisons.csv"))
    scores = verify_image_scores(images)
    means = verify_pose_means(poses, scores)
    verify_control_comparisons(controls, means)
    print(f"Verified {len(images):,} confidence scores, {len(poses):,} pose summaries, "
          f"and {len(controls)} detector control comparisons.")


if __name__ == "__main__":
    main()
