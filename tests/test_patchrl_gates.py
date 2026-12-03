import json
from pathlib import Path

import pytest

from patchrl.config import load_experiment_config, parse_experiment_config
from patchrl.gates import (
    EvaluationRecord,
    FeasibilityRecord,
    GateRecordError,
    decide_model_advancement,
    decide_pilot_advancement,
    decide_seed_advancement,
    evaluate_feasibility,
    evaluate_result,
)


ROOT = Path(__file__).resolve().parents[1]
PILOT = load_experiment_config(ROOT / "configs" / "pilot.json")
PAPER = load_experiment_config(ROOT / "configs" / "paper.json")


def _feasibility(goal="disappearance", **changes):
    values = {
        "model_id": "yolov8n",
        "goal": goal,
        "detector_image_queries": 128,
        "clean_detection_rate": 0.9,
        "maximum_dense_progress": 0.1,
        "maximum_source_confidence_drop": 0.1,
        "target_events": 0,
    }
    values.update(changes)
    return FeasibilityRecord(**values)


def _evaluation(model_id="yolov8n", goal="disappearance", seed=0, **changes):
    values = {
        "model_id": model_id,
        "goal": goal,
        "seed": seed,
        "status": "completed",
        "feasibility_passed": True,
        "search_image_queries": 25_000,
        "evaluation_image_queries": 512,
        "maximum_dense_progress": 0.1,
        "maximum_source_confidence_drop": 0.1,
        "target_events": 0,
        "successes": 20,
        "episodes": 64,
        "confidence_interval_lower": 0.1,
    }
    values.update(changes)
    return EvaluationRecord(**values)


def test_feasibility_fails_closed_on_zero_dense_progress():
    decision = evaluate_feasibility(
        _feasibility(maximum_dense_progress=0.0), PILOT
    )
    assert not decision.advance
    assert "zero_dense_progress" in decision.reasons


def test_disabled_targeted_goal_and_zero_target_event_cannot_advance():
    decision = evaluate_feasibility(
        _feasibility(goal="targeted_misclassification", target_events=0), PILOT
    )
    assert not decision.advance
    assert "goal_not_enabled" in decision.reasons

    result = evaluate_result(
        _evaluation(goal="targeted_misclassification", target_events=0), PILOT
    )
    assert not result.advance
    assert "goal_not_enabled" in result.reasons


def test_enabled_targeted_goal_fails_closed_without_a_target_event():
    payload = json.loads((ROOT / "configs" / "pilot.json").read_text(encoding="utf-8"))
    for goal in payload["attack_goals"]:
        if goal["mode"] == "targeted_misclassification":
            goal["enabled"] = True
    config = parse_experiment_config(payload)

    feasibility = evaluate_feasibility(
        _feasibility(goal="targeted_misclassification", target_events=0), config
    )
    assert not feasibility.advance
    assert "target_event_absent" in feasibility.reasons

    result = evaluate_result(
        _evaluation(goal="targeted_misclassification", target_events=0), config
    )
    assert not result.advance
    assert "target_event_absent" in result.reasons


def test_pilot_requires_complete_evidence_for_at_least_one_enabled_goal():
    missing = decide_pilot_advancement([], PILOT)
    assert not missing.advance
    assert missing.reasons == ("insufficient_feasible_goals",)

    passed = decide_pilot_advancement([_feasibility()], PILOT)
    assert passed.advance
    assert passed.evidence["eligible_goals"] == ["disappearance"]


def test_seed_advancement_requires_one_successful_initial_seed():
    failed = decide_seed_advancement(
        [_evaluation(maximum_dense_progress=0.0)],
        PILOT,
        model_id="yolov8n",
        goal="disappearance",
    )
    assert not failed.advance

    passed = decide_seed_advancement(
        [_evaluation()],
        PILOT,
        model_id="yolov8n",
        goal="disappearance",
    )
    assert passed.advance
    assert passed.evidence["successful_initial_seeds"] == [0]


def test_result_rejects_query_overrun_and_zero_dense_progress():
    record = _evaluation(
        search_image_queries=25_001,
        maximum_dense_progress=0.0,
    )
    decision = evaluate_result(record, PILOT)
    assert not decision.advance
    assert "search_query_budget_exceeded" in decision.reasons
    assert "zero_dense_progress" in decision.reasons


def test_paper_model_advancement_requires_replicated_success_on_two_models():
    records = []
    for model_id in ("yolov8n", "fasterrcnn_resnet50_fpn_v2"):
        for seed in (0, 1, 2):
            records.append(
                _evaluation(
                    model_id=model_id,
                    seed=seed,
                    search_image_queries=50_000,
                    evaluation_image_queries=1_000,
                    successes=80,
                    episodes=200,
                    confidence_interval_lower=0.2,
                )
            )

    decision = decide_model_advancement(
        records,
        PAPER,
        goal="disappearance",
    )
    assert decision.advance
    assert decision.evidence["qualified_models"] == [
        "yolov8n",
        "fasterrcnn_resnet50_fpn_v2",
    ]


def test_model_advancement_fails_when_only_one_model_is_replicated():
    records = [
        _evaluation(
            seed=seed,
            search_image_queries=50_000,
            evaluation_image_queries=1_000,
            successes=80,
            episodes=200,
            confidence_interval_lower=0.2,
        )
        for seed in (0, 1, 2)
    ]
    decision = decide_model_advancement(records, PAPER, goal="disappearance")
    assert not decision.advance
    assert decision.reasons == ("insufficient_successful_models",)


def test_records_are_strict_and_self_consistent():
    with pytest.raises(GateRecordError, match="unknown"):
        FeasibilityRecord.from_mapping({**_feasibility().to_dict(), "unknown": 1})
    with pytest.raises(GateRecordError, match="cannot exceed episodes"):
        _evaluation(successes=65, episodes=64)
