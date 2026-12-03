from __future__ import annotations

from collections import deque
import json

import gymnasium as gym
import numpy as np
import pytest

from patchrl.evaluate import (
    EvaluationEpisode,
    atomic_write_json,
    evaluate_policy,
    wilson_interval,
)


def _potential(value: float) -> dict[str, float | str]:
    return {
        "mode": "targeted_misclassification",
        "potential": float(value),
        "source_suppression": float(value),
        "challenger_confidence": float(value),
        "challenger_dominance": float(value),
        "localization": float(value),
    }


class FakeEvaluationEnv:
    """Factory-free stand-in for the public MetaPatchEnv evaluation contract."""

    def __init__(self):
        self.action_space = gym.spaces.Discrete(4)
        self.stop_action = 3
        self.lifetime_detector_queries = 0
        self.detector_queries_used = 0
        self.material_used_fraction = 0.0
        self.step_calls = 0
        self.reset_options: list[dict] = []
        self._state = 0
        self._task_id = ""
        self._query_budget = 0
        self._potential = 0.0

    def _observation(self):
        return {
            "grid": np.asarray([self._state], dtype=np.float32),
            "history": np.asarray([[self._potential]], dtype=np.float32),
            "context": np.asarray(
                [self.detector_queries_used / max(1, self._query_budget)],
                dtype=np.float32,
            ),
        }

    def _info(self, *, stopped=False, success=False, query_delta=0):
        return {
            "task_id": self._task_id,
            "stopped": bool(stopped),
            "attack_success": bool(success),
            "objective_success": bool(success),
            "potential": _potential(self._potential),
            "detector_image_queries_delta": int(query_delta),
            "detector_image_queries_used": int(self.detector_queries_used),
            "material_used_fraction": float(self.material_used_fraction),
        }

    def reset(self, *, seed=None, options=None):
        del seed
        options = dict(options or {})
        if options.get("task_id") not in {"task-a", "task-b"}:
            raise ValueError("unknown task")
        self.reset_options.append(options)
        self._task_id = str(options["task_id"])
        self._query_budget = int(options["query_budget"])
        self._state = 0
        self._potential = 0.0
        self.detector_queries_used = 2
        self.lifetime_detector_queries += 2
        self.material_used_fraction = 0.0
        self.step_calls = 0
        return self._observation(), self._info(query_delta=2)

    def action_masks(self):
        result = np.zeros(4, dtype=bool)
        result[self.stop_action] = True
        if self.detector_queries_used + 3 > self._query_budget:
            return result
        if self._state == 0:
            result[0] = True
        elif self._state == 1:
            result[2] = True
        return result

    def step(self, action):
        self.step_calls += 1
        action = int(action)
        if action == self.stop_action:
            return self._observation(), 0.0, True, False, self._info(stopped=True)
        assert self.action_masks()[action]
        self._state += 1
        self._potential = 0.2 * self._state
        self.detector_queries_used += 3
        self.lifetime_detector_queries += 3
        self.material_used_fraction += 0.1
        success = self._state == 2
        truncated = self.detector_queries_used >= self._query_budget and not success
        info = self._info(success=success, query_delta=3)
        if truncated:
            info["query_budget_exhausted"] = True
        return self._observation(), 123.0, success, truncated, info


class ScriptedPredictor:
    def __init__(self, actions):
        self.actions = deque(int(action) for action in actions)
        self.calls: list[dict] = []
        self.learn_calls = 0

    def predict(self, obs, *, action_masks, deterministic=True):
        self.calls.append(
            {
                "obs": obs,
                "action_masks": np.asarray(action_masks, dtype=bool).copy(),
                "deterministic": deterministic,
            }
        )
        return np.asarray([self.actions.popleft()], dtype=np.int64), None

    def learn(self, *args, **kwargs):  # pragma: no cover - must never be called
        self.learn_calls += 1
        raise AssertionError("evaluation must never train")


def _episodes():
    return [
        EvaluationEpisode("task-a", seed=100, material_budget=0.25, query_budget=8),
        EvaluationEpisode("task-b", seed=200, material_budget=0.25, query_budget=8),
    ]


def test_evaluation_is_masked_deterministic_frozen_and_query_auditable(tmp_path):
    environment = FakeEvaluationEnv()
    predictor = ScriptedPredictor([0, 2, 0, 2])
    output = tmp_path / "evaluation.json"

    report = evaluate_policy(
        predictor,
        environment,
        _episodes(),
        max_steps=4,
        output_path=output,
    )

    assert predictor.learn_calls == 0
    assert len(predictor.calls) == 4
    assert all(call["deterministic"] is True for call in predictor.calls)
    assert predictor.calls[0]["action_masks"].tolist() == [True, False, False, True]
    assert predictor.calls[1]["action_masks"].tolist() == [False, False, True, True]
    assert [row["success"] for row in report["episodes"]] == [True, True]
    assert [row["actions"] for row in report["episodes"]] == [[0, 2], [0, 2]]
    assert [row["termination_reason"] for row in report["episodes"]] == [
        "attack_success",
        "attack_success",
    ]
    assert report["episodes"][0]["potential"] == pytest.approx(0.4)
    assert report["episodes"][0]["potential_trace"] == pytest.approx([0.0, 0.2, 0.4])
    assert report["episodes"][0]["material_used_fraction"] == pytest.approx(0.2)
    assert report["summary"]["success_rate"] == 1.0
    assert report["summary"]["total_detector_image_queries"] == 16
    assert report["summary"]["by_task"]["task-a"]["detector_image_queries"] == 8
    assert environment.lifetime_detector_queries == 16
    assert environment.reset_options == [
        {
            "task_id": "task-a",
            "material_budget": 0.25,
            "query_budget": 8,
        },
        {
            "task_id": "task-b",
            "material_budget": 0.25,
            "query_budget": 8,
        },
    ]

    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded == report
    assert not list(tmp_path.glob(".evaluation.json.*.tmp"))


def test_policy_stop_is_recorded_and_consumes_only_reset_queries():
    environment = FakeEvaluationEnv()
    predictor = ScriptedPredictor([environment.stop_action])
    report = evaluate_policy(
        predictor,
        environment,
        [EvaluationEpisode("task-a", 1, 0.2, 8)],
        max_steps=3,
    )
    row = report["episodes"][0]

    assert row["actions"] == [environment.stop_action]
    assert row["termination_reason"] == "policy_stop"
    assert row["terminated"] is True
    assert row["success"] is False
    assert row["detector_image_queries"] == 2
    assert row["material_used_fraction"] == 0.0


def test_evaluator_step_cap_is_explicit_not_silently_treated_as_truncation():
    environment = FakeEvaluationEnv()
    predictor = ScriptedPredictor([0])
    report = evaluate_policy(
        predictor,
        environment,
        [EvaluationEpisode("task-a", 3, 0.2, 8)],
        max_steps=1,
    )
    row = report["episodes"][0]

    assert row["termination_reason"] == "evaluator_step_cap"
    assert row["step_cap_reached"] is True
    assert row["terminated"] is False
    assert row["truncated"] is False
    assert row["detector_image_queries"] == 5


def test_masked_prediction_fails_before_an_invalid_action_can_query():
    environment = FakeEvaluationEnv()
    predictor = ScriptedPredictor([2])

    with pytest.raises(RuntimeError, match="masked or out-of-range"):
        evaluate_policy(
            predictor,
            environment,
            [EvaluationEpisode("task-a", 4, 0.2, 8)],
            max_steps=2,
        )

    assert environment.step_calls == 0
    assert environment.lifetime_detector_queries == 2


def test_query_budget_truncation_and_total_include_clean_reference_queries():
    environment = FakeEvaluationEnv()
    predictor = ScriptedPredictor([0])
    report = evaluate_policy(
        predictor,
        environment,
        [EvaluationEpisode("task-a", 5, 0.2, 5)],
        max_steps=3,
    )
    row = report["episodes"][0]

    assert row["truncated"] is True
    assert row["termination_reason"] == "query_budget_exhausted"
    assert row["detector_image_queries"] == 5
    assert report["summary"]["total_detector_image_queries"] == 5


def test_episode_specs_and_task_seed_pairs_are_strict():
    environment = FakeEvaluationEnv()
    predictor = ScriptedPredictor([])
    with pytest.raises(ValueError, match="material_budget"):
        evaluate_policy(
            predictor,
            environment,
            [EvaluationEpisode("task-a", 1, float("nan"), 8)],
            max_steps=1,
        )
    duplicate = EvaluationEpisode("task-a", 1, 0.2, 8)
    with pytest.raises(ValueError, match="must be unique"):
        evaluate_policy(
            predictor,
            environment,
            [duplicate, duplicate],
            max_steps=1,
        )
    assert environment.lifetime_detector_queries == 0


def test_wilson_interval_has_correct_boundary_behavior():
    lower_zero, upper_zero = wilson_interval(0, 100)
    lower_all, upper_all = wilson_interval(100, 100)
    assert lower_zero == 0.0
    assert upper_zero == pytest.approx(0.0369934982)
    assert lower_all == pytest.approx(1.0 - upper_zero)
    assert upper_all == 1.0


def test_atomic_json_rejects_nonfinite_data_without_partial_artifact(tmp_path):
    target = tmp_path / "strict.json"
    with pytest.raises(ValueError):
        atomic_write_json(target, {"invalid": float("nan")})
    assert not target.exists()
    assert not list(tmp_path.glob(".strict.json.*.tmp"))

    atomic_write_json(target, {"version": 1})
    atomic_write_json(target, {"version": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 2}
