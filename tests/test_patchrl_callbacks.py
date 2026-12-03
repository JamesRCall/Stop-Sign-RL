from __future__ import annotations

from pathlib import Path
import sys
import types

import pytest

# The production callback depends on Stable-Baselines3, but its accounting
# contract is intentionally testable without importing Torch or a detector.
try:
    from stable_baselines3.common.callbacks import BaseCallback as _BaseCallback
except ModuleNotFoundError as exc:
    if exc.name != "stable_baselines3":
        raise

    class _BaseCallback:
        def __init__(self):
            self.locals = {}
            self.num_timesteps = 0

        @property
        def training_env(self):
            return self.model.get_env()

        def init_callback(self, model):
            self.model = model

    stable_baselines3 = types.ModuleType("stable_baselines3")
    common = types.ModuleType("stable_baselines3.common")
    callbacks = types.ModuleType("stable_baselines3.common.callbacks")
    callbacks.BaseCallback = _BaseCallback
    stable_baselines3.common = common
    common.callbacks = callbacks
    sys.modules["stable_baselines3"] = stable_baselines3
    sys.modules["stable_baselines3.common"] = common
    sys.modules["stable_baselines3.common.callbacks"] = callbacks

from patchrl.callbacks import QueryBudgetCallback


class _FakeVectorEnvironment:
    def __init__(self, queries: int = 0):
        self.queries = int(queries)

    def get_attr(self, name: str):
        assert name == "lifetime_detector_queries"
        return [self.queries]


class _FakeModel:
    def __init__(self, environment: _FakeVectorEnvironment):
        self.environment = environment
        self.num_timesteps = 0
        self.saved: list[str] = []

    def get_env(self):
        return self.environment

    def save(self, path: str) -> None:
        self.saved.append(path)


def _callback(tmp_path: Path, **kwargs) -> tuple[QueryBudgetCallback, _FakeModel]:
    environment = _FakeVectorEnvironment()
    model = _FakeModel(environment)
    callback = QueryBudgetCallback(
        output_dir=tmp_path,
        maximum_queries=100,
        checkpoint_every_queries=100,
        no_progress_after_queries=10,
        minimum_progress=0.05,
        **kwargs,
    )
    callback.init_callback(model)
    return callback, model


def _info(*, initial: float, current: float) -> dict[str, float]:
    return {
        "initial_dense_potential": initial,
        "dense_potential": current,
        "dense_progress": current - initial,
    }


def test_callback_tracks_reset_relative_progress_and_clean_baseline(tmp_path):
    callback, _ = _callback(tmp_path)
    callback.locals = {
        "infos": [
            _info(initial=0.40, current=0.35),
            _info(initial=0.10, current=0.14),
        ],
        "dones": [False, False],
    }

    callback._record_infos()

    assert callback.best_potential == pytest.approx(0.40)
    # A degrading first edit cannot erase the attainable zero baseline.
    assert callback.best_progress == pytest.approx(0.04)


def test_no_progress_gate_uses_improvement_not_absolute_potential(tmp_path):
    callback, model = _callback(tmp_path)
    model.environment.queries = 10
    callback.locals = {
        # High absolute potential, but only 0.01 progress from this reset.
        "infos": [_info(initial=0.80, current=0.81)],
        "dones": [False],
    }

    assert callback._on_step() is False
    assert callback.stop_reason == "no_progress_gate"
    assert callback.best_potential == pytest.approx(0.81)
    assert callback.best_progress == pytest.approx(0.01)


def test_no_progress_gate_accepts_progress_at_exact_threshold(tmp_path):
    callback, model = _callback(tmp_path)
    model.environment.queries = 10
    callback.locals = {
        "infos": [_info(initial=0.80, current=0.85)],
        "dones": [False],
    }

    assert callback._on_step() is True
    assert callback.best_progress == pytest.approx(0.05)


@pytest.mark.parametrize(
    "info",
    [
        {"dense_potential": 0.5, "dense_progress": 0.1},
        {
            "initial_dense_potential": 0.4,
            "dense_potential": 0.5,
            "dense_progress": 0.2,
        },
        {
            "initial_dense_potential": 0.4,
            "dense_potential": float("nan"),
            "dense_progress": 0.1,
        },
    ],
)
def test_callback_rejects_missing_inconsistent_or_nonfinite_metrics(tmp_path, info):
    callback, _ = _callback(tmp_path)
    callback.locals = {"infos": [info], "dones": [False]}

    with pytest.raises(RuntimeError):
        callback._record_infos()
