from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from envs.attack_objective import (
    AggregateAttackMetrics,
    AttackObjectiveConfig,
    TransformAttackMetrics,
)
from patchrl.meta_env import MetaPatchEnv, MetaPatchTask


class StubPatchEnv(gym.Env):
    """Small deterministic implementation of the MetaPatchEnv base contract."""

    def __init__(self, *, reset_queries: int = 2, step_queries: int = 2):
        super().__init__()
        self.Gh = 3
        self.Gw = 3
        self.paint_action_count = 2
        self.action_indexing = "canonical_full_grid"
        self.action_space = gym.spaces.Discrete(self.Gh * self.Gw * self.paint_action_count)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self.attack_config = AttackObjectiveConfig(
            mode="targeted_misclassification",
            source_conf_threshold=0.2,
            target_conf_threshold=0.4,
            min_success_rate=0.8,
            localization_iou_threshold=0.3,
        )
        self._valid_cells = np.ones((self.Gh, self.Gw), dtype=bool)
        self._valid_coords = np.argwhere(self._valid_cells)
        self._cell_pixel_areas = np.full((self.Gh, self.Gw), 10, dtype=np.int64)
        self._sign_pixel_area = 100
        self._episode_cells = np.zeros((self.Gh, self.Gw), dtype=bool)
        self._episode_paint_ids = np.full((self.Gh, self.Gw), -1, dtype=np.int16)
        self._baseline_on_metrics = []
        self._detector_queries = 0
        self.reset_queries = int(reset_queries)
        self.step_queries = int(step_queries)
        self.step_calls = 0

    def encode_action(self, cell_action: int, material_index: int = 0) -> int:
        return int(cell_action) * self.paint_action_count + int(material_index)

    def decode_action(self, action: int) -> tuple[int, int]:
        return divmod(int(action), self.paint_action_count)

    def action_masks(self) -> np.ndarray:
        cell_mask = (~self._episode_cells).reshape(-1)
        return np.repeat(cell_mask, self.paint_action_count)

    def next_step_detector_query_cost(self) -> int:
        return self.step_queries

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._episode_cells.fill(False)
        self._episode_paint_ids.fill(-1)
        self._detector_queries = self.reset_queries
        self.step_calls = 0
        self._baseline_on_metrics = [
            TransformAttackMetrics(source_conf=0.9, source_iou=0.9)
        ]
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.step_calls += 1
        cell, material = self.decode_action(int(action))
        row, column = divmod(cell, self.Gw)
        assert not self._episode_cells[row, column]
        self._episode_cells[row, column] = True
        self._episode_paint_ids[row, column] = material
        self._detector_queries += self.step_queries
        selected = int(self._episode_cells.sum())
        source = max(0.0, 0.9 - 0.05 * selected)
        target = min(1.0, 0.05 * selected)
        target_iou = min(1.0, 0.2 * selected)
        metrics = AggregateAttackMetrics(
            n=1,
            mean_source_conf=source,
            mean_source_iou=0.9,
            mean_attack_target_conf=target,
            mean_attack_target_iou=target_iou,
            mean_target_margin=target - source,
        )
        info = {
            **metrics.as_dict(),
            "attack_metrics": metrics,
            "objective_success": False,
            "attack_success": False,
            "detector_queries": self._detector_queries,
        }
        # Deliberately enormous: MetaPatchEnv must ignore the base reward.
        return np.zeros(1, dtype=np.float32), 999.0, False, False, info


def make_env(**kwargs) -> tuple[MetaPatchEnv, StubPatchEnv]:
    base = StubPatchEnv()
    task = MetaPatchTask("stub", base, context=(0.25, -0.5))
    environment = MetaPatchEnv(
        [task],
        material_budgets=kwargs.pop("material_budgets", (0.5,)),
        query_budgets=kwargs.pop("query_budgets", (100,)),
        history_length=kwargs.pop("history_length", 3),
        **kwargs,
    )
    return environment, base


def test_compact_observation_contract_and_deterministic_reset_options():
    env, _ = make_env()
    observation, info = env.reset(
        seed=7,
        options={"task_id": "stub", "material_budget": 0.4, "query_budget": 20},
    )

    assert set(observation) == {"grid", "history", "context"}
    assert observation["grid"].shape == (3, 3, 3)
    assert observation["history"].shape == (3, 8)
    # 2 caller context + 8 derived goal + 7 budget/progress features.
    assert observation["context"].shape == (17,)
    assert env.observation_space.contains(observation)
    assert np.all(observation["grid"][0] == 1.0)
    assert np.all(observation["grid"][1:] == 0.0)
    assert info["task_id"] == "stub"
    assert info["reset_detector_image_queries"] == 2
    assert env.detector_queries_used == 2
    assert env.lifetime_detector_queries == 2


def test_info_reports_scalar_progress_from_each_clean_reset_baseline():
    env, base = make_env(material_budgets=(0.9,))
    _, reset_info = env.reset(seed=10)

    assert reset_info["initial_dense_potential"] == pytest.approx(0.0375)
    assert reset_info["dense_potential"] == pytest.approx(0.0375)
    assert reset_info["dense_progress"] == pytest.approx(0.0)

    _, _, _, _, first_info = env.step(base.encode_action(4, 0))
    assert first_info["initial_dense_potential"] == pytest.approx(0.0375)
    assert first_info["dense_potential"] == pytest.approx(0.125)
    assert first_info["dense_progress"] == pytest.approx(0.0875)
    assert first_info["potential_delta"] == pytest.approx(0.0875)

    _, _, _, _, second_info = env.step(base.encode_action(1, 1))
    assert second_info["initial_dense_potential"] == pytest.approx(0.0375)
    assert second_info["dense_potential"] == pytest.approx(0.2125)
    assert second_info["dense_progress"] == pytest.approx(0.175)
    assert second_info["potential_delta"] == pytest.approx(0.0875)

    # STOP preserves the current reset-relative progress and costs no query.
    _, _, terminated, _, stop_info = env.step(env.stop_action)
    assert terminated
    assert stop_info["dense_progress"] == pytest.approx(0.175)

    _, next_reset_info = env.reset(seed=11)
    assert next_reset_info["dense_progress"] == pytest.approx(0.0)


def test_connected_monotone_mask_and_one_hot_material_grid():
    env, base = make_env(material_budgets=(0.9,))
    observation, _ = env.reset(seed=1)
    assert env.action_masks()[:-1].all()
    assert env.action_masks()[env.stop_action]

    center_blue = base.encode_action(4, 1)
    observation, reward, terminated, truncated, _ = env.step(center_blue)
    assert not terminated and not truncated
    assert reward == pytest.approx(0.0875)
    assert observation["grid"][0, 1, 1] == 0.0
    assert observation["grid"][2, 1, 1] == 1.0
    assert observation["grid"][:, 1, 1].sum() == pytest.approx(1.0)

    mask = env.action_masks()
    expected_neighbor_cells = {1, 3, 5, 7}
    for cell in range(9):
        for material in range(2):
            assert bool(mask[base.encode_action(cell, material)]) is (
                cell in expected_neighbor_cells
            )
    assert mask[env.stop_action]


def test_disconnected_or_duplicate_action_never_queries_base_environment():
    env, base = make_env(material_budgets=(0.9,))
    env.reset(seed=1)
    env.step(base.encode_action(4, 0))
    queries_before = env.detector_queries_used
    calls_before = base.step_calls

    _, reward, terminated, truncated, info = env.step(base.encode_action(0, 1))

    assert reward == -1.0
    assert not terminated and not truncated
    assert info["invalid_action"] is True
    assert base.step_calls == calls_before
    assert env.detector_queries_used == queries_before


def test_material_budget_masks_every_edit_after_exact_cap():
    env, base = make_env(material_budgets=(0.2,))
    env.reset(seed=2)
    env.step(base.encode_action(4, 0))
    env.step(base.encode_action(1, 1))

    mask = env.action_masks()
    assert env.material_used_fraction == pytest.approx(0.2)
    assert not mask[:-1].any()
    assert mask[env.stop_action]


def test_query_budget_counts_reset_and_step_image_deltas_exactly():
    base = StubPatchEnv(reset_queries=2, step_queries=2)
    env = MetaPatchEnv(
        [MetaPatchTask("stub", base)],
        material_budgets=(0.9,),
        query_budgets=(4,),
    )
    env.reset(seed=3)
    _, _, terminated, truncated, info = env.step(base.encode_action(4, 0))

    assert not terminated and truncated
    assert info["detector_image_queries_delta"] == 2
    assert info["detector_image_queries_used"] == 4
    assert info["query_budget_exhausted"] is True
    assert env.detector_queries_used == 4
    assert env.lifetime_detector_queries == 4
    assert not env.action_masks()[:-1].any()
    assert env.action_masks()[env.stop_action]

    env.reset(seed=4)
    assert env.detector_queries_used == 2
    assert env.lifetime_detector_queries == 6


def test_stop_is_query_free_and_does_not_call_base_step():
    env, base = make_env()
    env.reset(seed=5)
    queries_before = env.lifetime_detector_queries
    observation, reward, terminated, truncated, info = env.step(env.stop_action)

    assert env.observation_space.contains(observation)
    assert reward == 0.0
    assert terminated and not truncated
    assert info["stopped"] is True
    assert info["detector_image_queries_delta"] == 0
    assert base.step_calls == 0
    assert env.lifetime_detector_queries == queries_before


def test_task_and_budgets_are_sampled_or_can_be_selected_at_reset():
    first = StubPatchEnv()
    second = StubPatchEnv()
    env = MetaPatchEnv(
        [
            MetaPatchTask("first", first, context=(0.0,)),
            MetaPatchTask("second", second, context=(1.0,)),
        ],
        material_budgets=(0.1, 0.3),
        query_budgets=(10, 20),
    )
    observation, info = env.reset(
        seed=9,
        options={"task_id": "second", "material_budget": 0.3, "query_budget": 20},
    )

    assert env.active_task_id == "second"
    assert info["material_budget_fraction"] == pytest.approx(0.3)
    assert info["detector_image_query_budget"] == 20
    # The explicit task context is the first context element.
    assert observation["context"][0] == pytest.approx(1.0)


def test_reset_rejects_query_budget_smaller_than_clean_reference_cost():
    base = StubPatchEnv(reset_queries=3)
    env = MetaPatchEnv(
        [MetaPatchTask("stub", base)],
        material_budgets=(0.5,),
        query_budgets=(2,),
    )
    with pytest.raises(ValueError, match="reset-query cost"):
        env.reset(seed=1)
