import copy
import json
from pathlib import Path

import pytest

from patchrl.config import ConfigError, load_experiment_config, parse_experiment_config


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs" / "pilot.json"
PAPER = ROOT / "configs" / "paper.json"


def _payload(path=PILOT):
    return json.loads(path.read_text(encoding="utf-8"))


def test_pilot_public_api_is_small_query_capped_and_targeted_is_disabled():
    config = load_experiment_config(PILOT)

    assert config.stage == "pilot"
    assert config.seeds == (0,)
    assert [model.id for model in config.surrogate_models] == ["yolov8n"]
    assert config.training.search_image_queries == 25_000
    assert config.training.ppo.one_meta_policy_per_seed is True
    assert config.patch.maximum_actions == 12
    assert config.assets.sign_day.endswith("data/stop_sign.png")
    assert [goal.mode for goal in config.enabled_goals] == [
        "disappearance",
        "untargeted_misclassification",
    ]
    assert not config.goal("targeted_misclassification").enabled
    assert config.to_dict() == _payload()


def test_paper_is_one_staged_meta_policy_per_seed_not_one_policy_per_detector():
    config = load_experiment_config(PAPER)

    assert config.stage == "paper"
    assert config.seeds == (0, 1, 2, 3, 4)
    assert config.training.ppo.initial_seeds == (0,)
    assert config.training.ppo.expansion_seeds == (1, 2, 3, 4)
    assert config.training.ppo.one_meta_policy_per_seed
    assert config.training.search_image_queries == 50_000
    assert len(config.surrogate_models) == 2
    assert len(config.heldout_models) == 3


def test_schema_rejects_unknown_fields_and_bool_as_integer():
    payload = _payload()
    payload["mystery"] = True
    with pytest.raises(ConfigError, match="unknown"):
        parse_experiment_config(payload)

    payload = _payload()
    payload["training"]["ppo"]["maximum_environment_steps"] = True
    with pytest.raises(ConfigError, match="must be an integer"):
        parse_experiment_config(payload)


def test_loader_rejects_duplicate_json_keys_and_nonfinite_constants(tmp_path):
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate key"):
        load_experiment_config(duplicate)

    nonfinite = tmp_path / "nonfinite.json"
    nonfinite.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ConfigError, match="non-finite"):
        load_experiment_config(nonfinite)


def test_stage_caps_and_meta_policy_contract_fail_closed():
    payload = _payload()
    payload["training"]["query_budget"]["search_image_queries"] = 25_001
    payload["training"]["query_budget"]["checkpoints"][-1] = 25_001
    with pytest.raises(ConfigError, match="hard cap of 25000"):
        parse_experiment_config(payload)

    payload = _payload()
    payload["training"]["ppo"]["one_meta_policy_per_seed"] = False
    with pytest.raises(ConfigError, match="must be true"):
        parse_experiment_config(payload)


def test_targeted_goal_requires_an_explicit_target_even_when_disabled():
    payload = _payload()
    targeted = next(
        goal
        for goal in payload["attack_goals"]
        if goal["mode"] == "targeted_misclassification"
    )
    targeted["target_class"] = None
    with pytest.raises(ConfigError, match="required for targeted mode"):
        parse_experiment_config(payload)


def test_canonical_hash_ignores_json_whitespace_but_source_hash_does_not(tmp_path):
    payload = _payload()
    compact = tmp_path / "compact.json"
    pretty = tmp_path / "pretty.json"
    compact.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    pretty.write_text(json.dumps(payload, indent=4), encoding="utf-8")

    first = load_experiment_config(compact)
    second = load_experiment_config(pretty)
    assert first.canonical_sha256 == second.canonical_sha256
    assert first.source_sha256 != second.source_sha256


def test_query_checkpoints_must_end_at_the_hard_cap():
    payload = copy.deepcopy(_payload())
    payload["training"]["query_budget"]["checkpoints"][-1] = 20_000
    with pytest.raises(ConfigError, match="must end"):
        parse_experiment_config(payload)
