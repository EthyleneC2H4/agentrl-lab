import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "train"))

import pytest
from grpo_l1a import load_config  # noqa: E402
from run_v1_matrix import (  # noqa: E402
    plan_v1_base_runs,
    plan_v1_runs,
    plan_v1_snr_runs,
    validate_v1_matrix,
)

CONFIGS = Path(__file__).parents[1] / "train" / "configs"


def test_v1_matrix_has_exactly_twelve_unique_three_seed_runs(tmp_path):
    plans = plan_v1_runs(
        load_config(CONFIGS / "sokoban_grpo.yaml"),
        load_config(CONFIGS / "countdown_grpo.yaml"),
        seeds=[0, 1, 2],
        out_root=tmp_path,
        snr_reward_mode="outcome_plus_verified_progress",
    )
    validate_v1_matrix(plans, seeds=[0, 1, 2])
    assert len(plans) == 12
    assert len({name for name, _cfg in plans}) == 12
    assert len({cfg["output_dir"] for _name, cfg in plans}) == 12
    assert sum(cfg["env"] == "sokoban" for _name, cfg in plans) == 3
    assert sum(cfg["snr_filter"] == "snr" for _name, cfg in plans) == 3
    countdown_off = [
        cfg
        for _name, cfg in plans
        if cfg["env"] == "countdown" and cfg["snr_filter"] == "off"
    ]
    assert {cfg["reward_mode"] for cfg in countdown_off} == {
        "outcome",
        "outcome_plus_verified_progress",
    }


def test_v1_matrix_requires_frozen_three_seeds_and_valid_selected_reward(tmp_path):
    sokoban = load_config(CONFIGS / "sokoban_grpo.yaml")
    countdown = load_config(CONFIGS / "countdown_grpo.yaml")
    with pytest.raises(ValueError, match="恰好为 0,1,2"):
        validate_v1_matrix(
            plan_v1_runs(sokoban, countdown, [0, 1], tmp_path, "outcome"),
            seeds=[0, 1],
        )
    with pytest.raises(ValueError, match="snr_reward_mode"):
        plan_v1_runs(sokoban, countdown, [0, 1, 2], tmp_path, "mixed")


def test_matrix_can_run_nine_base_conditions_then_three_selected_snr_runs(tmp_path):
    sokoban = load_config(CONFIGS / "sokoban_grpo.yaml")
    countdown = load_config(CONFIGS / "countdown_grpo.yaml")
    base = plan_v1_base_runs(sokoban, countdown, [0, 1, 2], tmp_path)
    snr = plan_v1_snr_runs(
        countdown, [0, 1, 2], tmp_path, "outcome_plus_verified_progress"
    )
    assert len(base) == 9 and all(cfg["snr_filter"] == "off" for _name, cfg in base)
    assert len(snr) == 3 and all(cfg["snr_filter"] == "snr" for _name, cfg in snr)
    validate_v1_matrix([*base, *snr], seeds=[0, 1, 2])
