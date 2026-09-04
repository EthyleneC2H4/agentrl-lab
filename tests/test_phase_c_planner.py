import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "train"))

from run_phase_c_ablation import REWARD_MODES, plan_runs, write_config  # noqa: E402


def test_plan_runs_covers_modes_x_seeds(tmp_path):
    base = {"env": "countdown", "reward_mode": "outcome", "seed": 0,
            "output_dir": "runs/base", "max_steps": 10}
    plans = plan_runs(base, seeds=[0, 1], out_root=tmp_path)
    assert len(plans) == len(REWARD_MODES) * 2
    names = [n for n, _ in plans]
    assert names[0] == "countdown_outcome_s0"
    assert "countdown_outcome_plus_verified_progress_s1" in names
    # 派生配置互不污染
    by_name = dict(plans)
    shaped = by_name["countdown_outcome_plus_verified_progress_s1"]
    assert shaped["reward_mode"] == "outcome_plus_verified_progress"
    assert shaped["seed"] == 1
    assert shaped["output_dir"].endswith("countdown_outcome_plus_verified_progress_s1")


def test_write_config_roundtrip(tmp_path):
    cfg = {"env": "countdown", "seed": 3, "nested": {"a": 1}}
    p = tmp_path / "sub" / "c.yaml"
    write_config(cfg, p)
    assert p.exists() and "seed: 3" in p.read_text(encoding="utf-8")
