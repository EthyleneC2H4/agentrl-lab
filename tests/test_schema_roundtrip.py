from agentrl.rollout.schema import Trajectory, Transition, load_trajectories, save_trajectories


def test_jsonl_roundtrip(tmp_path):
    trajs = [
        Trajectory(
            env_name="sokoban-mini",
            seed=42,
            transitions=[Transition(obs="GRID", action="R", reward=0.0, done=False, tokens=2)],
            total_reward=1.0,
            total_obs_tokens=10,
            metadata={"mode": "structured"},
        ),
        Trajectory(env_name="countdown", transitions=[]),
    ]
    path = tmp_path / "runs" / "traj.jsonl"
    save_trajectories(trajs, path)
    loaded = load_trajectories(path)
    assert loaded == trajs  # pydantic 等价性
    # 字段兼容 SFT 回流格式：obs/action 对齐 (obs, action) 监督对
    sft_pairs = [(t.obs, t.action) for traj in loaded for t in traj.transitions]
    assert sft_pairs[0] == ("GRID", "R")
