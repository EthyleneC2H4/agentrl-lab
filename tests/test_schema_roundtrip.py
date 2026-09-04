from agentrl.rollout.schema import Trajectory, Transition, load_trajectories, save_trajectories


def test_jsonl_roundtrip(tmp_path):
    trajs = [
        Trajectory(
            env_name="sokoban-mini",
            task_id="sokoban-easy-test-0001",
            seed=42,
            transitions=[
                Transition(
                    obs="GRID",
                    action="R",
                    reward=0.0,
                    done=False,
                    tokens=2,
                    tool_name="move",
                    tool_arguments={"action": "R"},
                    prompt_tokens=64,
                    completion_tokens=8,
                    valid_action=True,
                )
            ],
            total_reward=1.0,
            total_obs_tokens=10,
            messages=[{"role": "user", "content": "GRID"}],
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


def test_v1_trajectory_loads_with_v2_defaults(tmp_path):
    path = tmp_path / "old.jsonl"
    path.write_text(
        '{"env_name":"countdown","transitions":[],"metadata":{}}\n',
        encoding="utf-8",
    )
    loaded = load_trajectories(path)[0]
    assert loaded.schema_version == 2
    assert loaded.task_id is None
    assert loaded.messages == []
