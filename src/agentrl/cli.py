"""AgentRL-Lab CLI —— demo：压缩消融 + GRPO 诊断一屏看完。"""

from __future__ import annotations

from enum import Enum

import typer
from rich.console import Console
from rich.table import Table

from .analysis.diagnostics import stability_report
from .analysis.scan import SOKOBAN_LLM_INSTRUCTION
from .envs.compact_env import MODES, ObservationCompressionWrapper, compress_text
from .envs.countdown import Countdown
from .envs.sokoban_mini import SokobanMini
from .llm.provider import ChatProvider
from .rollout.policy import LLMPolicy, Policy
from .rollout.worker import collect_group, random_policy, scripted_sokoban_policy
from .training.filtering import filter_by_snr
from .training.grpo import GRPOConfig, grpo_diagnostics

app = typer.Typer(help="AgentRL-Lab：单卡可复现多轮工具调用 Agentic RL 实验室（MVP）")
console = Console()


class RolloutPolicyKind(str, Enum):
    """demo 可选 rollout 策略（仅影响第 3 段）。"""

    scripted = "scripted"  # 历史默认：随机策略组 rollout
    llm = "llm"


class ScanPolicyKind(str, Enum):
    """scan 可选 rollout 策略。"""

    scripted = "scripted"
    random = "random"
    llm = "llm"


@app.callback()
def _root() -> None:
    """AgentRL-Lab 命令组。"""

SAMPLE_TEXT = (
    "STEP 12\n"
    "URL: https://example.com/a/very/long/path/to/resource/page.html\n"
    "The retrieval tool returned   a verbose document with    lots of\n"
    "redundant whitespace and boilerplate text that wastes context window.\n"
    "ERROR  rate limit exceeded, retry scheduled\n"
    "POS player=(3,3) box=(4,4) target=(4,5)\n"
    "Additional filler line one with little information content here.\n"
    "Additional filler line two also with little information content.\n"
    "TARGET box must reach (4,5) then call done"
)


def _build_llm_policy(seed: int) -> LLMPolicy | None:
    """构造 LLMPolicy；key 未配置时打印一行提示并返回 None（优雅降级）。"""
    provider = ChatProvider()
    if not provider.available:
        console.print(
            "[yellow]未检测到 AGENTRL_LLM_API_KEY，LLM 策略降级为本地策略。"
            "配置方法见 README Provider 一节。[/yellow]"
        )
        return None
    return LLMPolicy(
        provider=provider,
        instruction=SOKOBAN_LLM_INSTRUCTION,
        legal_actions=["U", "D", "L", "R"],
        default_action="R",
        max_retries=1,
        temperature=0.7,
        seed=seed,
    )


def _pick_policy(kind: RolloutPolicyKind, seed: int) -> Policy:
    """第 3 段组 rollout 策略：默认随机（历史行为），llm 需 key 否则回退随机。"""
    if kind == RolloutPolicyKind.llm:
        llm_pol = _build_llm_policy(seed)
        if llm_pol is not None:
            return llm_pol
    return random_policy(["U", "D", "L", "R"], seed=seed)


@app.command()
def demo(
    policy: RolloutPolicyKind = typer.Option(
        RolloutPolicyKind.scripted,
        "--policy",
        help="第 3 段 rollout 策略：默认 scripted（离线随机组），llm 需 AGENTRL_LLM_API_KEY",
    ),
) -> None:
    """离线演示：观测压缩四模式对比 → GRPO 优势诊断 → SNR 过滤 → 稳定性报告。

    默认（scripted）输出与历史版本逐字节一致；--policy llm 时第 3 段改用
    真实模型 rollout，key 缺失自动降级并提示。
    """
    console.rule("[bold]1. 观测压缩消融（同 token 预算对照臂）[/bold]")
    table = Table(title="compress_text 四模式 × budget=32 tokens")
    table.add_column("mode")
    table.add_column("tokens")
    table.add_column("保留锚点行")
    original = SAMPLE_TEXT
    for mode in MODES:
        out = compress_text(original, mode, budget_tokens=32)
        anchors = sum(
            1 for ln in out.splitlines() if ln.startswith(("POS ", "URL:", "ERROR", "TARGET "))
        )
        table.add_row(mode, str(len(out.split())), str(anchors))
    console.print(table)
    console.print(f"原始 tokens: {len(original.split())}")

    console.rule("[bold]2. Sokoban-mini 参考解 + compact_env wrapper[/bold]")
    env = ObservationCompressionWrapper(
        SokobanMini(verbose_obs=True), mode="structured", budget_tokens=48
    )
    pol = scripted_sokoban_policy()
    obs = env.reset()
    done, steps = False, 0
    while not done and steps < 20:
        result = env.step(pol(obs))
        done = result.done
        steps += 1
    console.print(
        f"参考解步数={steps} solved={result.done} "
        f"压缩率={env.compression_ratio():.2%} "
        f"(原始 {env.total_original_tokens} → 压缩 {env.total_compressed_tokens} tokens)"
    )

    console.rule("[bold]3. GRPO 组相对优势诊断（随机策略 2 组 × G=8）[/bold]")
    if policy == RolloutPolicyKind.llm:
        console.print("[dim]--policy llm：本段改用真实模型 rollout（每组独立构造）。[/dim]")
    cfg = GRPOConfig(group_size=8)
    groups_rewards: list[list[float]] = []
    trajs_all = []
    llm_policies: list[LLMPolicy] = []
    for g in range(2):
        def policy_factory(group_seed: int = g):
            pol = _pick_policy(policy, seed=group_seed)
            if isinstance(pol, LLMPolicy):
                llm_policies.append(pol)
            return pol

        trajs = collect_group(SokobanMini, policy_factory, size=cfg.group_size)
        groups_rewards.append([t.total_reward for t in trajs])
        trajs_all.extend(trajs)
    diag = grpo_diagnostics(groups_rewards, cfg)
    kept, snr_value = filter_by_snr(groups_rewards)
    console.print(diag)
    kept_labels = [i + 1 for i in kept]
    console.print(
        f"整批 SNR={snr_value:.3f}，SNR 过滤后保留组={kept_labels}"
        "（稀疏奖励下零梯度组为常态）"
    )
    if llm_policies:
        p = llm_policies[0]
        sample = trajs_all[0].transitions[0] if trajs_all and trajs_all[0].transitions else None
        console.print("[bold]LLM rollout 样例（第 1 步）[/bold]")
        if sample is not None:
            console.print(f"  obs[:120]={sample.obs[:120]!r}")
            console.print(f"  reply[:120]={p.last_reply[:120]!r}")
        console.print(
            f"  请求次数={p.n_calls} 放弃次数(解析失败兜底)={p.n_abandoned}"
        )

    console.rule("[bold]4. 稳定性诊断[/bold]")
    report = stability_report(trajs_all, groups_rewards)
    console.print(report)

    console.rule("[bold]5. Countdown 长 horizon 环境[/bold]")
    cd = Countdown([8, 4, 2], target=16)
    cd.reset()
    r1 = cd.step("0 * 1")   # 8*4=32 → [32, 2]
    r2 = cd.step("0 // 1")  # 32//2=16 == target
    console.print(f"countdown [8,4,2]→16: step1 legal={r1.info['legal']}, reward={r2.reward}")
    console.print(r2.obs.splitlines()[1])

    console.print(
        "\n[green]demo 完成（全程离线）。真实训练路径（TRL+LoRA+vLLM）见 README Roadmap。[/green]"
    )


@app.command()
def scan(
    env: str = typer.Option("sokoban", "--env", help="扫描环境：sokoban | countdown"),
    arms: str = typer.Option(
        "structured,naive_truncate,head_only,oracle",
        "--arms",
        help="逗号分隔压缩臂（可含 off；默认四 bounded 臂）",
    ),
    budget: int = typer.Option(48, "--budget", help="每步观测 token 预算"),
    episodes: int = typer.Option(8, "--episodes", help="每个种子的回合数"),
    seeds: str = typer.Option("0,1", "--seeds", help="逗号分隔种子列表"),
    policy: ScanPolicyKind = typer.Option(
        ScanPolicyKind.scripted,
        "--policy",
        help="rollout 策略：scripted/random（离线）或 llm（免费端点，需 key）",
    ),
    out: str = typer.Option("runs/scan", "--out", help="产物目录"),
) -> None:
    """★ 五臂同预算扫描：轨迹 JSONL + 聚合主表 + 预算门报告（Phase D CPU 全流程）。"""
    from .analysis.scan import run_scan

    arm_list = [a.strip() for a in arms.split(",") if a.strip()]
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]

    llm_factory = None
    if policy == ScanPolicyKind.llm:
        provider = ChatProvider()
        if not provider.available:
            console.print(
                "[red]scan --policy llm 需要 AGENTRL_LLM_API_KEY"
                "（免费端点即可）；拒绝降级为随机策略以免产出无效对比。[/red]"
            )
            raise typer.Exit(code=1)

        def llm_factory(seed: int):  # noqa: F811
            from .analysis.scan import _make_llm_policy

            return _make_llm_policy(env, provider, seed)

    try:
        report = run_scan(
            env_name=env,
            arms=arm_list,
            budget_tokens=budget,
            episodes=episodes,
            seeds=seed_list,
            policy_kind=policy.value,
            out_dir=out,
            llm_factory=llm_factory,
        )
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1) from e

    table = Table(title=f"五臂扫描主表 · {env} · budget={budget} · policy={policy.value}")
    for col in ("arm", "episodes", "success_rate", "mean_obs_tokens", "token_efficiency",
                "anchor_survival"):
        table.add_column(col)
    for arm, m in report["per_arm"].items():
        table.add_row(
            arm, str(m["episodes"]), f"{m['success_rate']:.3f}",
            f"{m['mean_obs_tokens']:.1f}", f"{m['token_efficiency']:.4f}",
            f"{m.get('anchor_survival_rate', 0.0):.3f}",
        )
    console.print(table)
    gate = report["budget_gate"]
    if gate["ok"]:
        console.print(f"[green]预算门通过：max_diff={gate['max_diff']} ✓[/green]")
    else:
        console.print(
            f"[red]预算门违例 {len(gate['violations_sample'])}+ 处 "
            f"(max_diff={gate['max_diff']})——该对比无效，禁止据此下结论！[/red]"
        )
        raise typer.Exit(code=2)
    console.print(f"产物已写入 {out}/{env}/（report.json + 各臂 JSONL）")


@app.command("smoke-llm")
def smoke_llm(
    seed: int = typer.Option(0, "--seed", help="采样种子"),
    max_steps: int = typer.Option(10, "--max-steps", help="最大步数"),
) -> None:
    """Phase A 冒烟：用真实 LLM 跑一条 Sokoban-mini rollout 并打印轨迹样例。

    需要环境变量 AGENTRL_LLM_API_KEY（可选 AGENTRL_LLM_BASE_URL / MODEL）；
    未配置时打印提示并以退出码 1 结束。
    """
    provider = ChatProvider()
    if not provider.available:
        console.print(
            "[yellow]未检测到 API key：请设置 AGENTRL_LLM_API_KEY"
            "（base_url/model 可选覆盖，默认 NVIDIA 免费端点）。[/yellow]"
        )
        raise typer.Exit(code=1)
    console.rule(f"[bold]LLM 冒烟 rollout（model={provider.config.model}）[/bold]")
    pol = LLMPolicy(
        provider=provider,
        instruction=SOKOBAN_LLM_INSTRUCTION,
        legal_actions=["U", "D", "L", "R"],
        default_action="R",
        max_retries=1,
        temperature=0.7,
        seed=seed,
    )
    env = SokobanMini(verbose_obs=False)
    obs = env.reset()
    done, steps = False, 0
    while not done and steps < max_steps:
        action = pol(obs)
        result = env.step(action)
        console.print(f"STEP {steps}: reply={pol.last_reply[:80]!r} → ACTION {action}")
        obs = result.obs
        done = result.done
        steps += 1
    solved = bool(result.info.get("solved", False))
    console.print(
        f"结束: steps={steps} solved={solved} total_reward={1.0 if solved else 0.0} "
        f"请求={provider.calls} 放弃={pol.n_abandoned}"
    )
    if steps == 0 or pol.n_abandoned > 0:
        console.print(
            "[red]检测到失败后的默认动作，"
            "本次 smoke 不得标记为 LLM 数据。[/red]"
        )
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
