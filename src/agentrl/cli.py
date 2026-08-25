"""AgentRL-Lab CLI —— demo：压缩消融 + GRPO 诊断一屏看完。"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from .analysis.diagnostics import stability_report
from .envs.compact_env import MODES, ObservationCompressionWrapper, compress_text
from .envs.countdown import Countdown
from .envs.sokoban_mini import SokobanMini
from .rollout.worker import collect_group, random_policy, scripted_sokoban_policy
from .training.filtering import filter_by_snr
from .training.grpo import GRPOConfig, grpo_diagnostics

app = typer.Typer(help="AgentRL-Lab：单卡可复现多轮工具调用 Agentic RL 实验室（MVP）")
console = Console()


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


@app.command()
def demo() -> None:
    """离线演示：观测压缩四模式对比 → GRPO 优势诊断 → SNR 过滤 → 稳定性报告。"""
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
    policy = scripted_sokoban_policy()
    obs = env.reset()
    done, steps = False, 0
    while not done and steps < 20:
        result = env.step(policy(obs))
        done = result.done
        steps += 1
    console.print(
        f"参考解步数={steps} solved={result.done} "
        f"压缩率={env.compression_ratio():.2%} "
        f"(原始 {env.total_original_tokens} → 压缩 {env.total_compressed_tokens} tokens)"
    )

    console.rule("[bold]3. GRPO 组相对优势诊断（随机策略 2 组 × G=8）[/bold]")
    cfg = GRPOConfig(group_size=8)
    groups_rewards: list[list[float]] = []
    trajs_all = []
    for g in range(2):
        policy = random_policy(["U", "D", "L", "R"], seed=g)
        trajs = collect_group(SokobanMini, policy, size=cfg.group_size)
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


if __name__ == "__main__":
    app()
