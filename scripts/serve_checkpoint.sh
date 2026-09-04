#!/usr/bin/env bash
# 探索性工具：LoRA checkpoint → vLLM OpenAI-compatible 端点（不产生正式 v1.0 数据）。
#
# 用法：
#   bash scripts/serve_checkpoint.sh <checkpoint_dir> [--base-model M] [--port N] [--merge]
#
# 两条路径（与 train/README「Phase D 五臂扫描的两条路径」对应）：
#   默认    vLLM 原生 LoRA serve：--enable-lora --lora-modules solver=<ckpt>，
#           客户端 export AGENTRL_LLM_MODEL=solver
#   --merge 先把适配器合并进底座（PEFT merge_and_unload）再 serve 合并模型，
#           客户端 export AGENTRL_LLM_MODEL=<merged_dir>
#
# 起服务后另开终端：
#   uv run agentrl smoke-llm            # 验证端点连通
#   uv run agentrl scan --policy llm    # 仅探索性文本协议 smoke
#
# 注意：本脚本需 GPU 环境（vllm 已装）；CPU 侧仅执行参数与产物校验。
set -euo pipefail

usage() {
    grep '^#' "$0" | sed 's/^# \{0,1\}//' | sed -n '2,16p'
}

CKPT=""
BASE_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
PORT=8000
MERGE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --base-model)
            [ $# -ge 2 ] || { echo "选项 $1 缺少值" >&2; usage >&2; exit 1; }
            BASE_MODEL="$2"
            shift 2
            ;;
        --port)
            [ $# -ge 2 ] || { echo "选项 $1 缺少值" >&2; usage >&2; exit 1; }
            PORT="$2"
            shift 2
            ;;
        --merge) MERGE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        -*)
            echo "未知选项: $1" >&2
            usage >&2
            exit 1
            ;;
        *)
            if [ -z "$CKPT" ]; then
                CKPT="$1"
                shift
            else
                echo "多余参数: $1" >&2
                exit 1
            fi
            ;;
    esac
done

[ -n "$CKPT" ] || { echo "缺少 checkpoint 目录参数" >&2; usage >&2; exit 1; }
[ -d "$CKPT" ] || { echo "checkpoint 目录不存在: $CKPT" >&2; exit 1; }
[ -f "$CKPT/adapter_config.json" ] || {
    echo "缺少 adapter_config.json：$CKPT 不像 PEFT/LoRA checkpoint" >&2
    exit 1
}
command -v vllm >/dev/null 2>&1 || {
    echo "未找到 vllm 命令（上卡环境应预装或 uv pip install vllm；见 ROADMAP 租卡规格）" >&2
    exit 1
}

if [ "$MERGE" -eq 1 ]; then
    MERGED="${CKPT%/}-merged"
    # 变量必须加花括号：$VAR 紧邻全角字符时 bash 会把多字节字节吞进变量名（set -u 即崩）
    echo "[1/2] 合并适配器 ${CKPT} → ${MERGED}（底座 ${BASE_MODEL}）"
    python - "$CKPT" "$BASE_MODEL" "$MERGED" <<'PY'
import sys

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ckpt, base, out = sys.argv[1:4]
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="auto")
model = PeftModel.from_pretrained(model, ckpt)
model = model.merge_and_unload()
model.save_pretrained(out)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
print(f"merged -> {out}")
PY
    SERVE_MODEL="$MERGED"
    LORA_ARGS=()
    MODEL_HINT="$MERGED"
else
    SERVE_MODEL="$BASE_MODEL"
    LORA_ARGS=(--enable-lora --lora-modules "solver=$CKPT" --max-lora-rank 64)
    MODEL_HINT="solver"
fi

echo "[2/2] 启动 vLLM serve：model=$SERVE_MODEL port=$PORT"
echo "---- 另开终端执行以下命令接入扫描 ----"
echo "export AGENTRL_LLM_BASE_URL=http://127.0.0.1:$PORT/v1"
echo "export AGENTRL_LLM_API_KEY=local-only"
echo "export AGENTRL_LLM_MODEL=$MODEL_HINT"
echo "uv run agentrl smoke-llm && uv run agentrl scan --policy llm"
echo "正式评测请直接运行 train/evaluate_checkpoint.py（共享结构化 AgentLoop，不经过 vLLM）。"
echo "--------------------------------------"

# ${arr[@]+…} 惯用法：bash<4.4 下 set -u 会把空数组展开判为 unbound variable
exec vllm serve "$SERVE_MODEL" --port "$PORT" ${LORA_ARGS[@]+"${LORA_ARGS[@]}"}
