#!/usr/bin/env bash
# 快速验证脚本：测试单个样本的完整流程

set -e  # 遇到错误立即退出

echo "=================================================="
echo "消融实验 - 快速验证脚本"
echo "=================================================="
echo ""

# 检查CUDA设备
if ! command -v nvidia-smi &> /dev/null; then
    echo "错误: 未找到nvidia-smi，请确认GPU可用"
    exit 1
fi

GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
echo "使用GPU: $GPU_ID"
echo ""

# 设置工作目录
cd "$(dirname "$0")"

# 创建测试输出目录
TEST_DIR="outputs/test_ablation"
mkdir -p "$TEST_DIR"

echo "[1/4] 生成测试样本（LLM版本 + Baseline版本）..."
echo "----------------------------------------------"
CUDA_VISIBLE_DEVICES=$GPU_ID uv run --locked python ablation_pipeline.py \
  --mode single \
  --prompt "台词是'你回来了'，情感是欣喜" \
  --case-id test_happy \
  --speaker Vivian \
  --output-dir "$TEST_DIR"

echo ""
echo "[2/4] 分析LLM版本韵律..."
echo "----------------------------------------------"
uv run --locked python prosody_metrics.py "$TEST_DIR/test_happy_llm.wav"

echo ""
echo "[3/4] 分析Baseline版本韵律..."
echo "----------------------------------------------"
uv run --locked python prosody_metrics.py "$TEST_DIR/test_happy_baseline.wav"

echo ""
echo "[4/4] 检查生成文件..."
echo "----------------------------------------------"
if [ -f "$TEST_DIR/test_happy_llm.wav" ]; then
    echo "✓ LLM版本音频: $TEST_DIR/test_happy_llm.wav"
fi

if [ -f "$TEST_DIR/test_happy_baseline.wav" ]; then
    echo "✓ Baseline版本音频: $TEST_DIR/test_happy_baseline.wav"
fi

if [ -f "$TEST_DIR/test_happy_metadata.json" ]; then
    echo "✓ 元数据: $TEST_DIR/test_happy_metadata.json"
    echo ""
    echo "元数据内容预览:"
    cat "$TEST_DIR/test_happy_metadata.json" | head -20
fi

echo ""
echo "=================================================="
echo "✓ 验证完成！"
echo "=================================================="
echo ""
echo "下一步："
echo "1. 播放音频对比："
echo "   - LLM版本: $TEST_DIR/test_happy_llm.wav"
echo "   - Baseline版本: $TEST_DIR/test_happy_baseline.wav"
echo ""
echo "2. 运行完整批量实验（30对样本）："
echo "   CUDA_VISIBLE_DEVICES=$GPU_ID ./run_full_ablation.sh"
echo ""
