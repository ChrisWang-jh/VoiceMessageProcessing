#!/usr/bin/env bash
# 完整消融实验：生成30对样本 + 统计分析

set -e

echo "=================================================="
echo "消融实验 - 完整批量流程"
echo "=================================================="
echo ""
echo "实验配置："
echo "  - 样本数量: 30对"
echo "  - 预计时间: 30-60分钟（依GPU性能）"
echo "  - 输出目录: outputs/ablation/"
echo ""
read -p "确认开始实验？(y/N) " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消"
    exit 0
fi

GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
echo "使用GPU: $GPU_ID"
echo ""

cd "$(dirname "$0")"

START_TIME=$(date +%s)

echo "[1/2] 生成30对音频样本..."
echo "----------------------------------------------"
CUDA_VISIBLE_DEVICES=$GPU_ID uv run --locked python ablation_pipeline.py \
  --mode batch \
  --test-cases test_cases.json \
  --speaker Vivian

echo ""
echo "[2/2] 统计分析和可视化..."
echo "----------------------------------------------"
uv run --locked python ablation_analysis.py --ablation-dir outputs/ablation

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
MINUTES=$((DURATION / 60))
SECONDS=$((DURATION % 60))

echo ""
echo "=================================================="
echo "✓ 实验完成！总耗时: ${MINUTES}分${SECONDS}秒"
echo "=================================================="
echo ""
echo "生成文件："
echo "  - 对比数据: outputs/ablation/ablation_results.csv"
echo "  - 统计结果: outputs/ablation/statistical_results.json"
echo "  - 可视化图: outputs/ablation/comparison_summary.png"
echo "  - 实验报告: outputs/ablation/ablation_report.txt"
echo ""
echo "查看报告："
echo "  cat outputs/ablation/ablation_report.txt"
echo ""
