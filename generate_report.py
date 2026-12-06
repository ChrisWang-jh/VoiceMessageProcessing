#!/usr/bin/env python3
"""生成消融实验报告"""

import json
import argparse
from pathlib import Path
import numpy as np
from typing import Dict, List
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端

def load_metrics(results_dir: Path) -> Dict:
    """加载所有指标数据"""
    metrics_file = results_dir / "ablation_metrics.json"
    with open(metrics_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def compute_statistics(metrics: Dict) -> Dict:
    """计算统计指标"""
    stats = {
        'llm': {'f0_variance': [], 'energy_range': [], 'speech_rate': []},
        'baseline': {'f0_variance': [], 'energy_range': [], 'speech_rate': []}
    }

    for case_id, data in metrics.items():
        for version in ['llm', 'baseline']:
            m = data[version]
            stats[version]['f0_variance'].append(m['f0']['variance'])
            stats[version]['energy_range'].append(m['energy']['range'])
            stats[version]['speech_rate'].append(m['speech_rate'])

    # 计算均值和标准差
    summary = {}
    for version in ['llm', 'baseline']:
        summary[version] = {
            'f0_variance': {
                'mean': np.mean(stats[version]['f0_variance']),
                'std': np.std(stats[version]['f0_variance'])
            },
            'energy_range': {
                'mean': np.mean(stats[version]['energy_range']),
                'std': np.std(stats[version]['energy_range'])
            },
            'speech_rate': {
                'mean': np.mean(stats[version]['speech_rate']),
                'std': np.std(stats[version]['speech_rate'])
            }
        }

    return summary, stats

def plot_comparison(stats: Dict, output_dir: Path):
    """绘制对比图表"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    metrics = ['f0_variance', 'energy_range', 'speech_rate']
    titles = ['F0方差 (音高变化)', '能量范围 (情感强度)', '语速 (字/秒)']

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx]

        llm_data = stats['llm'][metric]
        baseline_data = stats['baseline'][metric]

        # 箱线图
        bp = ax.boxplot([llm_data, baseline_data])
        ax.set_xticklabels(['LLM扩写', 'Baseline'])
        ax.set_title(title, fontsize=12)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'ablation_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

def generate_markdown_report(summary: Dict, metrics: Dict, output_dir: Path):
    """生成Markdown报告"""
    report = []
    report.append("# 消融实验报告\n")
    report.append(f"**实验样本数**: {len(metrics)}\n")
    report.append(f"**生成时间**: {Path(output_dir / 'ablation_metrics.json').stat().st_mtime}\n")
    report.append("\n---\n")

    report.append("## 实验设计\n")
    report.append("### 对比组\n")
    report.append("- **实验组 (LLM)**: 用户prompt → Qwen3-4B场景扩写 → Qwen3-TTS情感合成\n")
    report.append("- **对照组 (Baseline)**: 用户prompt → 直接提取原台词 → Qwen3-TTS简单合成\n")
    report.append("\n### 评估指标\n")
    report.append("1. **F0方差**: 音高变化的丰富度（越大表示韵律越丰富）\n")
    report.append("2. **能量范围**: 情感强度的动态范围（越大表示表达力越强）\n")
    report.append("3. **语速**: 语音节奏的流畅性\n")
    report.append("\n---\n")

    report.append("## 量化结果\n")
    report.append("### 统计摘要\n")
    report.append("| 指标 | LLM扩写 (均值±std) | Baseline (均值±std) | 提升比例 |\n")
    report.append("|------|-------------------|-------------------|----------|\n")

    for metric_key, metric_name in [('f0_variance', 'F0方差'),
                                     ('energy_range', '能量范围'),
                                     ('speech_rate', '语速')]:
        llm_mean = summary['llm'][metric_key]['mean']
        llm_std = summary['llm'][metric_key]['std']
        base_mean = summary['baseline'][metric_key]['mean']
        base_std = summary['baseline'][metric_key]['std']

        improvement = ((llm_mean - base_mean) / base_mean * 100) if base_mean > 0 else 0

        report.append(f"| {metric_name} | {llm_mean:.2f}±{llm_std:.2f} | "
                     f"{base_mean:.2f}±{base_std:.2f} | **{improvement:+.1f}%** |\n")

    report.append("\n### 可视化对比\n")
    report.append("![对比图](ablation_comparison.png)\n")
    report.append("\n---\n")

    report.append("## 结论\n")

    # 自动生成结论
    f0_improvement = (summary['llm']['f0_variance']['mean'] -
                      summary['baseline']['f0_variance']['mean']) / \
                     summary['baseline']['f0_variance']['mean'] * 100

    energy_improvement = (summary['llm']['energy_range']['mean'] -
                          summary['baseline']['energy_range']['mean']) / \
                         summary['baseline']['energy_range']['mean'] * 100

    if f0_improvement > 10 and energy_improvement > 10:
        conclusion = "✅ **LLM扩写显著提升了情感表达质量**"
        details = (f"- F0方差提升 **{f0_improvement:.1f}%**，表明音高变化更加丰富\n"
                  f"- 能量范围提升 **{energy_improvement:.1f}%**，表明情感强度更加突出\n"
                  "- 验证了场景扩写和表演指令对韵律控制的有效性")
    elif f0_improvement > 5 or energy_improvement > 5:
        conclusion = "⚠️ **LLM扩写带来一定改善，但提升有限**"
        details = "- 可能需要优化场景扩写的prompt或调整TTS参数"
    else:
        conclusion = "❌ **LLM扩写未显著改善情感表达**"
        details = "- 需要重新审视实验设计或检查TTS模型配置"

    report.append(f"### {conclusion}\n")
    report.append(details + "\n")
    report.append("\n---\n")

    report.append("## 样本详情\n")
    for case_id, data in sorted(metrics.items()):
        report.append(f"### {case_id}\n")
        report.append(f"- **原始prompt**: {data['prompt']}\n")
        report.append(f"- **LLM扩写文本**: {data['llm_text']}\n")
        report.append(f"- **Baseline文本**: {data['baseline_text']}\n")
        report.append("\n**韵律对比**:\n")
        report.append("| 指标 | LLM | Baseline |\n")
        report.append("|------|-----|----------|\n")
        report.append(f"| F0方差 | {data['llm']['f0']['variance']:.2f} | "
                     f"{data['baseline']['f0']['variance']:.2f} |\n")
        report.append(f"| 能量范围 | {data['llm']['energy']['range']:.2f} | "
                     f"{data['baseline']['energy']['range']:.2f} |\n")
        report.append(f"| 语速 | {data['llm']['speech_rate']:.2f} | "
                     f"{data['baseline']['speech_rate']:.2f} |\n")
        report.append("\n")

    # 写入文件
    report_path = output_dir / "ABLATION_REPORT.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.writelines(report)

    print(f"✅ 报告已生成: {report_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', type=Path, required=True,
                       help='结果目录路径')
    args = parser.parse_args()

    print("📊 加载实验数据...")
    metrics = load_metrics(args.results_dir)

    print("📈 计算统计指标...")
    summary, stats = compute_statistics(metrics)

    print("📉 绘制对比图表...")
    plot_comparison(stats, args.results_dir)

    print("📝 生成Markdown报告...")
    generate_markdown_report(summary, metrics, args.results_dir)

    print("\n✅ 报告生成完成！")
    print(f"   - 图表: {args.results_dir}/ablation_comparison.png")
    print(f"   - 报告: {args.results_dir}/ABLATION_REPORT.md")

if __name__ == "__main__":
    main()
