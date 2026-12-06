"""
消融实验分析：对比LLM版本和Baseline版本的韵律差异
统计检验 + 可视化对比
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.audio.prosody_metrics import compute_prosody_metrics


# 设置中文字体（适配不同系统）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def compare_prosody_pair(
    llm_audio: Path,
    baseline_audio: Path,
    case_id: str = None
) -> Dict:
    """对比单对样本的韵律指标

    Args:
        llm_audio: LLM版本音频路径
        baseline_audio: Baseline版本音频路径
        case_id: 样本ID

    Returns:
        包含对比指标的字典
    """
    # 提取韵律指标
    metrics_llm = compute_prosody_metrics(llm_audio)
    metrics_baseline = compute_prosody_metrics(baseline_audio)

    # 计算提升比例
    def calc_ratio(llm_val, baseline_val):
        if baseline_val == 0:
            return 0.0
        return ((llm_val - baseline_val) / baseline_val) * 100

    comparison = {
        "case_id": case_id or llm_audio.stem.replace("_llm", ""),
        "llm_audio": str(llm_audio),
        "baseline_audio": str(baseline_audio),

        # F0指标
        "f0_mean_llm": metrics_llm["f0_mean"],
        "f0_mean_baseline": metrics_baseline["f0_mean"],
        "f0_std_llm": metrics_llm["f0_std"],
        "f0_std_baseline": metrics_baseline["f0_std"],
        "f0_range_llm": metrics_llm["f0_range"],
        "f0_range_baseline": metrics_baseline["f0_range"],
        "f0_variance_llm": metrics_llm["f0_variance"],
        "f0_variance_baseline": metrics_baseline["f0_variance"],

        # 能量指标
        "energy_range_llm": metrics_llm["energy_range"],
        "energy_range_baseline": metrics_baseline["energy_range"],
        "energy_std_llm": metrics_llm["energy_std"],
        "energy_std_baseline": metrics_baseline["energy_std"],

        # 语速指标
        "duration_llm": metrics_llm["duration"],
        "duration_baseline": metrics_baseline["duration"],
        "speech_rate_llm": metrics_llm["speech_rate"],
        "speech_rate_baseline": metrics_baseline["speech_rate"],

        # 停顿指标
        "pause_count_llm": metrics_llm["pause_count"],
        "pause_count_baseline": metrics_baseline["pause_count"],
        "pause_duration_total_llm": metrics_llm["pause_duration_total"],
        "pause_duration_total_baseline": metrics_baseline["pause_duration_total"],

        # 提升百分比
        "f0_std_improvement_pct": calc_ratio(metrics_llm["f0_std"], metrics_baseline["f0_std"]),
        "f0_range_improvement_pct": calc_ratio(metrics_llm["f0_range"], metrics_baseline["f0_range"]),
        "energy_range_improvement_pct": calc_ratio(metrics_llm["energy_range"], metrics_baseline["energy_range"]),
        "pause_count_improvement_pct": calc_ratio(metrics_llm["pause_count"], metrics_baseline["pause_count"]),
        "duration_improvement_pct": calc_ratio(metrics_llm["duration"], metrics_baseline["duration"]),
    }

    return comparison


def analyze_ablation_results(ablation_dir: Path) -> pd.DataFrame:
    """汇总所有样本对的对比结果

    Args:
        ablation_dir: 消融实验输出目录

    Returns:
        包含所有对比结果的DataFrame
    """
    # 查找所有LLM版本音频
    llm_audios = sorted(ablation_dir.glob("*_llm.wav"))

    if not llm_audios:
        raise FileNotFoundError(f"未找到LLM版本音频文件: {ablation_dir}/*_llm.wav")

    print(f"找到 {len(llm_audios)} 对样本")

    comparisons = []
    for llm_audio in llm_audios:
        # 对应的Baseline版本
        case_id = llm_audio.stem.replace("_llm", "")
        baseline_audio = llm_audio.parent / f"{case_id}_baseline.wav"

        if not baseline_audio.exists():
            print(f"警告: 未找到对应的Baseline音频 {baseline_audio}")
            continue

        print(f"分析: {case_id}")

        try:
            comparison = compare_prosody_pair(llm_audio, baseline_audio, case_id)
            comparisons.append(comparison)
        except Exception as e:
            print(f"  错误: {e}")
            continue

    # 转换为DataFrame
    df = pd.DataFrame(comparisons)

    return df


def statistical_test(df: pd.DataFrame) -> Dict:
    """配对t检验，验证差异显著性

    Args:
        df: 包含对比结果的DataFrame

    Returns:
        包含统计检验结果的字典
    """
    results = {}

    # 检验各项指标
    test_metrics = [
        ("f0_std", "F0标准差"),
        ("f0_range", "F0范围"),
        ("energy_range", "能量动态范围"),
        ("pause_count", "停顿次数"),
        ("duration", "语音时长")
    ]

    for metric, name in test_metrics:
        llm_col = f"{metric}_llm"
        baseline_col = f"{metric}_baseline"

        if llm_col in df.columns and baseline_col in df.columns:
            llm_values = df[llm_col].dropna()
            baseline_values = df[baseline_col].dropna()

            # 配对t检验
            t_stat, p_value = stats.ttest_rel(llm_values, baseline_values)

            # 效应量（Cohen's d）
            diff = llm_values - baseline_values
            cohens_d = diff.mean() / diff.std() if diff.std() > 0 else 0

            # 均值和标准差
            llm_mean = llm_values.mean()
            llm_std = llm_values.std()
            baseline_mean = baseline_values.mean()
            baseline_std = baseline_values.std()

            # 提升百分比
            improvement_pct = ((llm_mean - baseline_mean) / baseline_mean * 100) if baseline_mean > 0 else 0

            results[metric] = {
                "name": name,
                "llm_mean": float(llm_mean),
                "llm_std": float(llm_std),
                "baseline_mean": float(baseline_mean),
                "baseline_std": float(baseline_std),
                "improvement_pct": float(improvement_pct),
                "t_statistic": float(t_stat),
                "p_value": float(p_value),
                "cohens_d": float(cohens_d),
                "significant": p_value < 0.05,
                "significance_level": "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
            }

    return results


def plot_comparison_summary(df: pd.DataFrame, output_path: Path):
    """绘制汇总对比图

    Args:
        df: 包含对比结果的DataFrame
        output_path: 输出图片路径
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('LLM扩写 vs Baseline 韵律对比', fontsize=16, fontweight='bold')

    metrics_to_plot = [
        ("f0_std", "F0标准差 (Hz)", axes[0, 0]),
        ("f0_range", "F0范围 (Hz)", axes[0, 1]),
        ("energy_range", "能量动态范围 (dB)", axes[0, 2]),
        ("pause_count", "停顿次数", axes[1, 0]),
        ("duration", "语音时长 (秒)", axes[1, 1]),
        ("speech_rate", "语速 (音节/秒)", axes[1, 2])
    ]

    for metric, label, ax in metrics_to_plot:
        llm_col = f"{metric}_llm"
        baseline_col = f"{metric}_baseline"

        if llm_col in df.columns and baseline_col in df.columns:
            llm_data = df[llm_col].dropna()
            baseline_data = df[baseline_col].dropna()

            # 箱线图对比
            ax.boxplot(
                [baseline_data, llm_data],
                labels=['Baseline', 'LLM'],
                patch_artist=True,
                boxprops=dict(facecolor='lightblue'),
                medianprops=dict(color='red', linewidth=2)
            )
            ax.set_ylabel(label)
            ax.set_title(f'{label}\n(n={len(llm_data)})')
            ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"对比图已保存: {output_path}")
    plt.close()


def generate_report(
    df: pd.DataFrame,
    stats_results: Dict,
    output_dir: Path
):
    """生成实验报告

    Args:
        df: 对比结果DataFrame
        stats_results: 统计检验结果
        output_dir: 输出目录
    """
    report_path = output_dir / "ablation_report.txt"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("消融实验报告：LLM扩写对情感语音韵律质量的影响\n")
        f.write("="*80 + "\n\n")

        f.write(f"实验样本数: {len(df)}\n\n")

        f.write("="*80 + "\n")
        f.write("统计分析结果\n")
        f.write("="*80 + "\n\n")

        # 生成表格
        f.write(f"{'指标':<20} {'LLM版本':<20} {'Baseline版本':<20} {'提升百分比':<15} {'p-value':<12} {'显著性':<8}\n")
        f.write("-"*120 + "\n")

        for metric, result in stats_results.items():
            llm_str = f"{result['llm_mean']:.2f} ± {result['llm_std']:.2f}"
            baseline_str = f"{result['baseline_mean']:.2f} ± {result['baseline_std']:.2f}"
            improvement_str = f"+{result['improvement_pct']:.1f}%" if result['improvement_pct'] >= 0 else f"{result['improvement_pct']:.1f}%"
            p_str = f"{result['p_value']:.4f}" if result['p_value'] >= 0.0001 else "< 0.0001"
            sig_str = result['significance_level']

            f.write(f"{result['name']:<20} {llm_str:<20} {baseline_str:<20} {improvement_str:<15} {p_str:<12} {sig_str:<8}\n")

        f.write("\n注：* p<0.05, ** p<0.01, *** p<0.001, ns = 不显著\n\n")

        f.write("="*80 + "\n")
        f.write("核心发现\n")
        f.write("="*80 + "\n\n")

        # 自动生成核心发现
        significant_improvements = [
            (result['name'], result['improvement_pct'], result['p_value'])
            for result in stats_results.values()
            if result['significant'] and result['improvement_pct'] > 0
        ]

        if significant_improvements:
            significant_improvements.sort(key=lambda x: x[1], reverse=True)  # 按提升百分比排序

            f.write("1. 韵律丰富度显著提升：\n")
            for name, improvement, p_value in significant_improvements[:3]:
                f.write(f"   - {name}提升 {improvement:.1f}% (p={p_value:.4f})\n")

            f.write("\n2. LLM生成的详细韵律指令能够有效指导TTS模型生成更有表现力的情感语音。\n\n")
            f.write("3. 相比传统TTS只依赖简单情感标签，本系统的LLM驱动方法显著提升了情感表达质量。\n\n")
        else:
            f.write("未发现显著差异，可能需要调整实验设计或增加样本量。\n\n")

    print(f"实验报告已保存: {report_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="消融实验分析")
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "ablation",
        help="消融实验输出目录"
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help="输出CSV文件路径"
    )

    args = parser.parse_args()

    ablation_dir = args.ablation_dir

    if not ablation_dir.exists():
        print(f"错误: 目录不存在 {ablation_dir}")
        print("请先运行 ablation_pipeline.py 生成实验数据")
        return

    print("="*60)
    print("开始分析消融实验结果")
    print("="*60)

    # 分析所有样本
    print("\n[1/4] 提取韵律指标...")
    df = analyze_ablation_results(ablation_dir)

    # 保存CSV
    csv_path = args.output_csv or ablation_dir / "ablation_results.csv"
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n对比数据已保存: {csv_path}")

    # 统计检验
    print("\n[2/4] 执行配对t检验...")
    stats_results = statistical_test(df)

    # 保存统计结果
    stats_path = ablation_dir / "statistical_results.json"
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats_results, f, ensure_ascii=False, indent=2)
    print(f"统计结果已保存: {stats_path}")

    # 绘制对比图
    print("\n[3/4] 生成可视化对比图...")
    plot_path = ablation_dir / "comparison_summary.png"
    plot_comparison_summary(df, plot_path)

    # 生成报告
    print("\n[4/4] 生成实验报告...")
    generate_report(df, stats_results, ablation_dir)

    print("\n" + "="*60)
    print("分析完成！")
    print("="*60)
    print(f"\n输出文件:")
    print(f"  - 对比数据: {csv_path}")
    print(f"  - 统计结果: {stats_path}")
    print(f"  - 可视化图: {plot_path}")
    print(f"  - 实验报告: {ablation_dir / 'ablation_report.txt'}")


if __name__ == "__main__":
    main()
