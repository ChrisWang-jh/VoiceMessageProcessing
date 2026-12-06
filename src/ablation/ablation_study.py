"""消融实验模块

对比LLM扩写版本和直接TTS版本，量化LLM带来的韵律增益。
"""
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
from typing import Dict, List, Tuple
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from scipy import stats

from src.audio.prosody_metrics import compute_prosody_metrics, plot_prosody_comparison
from src.audio.audio_analysis import analyze_audio

# 深色主题
DARK_BG = '#0A0D12'
DARK_SURFACE = '#161D2B'
ACCENT = '#38BDF8'
SECONDARY = '#6EE7B7'
TEXT = '#E5E7EB'


def compare_versions(
    llm_audio_path: Path,
    baseline_audio_path: Path,
    prompt: str,
    output_dir: Path
) -> Dict:
    """对比LLM版本和基线版本的韵律质量

    Args:
        llm_audio_path: LLM扩写后的TTS音频
        baseline_audio_path: 直接用prompt的TTS音频
        prompt: 原始用户输入
        output_dir: 输出目录

    Returns:
        对比结果字典
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 提取韵律指标
    print("正在分析LLM版本...")
    llm_metrics = compute_prosody_metrics(llm_audio_path)

    print("正在分析基线版本...")
    baseline_metrics = compute_prosody_metrics(baseline_audio_path)

    # 计算改进百分比
    improvements = {}

    # F0变化范围（情感表达丰富度）
    f0_range_improvement = (
        (llm_metrics["f0"]["range_hz"] - baseline_metrics["f0"]["range_hz"])
        / (baseline_metrics["f0"]["range_hz"] + 1e-6) * 100
    )
    improvements["f0_range"] = f0_range_improvement

    # F0标准差（韵律起伏）
    f0_std_improvement = (
        (llm_metrics["f0"]["std_hz"] - baseline_metrics["f0"]["std_hz"])
        / (baseline_metrics["f0"]["std_hz"] + 1e-6) * 100
    )
    improvements["f0_std"] = f0_std_improvement

    # 能量动态范围（情感强度）
    energy_range_improvement = (
        (llm_metrics["energy"]["dynamic_range"] - baseline_metrics["energy"]["dynamic_range"])
        / (baseline_metrics["energy"]["dynamic_range"] + 1e-6) * 100
    )
    improvements["energy_range"] = energy_range_improvement

    # 语速差异（节奏感）
    speech_rate_diff = (
        llm_metrics["speech_rate"]["syllables_per_second"]
        - baseline_metrics["speech_rate"]["syllables_per_second"]
    )
    improvements["speech_rate_diff"] = speech_rate_diff

    # 停顿数量（韵律结构）
    pause_count_diff = (
        llm_metrics["pauses"]["count"] - baseline_metrics["pauses"]["count"]
    )
    improvements["pause_count_diff"] = pause_count_diff

    # 整理结果
    result = {
        "prompt": prompt,
        "llm_version": {
            "audio_path": str(llm_audio_path),
            "metrics": llm_metrics
        },
        "baseline_version": {
            "audio_path": str(baseline_audio_path),
            "metrics": baseline_metrics
        },
        "improvements": improvements,
        "summary": {
            "f0_range_improvement_pct": f0_range_improvement,
            "f0_std_improvement_pct": f0_std_improvement,
            "energy_range_improvement_pct": energy_range_improvement,
            "speech_rate_change": speech_rate_diff,
            "pause_count_change": pause_count_diff
        }
    }

    # 保存JSON报告
    report_path = output_dir / "ablation_report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    print(f"✓ 报告已保存: {report_path}")

    # 生成对比图
    comparison_plot_path = output_dir / "prosody_comparison.png"
    plot_prosody_comparison(
        [llm_audio_path, baseline_audio_path],
        ["LLM Enhanced", "Baseline"],
        output_path=comparison_plot_path
    )

    return result


def run_ablation_experiment(
    test_cases: List[Dict],
    output_base_dir: Path
) -> Dict:
    """运行完整的消融实验

    Args:
        test_cases: 测试样本列表，每个样本包含:
            - prompt: 用户输入
            - emotion: 情感标签
            - llm_audio: LLM版本音频路径
            - baseline_audio: 基线版本音频路径
        output_base_dir: 输出根目录

    Returns:
        汇总实验结果
    """
    output_base_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    all_improvements = {
        "f0_range": [],
        "f0_std": [],
        "energy_range": [],
        "speech_rate": [],
        "pause_count": []
    }
    # 同时保留绝对指标，用于配对 t 检验（在 LLM 值与基线值之间直接比较）。
    absolute = {
        key: {"llm": [], "baseline": []}
        for key in ["f0_range", "f0_std", "energy_range", "speech_rate", "pause_count"]
    }

    for i, case in enumerate(test_cases, 1):
        print(f"\n{'='*60}")
        print(f"实验 {i}/{len(test_cases)}: {case['prompt']}")
        print(f"{'='*60}")

        case_output_dir = output_base_dir / f"case_{i}_{case.get('emotion', 'neutral')}"

        result = compare_versions(
            llm_audio_path=Path(case["llm_audio"]),
            baseline_audio_path=Path(case["baseline_audio"]),
            prompt=case["prompt"],
            output_dir=case_output_dir
        )

        all_results.append(result)

        # 收集改进数据
        imp = result["improvements"]
        all_improvements["f0_range"].append(imp["f0_range"])
        all_improvements["f0_std"].append(imp["f0_std"])
        all_improvements["energy_range"].append(imp["energy_range"])
        all_improvements["speech_rate"].append(imp["speech_rate_diff"])
        all_improvements["pause_count"].append(imp["pause_count_diff"])

        # 收集绝对指标
        lm = result["llm_version"]["metrics"]
        bm = result["baseline_version"]["metrics"]
        absolute["f0_range"]["llm"].append(lm["f0"]["range_hz"])
        absolute["f0_range"]["baseline"].append(bm["f0"]["range_hz"])
        absolute["f0_std"]["llm"].append(lm["f0"]["std_hz"])
        absolute["f0_std"]["baseline"].append(bm["f0"]["std_hz"])
        absolute["energy_range"]["llm"].append(lm["energy"]["dynamic_range"])
        absolute["energy_range"]["baseline"].append(bm["energy"]["dynamic_range"])
        absolute["speech_rate"]["llm"].append(lm["speech_rate"]["syllables_per_second"])
        absolute["speech_rate"]["baseline"].append(bm["speech_rate"]["syllables_per_second"])
        absolute["pause_count"]["llm"].append(lm["pauses"]["count"])
        absolute["pause_count"]["baseline"].append(bm["pauses"]["count"])

        # 打印本样本结果
        print(f"\n改进情况:")
        print(f"  F0范围: {imp['f0_range']:+.1f}%")
        print(f"  F0标准差: {imp['f0_std']:+.1f}%")
        print(f"  能量范围: {imp['energy_range']:+.1f}%")
        print(f"  语速变化: {imp['speech_rate_diff']:+.2f} 音节/秒")
        print(f"  停顿数变化: {imp['pause_count_diff']:+d}")

    # 计算平均改进
    avg_improvements = {
        "f0_range_avg_pct": np.mean(all_improvements["f0_range"]),
        "f0_std_avg_pct": np.mean(all_improvements["f0_std"]),
        "energy_range_avg_pct": np.mean(all_improvements["energy_range"]),
        "speech_rate_avg_change": np.mean(all_improvements["speech_rate"]),
        "pause_count_avg_change": np.mean(all_improvements["pause_count"])
    }

    # 描述统计：均值 / 标准差 / 最小 / 最大
    def describe(values):
        arr = np.asarray(values, dtype=float)
        return {
            "mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()), "max": float(arr.max()), "n": int(len(arr)),
        }

    summary_statistics = {
        f"{key}_improvement": describe(all_improvements[key])
        for key in ["f0_range", "f0_std", "energy_range"]
    }

    # 配对 t 检验 + Cohen's dz（配对效应量）
    statistical_tests = {}
    effect_sizes = {}
    consistency = {}
    for key in ["f0_range", "f0_std", "energy_range", "speech_rate", "pause_count"]:
        llm_vals = np.asarray(absolute[key]["llm"], dtype=float)
        base_vals = np.asarray(absolute[key]["baseline"], dtype=float)
        diff = llm_vals - base_vals
        n = len(diff)
        entry = {"n": int(n), "llm_mean": float(llm_vals.mean()),
                 "baseline_mean": float(base_vals.mean()),
                 "mean_diff": float(diff.mean())}
        if n >= 2:
            t_stat, p_val = stats.ttest_rel(llm_vals, base_vals)
            sd = float(diff.std(ddof=1))
            entry.update({
                "t_statistic": float(t_stat),
                "p_value": float(p_val),
                "significant": bool(p_val < 0.05),
                "mean_diff_std": sd,
            })
            effect_sizes[f"{key}_cohens_d"] = float(diff.mean() / sd) if sd > 0 else 0.0
        else:
            entry.update({"t_statistic": None, "p_value": None,
                          "significant": False, "mean_diff_std": None})
            effect_sizes[f"{key}_cohens_d"] = 0.0
        statistical_tests[f"{key}_ttest"] = entry

        # 一致性：正向改进的样本比例
        consistency[f"{key}_positive_cases"] = int((diff > 0).sum())
        consistency[f"{key}_n_cases"] = int(n)

    # 汇总报告
    summary = {
        "n_cases": len(test_cases),
        "average_improvements": avg_improvements,
        "summary_statistics": summary_statistics,
        "statistical_tests": statistical_tests,
        "effect_sizes": effect_sizes,
        "consistency": consistency,
        "per_case_results": all_results
    }

    # 保存汇总报告
    summary_path = output_base_dir / "ablation_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    # 绘制汇总柱状图
    plot_aggregate_improvements(all_improvements, output_base_dir / "aggregate_improvements.png")

    print(f"\n{'='*60}")
    print("消融实验完成！")
    print(f"{'='*60}")
    print(f"\n平均改进:")
    print(f"  F0范围: {avg_improvements['f0_range_avg_pct']:+.1f}%")
    print(f"  F0标准差: {avg_improvements['f0_std_avg_pct']:+.1f}%")
    print(f"  能量范围: {avg_improvements['energy_range_avg_pct']:+.1f}%")
    print(f"  语速变化: {avg_improvements['speech_rate_avg_change']:+.2f} 音节/秒")
    print(f"  停顿数变化: {avg_improvements['pause_count_avg_change']:+.1f}")
    print(f"\n统计检验:")
    for key in ["f0_range", "f0_std", "energy_range"]:
        entry = statistical_tests[f"{key}_ttest"]
        if entry["p_value"] is not None:
            sig = "显著" if entry["significant"] else "不显著"
            print(f"  {key}: p={entry['p_value']:.4f} ({sig}), "
                  f"Cohen's dz={effect_sizes[f'{key}_cohens_d']:.2f}")
        else:
            print(f"  {key}: 样本不足，无法检验")
    print(f"\n汇总报告: {summary_path}")

    return summary


def plot_aggregate_improvements(improvements: Dict, output_path: Path):
    """绘制汇总改进柱状图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=DARK_BG)

    # 子图1: 百分比改进（F0和能量）
    ax1 = axes[0]
    ax1.set_facecolor(DARK_SURFACE)

    categories = ['F0 Range', 'F0 Std', 'Energy Range']
    values = [
        np.mean(improvements["f0_range"]),
        np.mean(improvements["f0_std"]),
        np.mean(improvements["energy_range"])
    ]
    errors = [
        np.std(improvements["f0_range"]),
        np.std(improvements["f0_std"]),
        np.std(improvements["energy_range"])
    ]

    colors_list = [ACCENT, SECONDARY, '#E9A568']
    bars = ax1.bar(categories, values, yerr=errors, capsize=5,
                   color=colors_list, alpha=0.8, edgecolor=TEXT, linewidth=1.5)

    # 添加零线
    ax1.axhline(0, color=TEXT, linewidth=0.8, linestyle='--', alpha=0.5)

    ax1.set_ylabel('Improvement (%)', color=TEXT, fontsize=12)
    ax1.set_title('Prosody Improvements (LLM vs Baseline)',
                  color=TEXT, fontsize=14, pad=15)
    ax1.tick_params(colors=TEXT)
    ax1.grid(axis='y', alpha=0.2, color=TEXT)

    # 添加数值标签
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:+.1f}%',
                ha='center', va='bottom' if height > 0 else 'top',
                color=TEXT, fontsize=10, fontweight='bold')

    for spine in ax1.spines.values():
        spine.set_edgecolor(TEXT)
        spine.set_alpha(0.3)

    # 子图2: 绝对值改进（语速和停顿）
    ax2 = axes[1]
    ax2.set_facecolor(DARK_SURFACE)

    categories2 = ['Speech Rate\n(syll/s)', 'Pause Count']
    values2 = [
        np.mean(improvements["speech_rate"]),
        np.mean(improvements["pause_count"])
    ]
    errors2 = [
        np.std(improvements["speech_rate"]),
        np.std(improvements["pause_count"])
    ]

    bars2 = ax2.bar(categories2, values2, yerr=errors2, capsize=5,
                    color=[ACCENT, SECONDARY], alpha=0.8,
                    edgecolor=TEXT, linewidth=1.5)

    ax2.axhline(0, color=TEXT, linewidth=0.8, linestyle='--', alpha=0.5)

    ax2.set_ylabel('Change', color=TEXT, fontsize=12)
    ax2.set_title('Rhythm Changes (LLM vs Baseline)',
                  color=TEXT, fontsize=14, pad=15)
    ax2.tick_params(colors=TEXT)
    ax2.grid(axis='y', alpha=0.2, color=TEXT)

    for bar, val in zip(bars2, values2):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:+.2f}',
                ha='center', va='bottom' if height > 0 else 'top',
                color=TEXT, fontsize=10, fontweight='bold')

    for spine in ax2.spines.values():
        spine.set_edgecolor(TEXT)
        spine.set_alpha(0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    print(f"✓ 汇总图已保存: {output_path}")


if __name__ == "__main__":
    # 示例：运行消融实验
    print("消融实验模块已加载。")
    print("\n使用方法:")
    print("  from ablation_study import run_ablation_experiment")
    print("  test_cases = [")
    print("      {")
    print("          'prompt': '今天天气真好',")
    print("          'emotion': 'happy',")
    print("          'llm_audio': 'outputs/llm_version.wav',")
    print("          'baseline_audio': 'outputs/baseline_version.wav'")
    print("      },")
    print("      # ... 更多测试样本")
    print("  ]")
    print("  results = run_ablation_experiment(test_cases, Path('outputs/ablation'))")
