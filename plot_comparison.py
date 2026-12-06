"""三条件对比可视化

生成三张图：
1. 三条件在五个指标上的均值对比（带标准误）
2. 三组配对检验的 Cohen's dz 效应量
3. 逐样本 F0 范围轨迹（9 样本 × 3 条件）
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 配色：参考 dataviz 技能的 categorical palette
COLORS = {
    "A": "#257de0",  # blue - LLM 全流程
    "B": "#f47230",  # orange - 基线
    "C": "#00b894",  # aqua - 同文本对照
}
LABELS = {
    "A": "A: LLM 全流程",
    "B": "B: 基线",
    "C": "C: 同文本对照",
}
METRIC_LABELS = {
    "f0_range": "F0 范围 (Hz)",
    "f0_std": "F0 标准差 (Hz)",
    "energy_range": "能量范围",
    "speech_rate": "语速 (音节/秒)",
    "pause_count": "停顿数",
}
COMPARISONS = {
    "A_llm_vs_B_baseline": ("A vs B", "A", "B"),
    "C_textonly_vs_B_baseline": ("C vs B", "C", "B"),
    "A_llm_vs_C_textonly": ("A vs C", "A", "C"),
}


def plot_three_conditions(data: dict, out_path: Path):
    """图1：三条件均值对比（带标准误）"""
    metrics = list(METRIC_LABELS.keys())
    conds = ["B", "C", "A"]  # 从基线到 LLM 顺序
    per_case = data["per_case"]

    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=False)
    fig.patch.set_facecolor("#ffffff")

    for i, metric in enumerate(metrics):
        ax = axes[i]
        vals = {c: [case["means"][c][metric] for case in per_case] for c in conds}
        means = [np.mean(vals[c]) for c in conds]
        ses = [np.std(vals[c], ddof=1) / np.sqrt(len(vals[c])) for c in conds]

        x = np.arange(len(conds))
        bars = ax.bar(x, means, width=0.6, color=[COLORS[c] for c in conds],
                      edgecolor="none")
        # 标准误线
        ax.errorbar(x, means, yerr=ses, fmt="none", ecolor="#666666",
                    elinewidth=1.5, capsize=4, capthick=1.5)

        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[c] for c in conds], fontsize=9)
        ax.set_title(METRIC_LABELS[metric], fontsize=10, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)
        ax.set_axisbelow(True)

        # 只在第一张子图显示 y 轴标签
        if i == 0:
            ax.set_ylabel("均值 ± SE", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#ffffff")
    plt.close()
    print(f"已保存: {out_path}")


def plot_effect_sizes(data: dict, out_path: Path):
    """图2：三组配对的 Cohen's dz 效应量"""
    comparisons = data["comparisons"]
    metrics = list(METRIC_LABELS.keys())

    comp_names = ["A vs B", "C vs B", "A vs C"]
    comp_keys = [
        "A_llm_vs_B_baseline",
        "C_textonly_vs_B_baseline",
        "A_llm_vs_C_textonly",
    ]
    colors_comp = ["#257de0", "#00b894", "#9c9c9c"]  # A/C 用对应色，A vs C 用灰

    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=False)
    fig.patch.set_facecolor("#ffffff")

    for i, metric in enumerate(metrics):
        ax = axes[i]
        dzs = []
        for ck in comp_keys:
            comp_data = comparisons[ck][metric]
            dz = comp_data.get("cohens_dz", 0.0)
            dzs.append(dz)

        x = np.arange(len(comp_names))
        bars = ax.bar(x, dzs, width=0.6, color=colors_comp, edgecolor="none")

        # 标注 p 值显著性
        for j, ck in enumerate(comp_keys):
            p = comparisons[ck][metric].get("p_value")
            if p is not None and p < 0.05:
                ax.text(j, dzs[j] + 0.1 * max(abs(min(dzs)), abs(max(dzs))),
                        "*", ha="center", va="bottom", fontsize=14, color="#191919")

        ax.axhline(0, color="#191919", linewidth=0.8, linestyle="-", alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(comp_names, fontsize=9)
        ax.set_title(METRIC_LABELS[metric], fontsize=10, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)
        ax.set_axisbelow(True)

        if i == 0:
            ax.set_ylabel("Cohen's dz", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#ffffff")
    plt.close()
    print(f"已保存: {out_path}")


def plot_per_case_trajectory(data: dict, out_path: Path):
    """图3：逐样本 F0 范围轨迹（9 样本 × 3 条件）"""
    per_case = data["per_case"]
    conds = ["B", "C", "A"]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#ffffff")

    for case in per_case:
        idx = case["index"]
        emotion = case["emotion"]
        vals = [case["means"][c]["f0_range"] for c in conds]
        ax.plot([0, 1, 2], vals, marker="o", markersize=5, linewidth=1.5,
                alpha=0.6, color="#666666")

    # 叠加均值线
    means = [
        np.mean([case["means"][c]["f0_range"] for case in per_case])
        for c in conds
    ]
    ax.plot([0, 1, 2], means, marker="o", markersize=8, linewidth=2.5,
            color="#257de0", label="均值", zorder=10)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([LABELS[c] for c in conds], fontsize=10)
    ax.set_ylabel("F0 范围 (Hz)", fontsize=11)
    ax.set_title("逐样本 F0 范围轨迹（n=9，灰线为单个样本，蓝线为均值）",
                 fontsize=12, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#ffffff")
    plt.close()
    print(f"已保存: {out_path}")


def main():
    data_path = Path("outputs/ablation_results/repeat_summary.json")
    out_dir = Path("outputs/ablation_results")

    data = json.loads(data_path.read_text(encoding="utf-8"))

    plot_three_conditions(data, out_dir / "comparison_means.png")
    plot_effect_sizes(data, out_dir / "comparison_effect_sizes.png")
    plot_per_case_trajectory(data, out_dir / "comparison_f0_trajectory.png")

    print("\n✓ 三张对比图已生成")


if __name__ == "__main__":
    main()
