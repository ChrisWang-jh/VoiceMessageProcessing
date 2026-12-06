"""韵律评估模块

提供F0基频、能量包络、语速和停顿分析功能，用于量化情感表达质量。
"""
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='librosa')

from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import librosa

# 深色主题配置
DARK_BACKGROUND = '#0A0D12'
DARK_SURFACE = '#161D2B'
ACCENT_COLOR = '#38BDF8'
SECONDARY_COLOR = '#6EE7B7'
TEXT_COLOR = '#E5E7EB'


def extract_f0(
    audio_path: Path,
    fmin: float = 80.0,
    fmax: float = 400.0,
    hop_length: int = 512
) -> Dict:
    """提取F0基频特征

    Args:
        audio_path: 音频文件路径
        fmin: 最低基频（Hz），默认80（人声下限）
        fmax: 最高基频（Hz），默认400（人声上限）
        hop_length: 帧移

    Returns:
        包含F0统计信息的字典
    """
    # 加载音频
    y, sr = librosa.load(audio_path, sr=None)

    # 使用pyin算法提取F0（比基础方法更准确）
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        hop_length=hop_length
    )

    # 移除未发声帧（NaN）
    f0_valid = f0[~np.isnan(f0)]

    if len(f0_valid) == 0:
        return {
            "f0_mean": 0.0,
            "f0_std": 0.0,
            "f0_min": 0.0,
            "f0_max": 0.0,
            "f0_range": 0.0,
            "f0_contour": f0,
            "voiced_rate": 0.0,
            "sample_rate": sr
        }

    return {
        "f0_mean": float(np.mean(f0_valid)),
        "f0_std": float(np.std(f0_valid)),
        "f0_min": float(np.min(f0_valid)),
        "f0_max": float(np.max(f0_valid)),
        "f0_range": float(np.max(f0_valid) - np.min(f0_valid)),
        "f0_contour": f0,  # 完整F0轮廓（包含NaN）
        "voiced_rate": float(np.sum(voiced_flag) / len(voiced_flag)),  # 发声比例
        "sample_rate": sr,
        "hop_length": hop_length
    }


def compute_energy(
    audio_path: Path,
    frame_length: int = 2048,
    hop_length: int = 512
) -> Dict:
    """计算能量包络（RMS能量）

    Args:
        audio_path: 音频文件路径
        frame_length: 帧长度
        hop_length: 帧移

    Returns:
        包含能量统计的字典
    """
    # 加载音频
    y, sr = librosa.load(audio_path, sr=None)

    # 计算RMS能量
    rms = librosa.feature.rms(
        y=y,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]

    # 转换为dB刻度
    rms_db = librosa.amplitude_to_db(rms, ref=np.max)

    return {
        "energy_mean": float(np.mean(rms)),
        "energy_std": float(np.std(rms)),
        "energy_max": float(np.max(rms)),
        "energy_dynamic_range": float(np.max(rms) - np.min(rms)),
        "energy_db_mean": float(np.mean(rms_db)),
        "energy_db_std": float(np.std(rms_db)),
        "energy_contour": rms,
        "energy_contour_db": rms_db,
        "sample_rate": sr,
        "hop_length": hop_length
    }


def calculate_speech_rate(
    audio_path: Path,
    silence_threshold: float = 0.02,
    min_silence_duration: float = 0.1
) -> Dict:
    """计算语速（基于音节检测）

    Args:
        audio_path: 音频文件路径
        silence_threshold: 静音阈值（相对振幅）
        min_silence_duration: 最小静音时长（秒）

    Returns:
        包含语速信息的字典
    """
    # 加载音频
    y, sr = librosa.load(audio_path, sr=None)

    # 检测非静音片段
    intervals = librosa.effects.split(
        y,
        top_db=20,  # 静音阈值（dB）
        frame_length=2048,
        hop_length=512
    )

    # 总时长和非静音时长
    total_duration = len(y) / sr
    speaking_duration = sum((end - start) / sr for start, end in intervals)

    # 音节估计：通过onset检测估算音节数
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        backtrack=True
    )
    n_syllables = len(onsets)

    # 语速（音节/秒）
    speech_rate = n_syllables / speaking_duration if speaking_duration > 0 else 0.0

    return {
        "total_duration": total_duration,
        "speaking_duration": speaking_duration,
        "silence_duration": total_duration - speaking_duration,
        "silence_ratio": (total_duration - speaking_duration) / total_duration,
        "n_syllables_estimated": n_syllables,
        "speech_rate": speech_rate,  # 音节/秒
        "n_pauses": len(intervals) - 1,  # 停顿次数
        "sample_rate": sr
    }


def detect_pauses(
    audio_path: Path,
    top_db: int = 20,
    min_pause_duration: float = 0.1
) -> List[Tuple[float, float]]:
    """检测音频中的停顿片段

    Args:
        audio_path: 音频文件路径
        top_db: 静音阈值（dB）
        min_pause_duration: 最小停顿时长（秒）

    Returns:
        停顿片段列表 [(start_time, end_time), ...]
    """
    # 加载音频
    y, sr = librosa.load(audio_path, sr=None)

    # 检测非静音片段
    intervals = librosa.effects.split(y, top_db=top_db)

    # 计算停顿片段（非静音片段之间的间隔）
    pauses = []
    for i in range(len(intervals) - 1):
        pause_start = intervals[i][1] / sr
        pause_end = intervals[i + 1][0] / sr
        pause_duration = pause_end - pause_start

        if pause_duration >= min_pause_duration:
            pauses.append((pause_start, pause_end))

    return pauses


def compute_prosody_metrics(audio_path: Path) -> Dict:
    """计算完整的韵律指标

    Args:
        audio_path: 音频文件路径

    Returns:
        包含所有韵律指标的字典
    """
    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")

    # 提取各项指标
    f0_metrics = extract_f0(audio_path)
    energy_metrics = compute_energy(audio_path)
    speech_metrics = calculate_speech_rate(audio_path)
    pauses = detect_pauses(audio_path)

    # 整合结果
    result = {
        "audio_path": str(audio_path),
        "f0": {
            "mean_hz": f0_metrics["f0_mean"],
            "std_hz": f0_metrics["f0_std"],
            "range_hz": f0_metrics["f0_range"],
            "voiced_rate": f0_metrics["voiced_rate"]
        },
        "energy": {
            "mean": energy_metrics["energy_mean"],
            "std": energy_metrics["energy_std"],
            "dynamic_range": energy_metrics["energy_dynamic_range"],
            "mean_db": energy_metrics["energy_db_mean"]
        },
        "speech_rate": {
            "syllables_per_second": speech_metrics["speech_rate"],
            "total_duration": speech_metrics["total_duration"],
            "speaking_duration": speech_metrics["speaking_duration"],
            "silence_ratio": speech_metrics["silence_ratio"]
        },
        "pauses": {
            "count": len(pauses),
            "total_duration": sum(end - start for start, end in pauses),
            "avg_duration": np.mean([end - start for start, end in pauses]) if pauses else 0.0,
            "positions": pauses
        }
    }

    return result


def plot_prosody_comparison(
    audio_paths: List[Path],
    labels: List[str],
    output_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (14, 10)
) -> plt.Figure:
    """绘制多个音频的韵律对比图

    Args:
        audio_paths: 音频文件路径列表
        labels: 对应的标签列表
        output_path: 输出图片路径（None则不保存）
        figsize: 图像尺寸

    Returns:
        matplotlib Figure对象
    """
    if len(audio_paths) != len(labels):
        raise ValueError("音频数量和标签数量不一致")

    # 提取所有音频的韵律数据
    all_f0 = []
    all_energy = []
    all_metrics = []

    for audio_path in audio_paths:
        f0_data = extract_f0(audio_path)
        energy_data = compute_energy(audio_path)
        metrics = compute_prosody_metrics(audio_path)

        all_f0.append(f0_data)
        all_energy.append(energy_data)
        all_metrics.append(metrics)

    # 创建子图
    fig, axes = plt.subplots(2, 2, figsize=figsize, facecolor=DARK_BACKGROUND)
    fig.suptitle('Prosody Comparison', fontsize=16, color=TEXT_COLOR, y=0.995)

    colors = [ACCENT_COLOR, SECONDARY_COLOR, '#E9A568', '#3B6DFF']

    # 子图1: F0轮廓对比
    ax1 = axes[0, 0]
    ax1.set_facecolor(DARK_SURFACE)
    for i, (f0_data, label) in enumerate(zip(all_f0, labels)):
        f0 = f0_data["f0_contour"]
        time = np.arange(len(f0)) * f0_data["hop_length"] / f0_data["sample_rate"]
        # 移除NaN用于绘图
        mask = ~np.isnan(f0)
        ax1.plot(time[mask], f0[mask], label=label, color=colors[i % len(colors)], alpha=0.8)

    ax1.set_xlabel('Time (s)', color=TEXT_COLOR)
    ax1.set_ylabel('F0 (Hz)', color=TEXT_COLOR)
    ax1.set_title('F0 Contour', color=TEXT_COLOR, pad=10)
    ax1.legend(facecolor=DARK_SURFACE, edgecolor=TEXT_COLOR, labelcolor=TEXT_COLOR)
    ax1.grid(True, alpha=0.2, color=TEXT_COLOR)
    ax1.tick_params(colors=TEXT_COLOR)
    for spine in ax1.spines.values():
        spine.set_edgecolor(TEXT_COLOR)
        spine.set_alpha(0.3)

    # 子图2: 能量包络对比
    ax2 = axes[0, 1]
    ax2.set_facecolor(DARK_SURFACE)
    for i, (energy_data, label) in enumerate(zip(all_energy, labels)):
        energy = energy_data["energy_contour_db"]
        time = np.arange(len(energy)) * energy_data["hop_length"] / energy_data["sample_rate"]
        ax2.plot(time, energy, label=label, color=colors[i % len(colors)], alpha=0.8)

    ax2.set_xlabel('Time (s)', color=TEXT_COLOR)
    ax2.set_ylabel('Energy (dB)', color=TEXT_COLOR)
    ax2.set_title('Energy Envelope', color=TEXT_COLOR, pad=10)
    ax2.legend(facecolor=DARK_SURFACE, edgecolor=TEXT_COLOR, labelcolor=TEXT_COLOR)
    ax2.grid(True, alpha=0.2, color=TEXT_COLOR)
    ax2.tick_params(colors=TEXT_COLOR)
    for spine in ax2.spines.values():
        spine.set_edgecolor(TEXT_COLOR)
        spine.set_alpha(0.3)

    # 子图3: F0统计对比（柱状图）
    ax3 = axes[1, 0]
    ax3.set_facecolor(DARK_SURFACE)
    x = np.arange(len(labels))
    width = 0.25

    f0_means = [m["f0"]["mean_hz"] for m in all_metrics]
    f0_stds = [m["f0"]["std_hz"] for m in all_metrics]
    f0_ranges = [m["f0"]["range_hz"] for m in all_metrics]

    ax3.bar(x - width, f0_means, width, label='Mean F0', color=colors[0], alpha=0.8)
    ax3.bar(x, f0_stds, width, label='F0 Std', color=colors[1], alpha=0.8)
    ax3.bar(x + width, f0_ranges, width, label='F0 Range', color=colors[2], alpha=0.8)

    ax3.set_xlabel('Audio', color=TEXT_COLOR)
    ax3.set_ylabel('Frequency (Hz)', color=TEXT_COLOR)
    ax3.set_title('F0 Statistics', color=TEXT_COLOR, pad=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.legend(facecolor=DARK_SURFACE, edgecolor=TEXT_COLOR, labelcolor=TEXT_COLOR)
    ax3.grid(True, axis='y', alpha=0.2, color=TEXT_COLOR)
    ax3.tick_params(colors=TEXT_COLOR)
    for spine in ax3.spines.values():
        spine.set_edgecolor(TEXT_COLOR)
        spine.set_alpha(0.3)

    # 子图4: 语速和停顿对比
    ax4 = axes[1, 1]
    ax4.set_facecolor(DARK_SURFACE)

    speech_rates = [m["speech_rate"]["syllables_per_second"] for m in all_metrics]
    pause_counts = [m["pauses"]["count"] for m in all_metrics]

    ax4_twin = ax4.twinx()

    bars1 = ax4.bar(x - width/2, speech_rates, width,
                    label='Speech Rate', color=colors[0], alpha=0.8)
    bars2 = ax4_twin.bar(x + width/2, pause_counts, width,
                         label='Pause Count', color=colors[1], alpha=0.8)

    ax4.set_xlabel('Audio', color=TEXT_COLOR)
    ax4.set_ylabel('Speech Rate (syll/s)', color=TEXT_COLOR)
    ax4_twin.set_ylabel('Pause Count', color=TEXT_COLOR)
    ax4.set_title('Speech Rate & Pauses', color=TEXT_COLOR, pad=10)
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels)

    # 合并图例
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2,
              facecolor=DARK_SURFACE, edgecolor=TEXT_COLOR, labelcolor=TEXT_COLOR)

    ax4.grid(True, axis='y', alpha=0.2, color=TEXT_COLOR)
    ax4.tick_params(colors=TEXT_COLOR)
    ax4_twin.tick_params(colors=TEXT_COLOR)
    for spine in ax4.spines.values():
        spine.set_edgecolor(TEXT_COLOR)
        spine.set_alpha(0.3)
    for spine in ax4_twin.spines.values():
        spine.set_edgecolor(TEXT_COLOR)
        spine.set_alpha(0.3)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, facecolor=DARK_BACKGROUND)
        print(f"✓ 对比图已保存: {output_path}")

    return fig


if __name__ == "__main__":
    # 测试代码
    import sys
    import json

    if len(sys.argv) < 2:
        print("用法: python prosody_metrics.py <音频文件路径>")
        sys.exit(1)

    audio_file = Path(sys.argv[1])

    print(f"分析韵律: {audio_file}")
    metrics = compute_prosody_metrics(audio_file)

    print("\n=== 韵律指标 ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False, default=str))
