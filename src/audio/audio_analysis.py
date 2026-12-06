"""音频信号分析模块

提供MFCC特征提取、梅尔频谱图、波形和频谱分析功能。
"""
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='librosa')

from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import librosa
import librosa.display
import soundfile as sf

# 设置中文字体（如果可用）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 深色主题配置
DARK_BACKGROUND = '#0A0D12'
DARK_SURFACE = '#161D2B'
ACCENT_COLOR = '#38BDF8'
TEXT_COLOR = '#E5E7EB'


def extract_mfcc(
    audio_path: Path,
    n_mfcc: int = 13,
    n_fft: int = 2048,
    hop_length: int = 512,
    include_delta: bool = True
) -> Dict[str, np.ndarray]:
    """提取MFCC特征

    Args:
        audio_path: 音频文件路径
        n_mfcc: MFCC系数数量（默认13维）
        n_fft: FFT窗口大小
        hop_length: 帧移
        include_delta: 是否包含一阶和二阶差分（Δ和ΔΔ）

    Returns:
        包含MFCC及其衍生特征的字典
    """
    # 加载音频
    y, sr = librosa.load(audio_path, sr=None)

    # 提取MFCC
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length
    )

    result = {
        "mfcc": mfcc,  # (n_mfcc, n_frames)
        "sample_rate": sr,
        "n_frames": mfcc.shape[1]
    }

    # 计算一阶和二阶差分
    if include_delta:
        delta_mfcc = librosa.feature.delta(mfcc)
        delta2_mfcc = librosa.feature.delta(mfcc, order=2)

        result["delta_mfcc"] = delta_mfcc
        result["delta2_mfcc"] = delta2_mfcc

        # 完整的39维特征 (13 + 13 + 13)
        result["mfcc_full"] = np.vstack([mfcc, delta_mfcc, delta2_mfcc])

    return result


def compute_mel_spectrogram(
    audio_path: Path,
    n_mels: int = 80,
    n_fft: int = 2048,
    hop_length: int = 512,
    fmax: Optional[int] = None
) -> Dict[str, np.ndarray]:
    """计算梅尔频谱图

    Args:
        audio_path: 音频文件路径
        n_mels: 梅尔频带数量
        n_fft: FFT窗口大小
        hop_length: 帧移
        fmax: 最高频率（Hz），None则为采样率的一半

    Returns:
        包含梅尔频谱及元数据的字典
    """
    # 加载音频
    y, sr = librosa.load(audio_path, sr=None)

    # 计算梅尔频谱
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmax=fmax or sr // 2
    )

    # 转换为对数刻度（dB）
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    return {
        "mel_spectrogram": mel_spec,
        "mel_spectrogram_db": mel_spec_db,
        "sample_rate": sr,
        "n_frames": mel_spec.shape[1],
        "n_mels": n_mels
    }


def plot_waveform(
    audio_path: Path,
    max_duration: Optional[float] = None,
    figsize: Tuple[int, int] = (12, 4)
) -> plt.Figure:
    """绘制音频波形图

    Args:
        audio_path: 音频文件路径
        max_duration: 最大显示时长（秒），None则显示全部
        figsize: 图像尺寸

    Returns:
        matplotlib Figure对象
    """
    # 加载音频
    y, sr = librosa.load(audio_path, sr=None, duration=max_duration)

    # 创建图表（深色主题）
    fig, ax = plt.subplots(figsize=figsize, facecolor=DARK_BACKGROUND)
    ax.set_facecolor(DARK_SURFACE)

    # 时间轴
    time = np.linspace(0, len(y) / sr, len(y))

    # 绘制波形
    ax.plot(time, y, color=ACCENT_COLOR, linewidth=0.5, alpha=0.8)
    ax.fill_between(time, y, alpha=0.3, color=ACCENT_COLOR)

    # 样式设置
    ax.set_xlabel('Time (s)', color=TEXT_COLOR, fontsize=11)
    ax.set_ylabel('Amplitude', color=TEXT_COLOR, fontsize=11)
    ax.set_title('Waveform', color=TEXT_COLOR, fontsize=13, pad=15)
    ax.grid(True, alpha=0.2, color=TEXT_COLOR, linestyle='--')
    ax.tick_params(colors=TEXT_COLOR)

    # 调整边框颜色
    for spine in ax.spines.values():
        spine.set_edgecolor(TEXT_COLOR)
        spine.set_alpha(0.3)

    plt.tight_layout()
    return fig


def plot_mel_spectrogram(
    audio_path: Path,
    max_duration: Optional[float] = None,
    n_mels: int = 80,
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """绘制梅尔频谱图

    Args:
        audio_path: 音频文件路径
        max_duration: 最大显示时长（秒）
        n_mels: 梅尔频带数量
        figsize: 图像尺寸

    Returns:
        matplotlib Figure对象
    """
    # 计算梅尔频谱
    y, sr = librosa.load(audio_path, sr=None, duration=max_duration)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize, facecolor=DARK_BACKGROUND)
    ax.set_facecolor(DARK_SURFACE)

    # 显示频谱图
    img = librosa.display.specshow(
        mel_spec_db,
        sr=sr,
        x_axis='time',
        y_axis='mel',
        ax=ax,
        cmap='viridis'
    )

    # 添加颜色条
    cbar = fig.colorbar(img, ax=ax, format='%+2.0f dB')
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    cbar.outline.set_edgecolor(TEXT_COLOR)
    cbar.outline.set_alpha(0.3)
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color=TEXT_COLOR)

    # 样式设置
    ax.set_xlabel('Time (s)', color=TEXT_COLOR, fontsize=11)
    ax.set_ylabel('Frequency (Hz)', color=TEXT_COLOR, fontsize=11)
    ax.set_title('Mel Spectrogram', color=TEXT_COLOR, fontsize=13, pad=15)
    ax.tick_params(colors=TEXT_COLOR)

    for spine in ax.spines.values():
        spine.set_edgecolor(TEXT_COLOR)
        spine.set_alpha(0.3)

    plt.tight_layout()
    return fig


def plot_mfcc_heatmap(
    audio_path: Path,
    max_duration: Optional[float] = None,
    n_mfcc: int = 13,
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """绘制MFCC热力图

    Args:
        audio_path: 音频文件路径
        max_duration: 最大显示时长（秒）
        n_mfcc: MFCC系数数量
        figsize: 图像尺寸

    Returns:
        matplotlib Figure对象
    """
    # 提取MFCC
    mfcc_data = extract_mfcc(audio_path, n_mfcc=n_mfcc, include_delta=False)
    mfcc = mfcc_data["mfcc"]
    sr = mfcc_data["sample_rate"]

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize, facecolor=DARK_BACKGROUND)
    ax.set_facecolor(DARK_SURFACE)

    # 显示MFCC热力图
    img = librosa.display.specshow(
        mfcc,
        sr=sr,
        x_axis='time',
        ax=ax,
        cmap='coolwarm'
    )

    # 添加颜色条
    cbar = fig.colorbar(img, ax=ax)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    cbar.outline.set_edgecolor(TEXT_COLOR)
    cbar.outline.set_alpha(0.3)
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color=TEXT_COLOR)

    # 样式设置
    ax.set_xlabel('Time (s)', color=TEXT_COLOR, fontsize=11)
    ax.set_ylabel('MFCC Coefficients', color=TEXT_COLOR, fontsize=11)
    ax.set_title(f'MFCC Features ({n_mfcc} coefficients)',
                 color=TEXT_COLOR, fontsize=13, pad=15)
    ax.tick_params(colors=TEXT_COLOR)

    for spine in ax.spines.values():
        spine.set_edgecolor(TEXT_COLOR)
        spine.set_alpha(0.3)

    plt.tight_layout()
    return fig


def analyze_audio(
    audio_path: Path,
    output_dir: Optional[Path] = None,
    max_duration: float = 30.0
) -> Dict:
    """一键分析音频文件，生成所有可视化

    Args:
        audio_path: 音频文件路径
        output_dir: 输出目录（None则只返回数据不保存图片）
        max_duration: 最大分析时长（秒）

    Returns:
        包含所有分析结果和图片路径的字典
    """
    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")

    # 提取特征
    mfcc_features = extract_mfcc(audio_path)
    mel_features = compute_mel_spectrogram(audio_path)

    # 音频基本信息
    y, sr = librosa.load(audio_path, sr=None)
    duration = len(y) / sr

    result = {
        "audio_path": str(audio_path),
        "duration": duration,
        "sample_rate": sr,
        "n_samples": len(y),
        "mfcc_shape": mfcc_features["mfcc"].shape,
        "mel_spec_shape": mel_features["mel_spectrogram"].shape
    }

    # 生成可视化
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        base_name = audio_path.stem

        # 波形图
        fig_waveform = plot_waveform(audio_path, max_duration=max_duration)
        waveform_path = output_dir / f"{base_name}_waveform.png"
        fig_waveform.savefig(waveform_path, dpi=150, facecolor=DARK_BACKGROUND)
        plt.close(fig_waveform)
        result["waveform_plot"] = str(waveform_path)

        # 梅尔频谱图
        fig_mel = plot_mel_spectrogram(audio_path, max_duration=max_duration)
        mel_path = output_dir / f"{base_name}_mel_spectrogram.png"
        fig_mel.savefig(mel_path, dpi=150, facecolor=DARK_BACKGROUND)
        plt.close(fig_mel)
        result["mel_spectrogram_plot"] = str(mel_path)

        # MFCC热力图
        fig_mfcc = plot_mfcc_heatmap(audio_path, max_duration=max_duration)
        mfcc_path = output_dir / f"{base_name}_mfcc.png"
        fig_mfcc.savefig(mfcc_path, dpi=150, facecolor=DARK_BACKGROUND)
        plt.close(fig_mfcc)
        result["mfcc_plot"] = str(mfcc_path)

        print(f"✓ 分析完成，图表已保存到: {output_dir}")

    return result


if __name__ == "__main__":
    # 测试代码
    import sys

    if len(sys.argv) < 2:
        print("用法: python audio_analysis.py <音频文件路径>")
        sys.exit(1)

    audio_file = Path(sys.argv[1])
    output = Path("outputs/analysis")

    print(f"分析音频: {audio_file}")
    result = analyze_audio(audio_file, output_dir=output)

    print("\n=== 分析结果 ===")
    print(f"时长: {result['duration']:.2f}s")
    print(f"采样率: {result['sample_rate']}Hz")
    print(f"MFCC形状: {result['mfcc_shape']}")
    print(f"梅尔频谱形状: {result['mel_spec_shape']}")
