# 中文情感语音生成

语音信息处理课程大作业：输入台词、情感及可选背景，自动扩写情景和表演指令，再生成语音。

```text
用户 prompt → Qwen3-4B-Instruct-2507 → 场景 JSON → Qwen3-TTS CustomVoice → WAV
```

## 1. 安装环境

需要 Linux、[uv](https://docs.astral.sh/uv/) 和可用的 NVIDIA GPU。当前使用 Python 3.12、PyTorch 2.8.0（CUDA 12.8）和 BF16，已在 RTX A6000 上验证；无需安装 FlashAttention。

以下命令均在项目根目录执行：

```bash
uv python install 3.12
uv sync --locked
```

Ubuntu 若缺少音频系统依赖：

```bash
sudo apt-get update
sudo apt-get install -y sox libsndfile1
```

## 2. 下载模型

通过 ModelScope 下载完整权重，已有模型可跳过：

```bash
uv run --locked modelscope download \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --local_dir models/Qwen3-4B-Instruct-2507

uv run --locked modelscope download \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --local_dir models/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

模型来源：[语言模型](https://www.modelscope.cn/models/Qwen/Qwen3-4B-Instruct-2507)、[TTS 模型](https://www.modelscope.cn/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)。脚本从项目的 `models/` 加载权重，TTS 目录中的 `speech_tokenizer/` 也必须保留。

## 3. 项目结构

```
VoiceMessageProcessing/
├── src/                         # 源代码
│   ├── ablation/                # 消融实验模块
│   ├── audio/                   # 音频分析模块
│   ├── synthesis/               # 语音合成模块
│   ├── visualization/           # 可视化与报告生成
│   └── pipeline.py              # 主流程入口
├── scripts/                     # 实用脚本
│   ├── download_*.py            # 模型下载脚本
│   ├── run_*.py                 # 实验运行脚本
│   └── *.sh                     # Bash 自动化脚本
├── tests/                       # 测试用例
├── docs/                        # 文档
├── models/                      # 模型权重
├── outputs/                     # 生成结果
└── [配置文件]                   # pyproject.toml 等
```

## 4. 一条命令生成语音

先通过 `nvidia-smi` 确认空闲 GPU，将下面的 `0` 替换为对应编号：

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked python src/pipeline.py \
  '台词是”你回来了”，情感是欣喜，背景是久别重逢。' \
  --speaker Uncle_Fu \
  --output outputs/happy.wav
```

输出：

- `outputs/happy.json`：原句、情感、场景、扩写台词、表演指令。
- `outputs/happy.wav`：使用所选音色合成的中文语音。

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `prompt` | 必填，描述台词、情感及可选背景 | 无 |
| `--speaker` | 预置音色 | `Vivian` |
| `--output` | WAV 路径，必须以 `.wav` 结尾；JSON 保存为同名前缀 | `outputs/speech.wav` |

可选音色：`Vivian`、`Serena`、`Uncle_Fu`、`Dylan`、`Eric`、`Ryan`、`Aiden`、`Ono_Anna`、`Sohee`。

总脚本顺序启动两个进程，第一步成功退出后才运行 TTS。同名输出会被覆盖。

## 5. 分步运行

```bash
uv run --locked python src/synthesis/generate_scene.py \
  '台词是”你回来了”，情感是愤怒。' \
  --output outputs/angry.json

uv run --locked python src/synthesis/synthesize.py outputs/angry.json \
  --speaker Serena \
  --output outputs/angry.wav
```

`generate_scene.py` 顶部的 `SYSTEM_PROMPT` 控制扩写规则。JSON 固定包含 `original_line`、`emotion`、`scene`、`text`、`instruct`；TTS 分别读取 `text` 作为朗读内容、`instruct` 作为表演指令。第一步报错时应先解决错误，再运行 TTS。

依赖由 `pyproject.toml` 和 `uv.lock` 管理。模型、虚拟环境和生成结果已通过 `.gitignore` 排除。

---

## 6. 消融实验：量化LLM扩写的增益 ⭐ 已完成

通过**三条件对比**（A: LLM全流程、B: 基线、C: 同文本对照），拆解「文本扩写」和「表演指令」各自的贡献。

### 5.1 实验结果概览

**完整报告**：📄 [`docs/ABLATION_RESULTS.md`](docs/ABLATION_RESULTS.md)（含假设核对、统计检验、局限讨论、复现命令）

**可视化图表**（所有图表位于 `outputs/ablation_results/`）：
- 📊 [`comparison_means.png`](outputs/ablation_results/comparison_means.png) — 三条件在五个指标上的均值对比（带标准误）
- 📈 [`comparison_effect_sizes.png`](outputs/ablation_results/comparison_effect_sizes.png) — 三组配对检验的 Cohen's dz 效应量
- 📉 [`comparison_f0_trajectory.png`](outputs/ablation_results/comparison_f0_trajectory.png) — 逐样本 F0 范围轨迹（9 样本 × 3 条件）
- 📊 [`aggregate_improvements.png`](outputs/ablation_results/aggregate_improvements.png) — A vs B 的总体改进柱状图

**核心发现**：
- ✅ **A vs B（主实验）**：F0 范围 +47.5%（p=0.0093，Cohen's dz=1.13）、F0 标准差 +48.1%（p=0.043）、停顿 +2.2（p=0.0003）
- ⚠️ **能量范围仅 +7.7%（p=0.57，不显著）** — 推翻了原假设 H2 的 20–40% 预期
- 🔍 **拆解关键**：
  - **C vs B**：F0 范围 +53.7 Hz（p=0.0021）— 光是文本扩写就产生了全部 F0 提升
  - **A vs C**：F0 范围 −5.7 Hz（p=0.64）— **详细表演指令相对文本扩写没有可测量增益**

**结论**：LLM 对韵律丰富度的提升主要来自「台词扩写」（文本变长），而非「表演指令细化」。

### 6.2 快速复现

**主实验**（3 台词 × 3 情感 = 9 对）：
```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked python src/ablation/run_ablation.py
```

**同文本对照**（拆解文本和指令的贡献）：
```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked python scripts/run_text_control.py
```

**重复实验**（3 次重复 × 9 样本 = 81 段音频，验证稳定性）：
```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked python scripts/run_repeats.py
```

输出目录结构：
```
outputs/ablation_results/
├── ablation_data/              # 主实验音频（18 段）
├── text_control_data/          # 同文本对照音频（9 段）
├── repeat_data/                # 重复实验音频（81 段）
├── case_*/                     # 每个样本的详细分析
│   ├── ablation_report.json
│   └── prosody_comparison.png
├── ablation_summary.json       # 主实验汇总（A vs B）
├── text_control_summary.json   # 同文本对照汇总（C vs B / A vs C）
├── repeat_summary.json         # 重复实验汇总（含条件内标准差）
└── *.png                       # 可视化图表
```

### 6.3 核心评估指标

**韵律丰富度**（情感表达质量）：
- **F0 范围（Hz）**：音高变化跨度 → 情感起伏
- **F0 标准差（Hz）**：音高波动程度 → 韵律动态
- **能量动态范围**：音量对比度 → 情感强度

**节奏感**：
- **语速（音节/秒）**：说话速度
- **停顿数量**：韵律结构复杂度

**统计检验**：配对 t 检验（p 值）+ Cohen's dz（效应量）+ 一致性统计（9 样本中有几个同向改进）

### 6.4 假设核对

| 假设 | 预期 | 实测（A vs B） | 结论 |
|---|---|---|---|
| **H1: F0 范围提升 30–50%** | ✅ | +47.5%（p=0.0093） | ✅ **支持**，但归因于文本扩写而非指令 |
| **H2: 能量范围提升 20–40%** | ❌ | +7.7%（p=0.57） | ❌ **推翻** — TTS 模型对能量控制不敏感 |
| **H3: 停顿数量增加** | ✅ | +2.2（p=0.0003） | ✅ **强支持** — 文本变长自然带来更多停顿 |

**局限**：
- 单说话人（Vivian）— 结论泛化性待多音色验证
- 时长混淆 — A 版 3.6s vs B 版 1.2s，长音频天然有更大 F0 幅值
- 能量范围用 `max-min`，对离群帧敏感；F0 标准差更稳健但也显著

---

## 7. 信号分析工具

提取MFCC、梅尔频谱等语音信号特征：

```bash
# 分析单个音频文件
uv run --locked python src/audio/audio_analysis.py outputs/happy.wav

# 对比两个音频的韵律
uv run --locked python src/audio/prosody_metrics.py outputs/happy.wav
```

输出：
- 波形图（时域信号）
- 梅尔频谱图（时频域表示）
- MFCC热力图（13维系数）
- F0轮廓、能量包络、语速统计

---

TTS 未固定随机种子，重复运行的音频可能不同。
