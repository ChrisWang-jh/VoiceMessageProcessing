# 源代码模块说明

## 目录结构

```
src/
├── ablation/          # 消融实验模块
├── audio/             # 音频分析模块
├── synthesis/         # 语音合成模块
├── visualization/     # 可视化与报告生成
└── pipeline.py        # 主流程入口
```

## 模块职责

### `pipeline.py`
主流程入口，串联场景生成和语音合成两个步骤：
- 调用 LLM 扩写台词和生成表演指令
- 调用 TTS 模型合成语音
- 一条命令完成端到端流程

### `ablation/` - 消融实验
量化 LLM 扩写对韵律丰富度的贡献：
- `ablation_study.py` - 核心实验逻辑
- `ablation_pipeline.py` - 实验流程编排
- `ablation_analysis.py` - 统计分析和假设检验
- `run_ablation.py` - 主实验入口

### `audio/` - 音频分析
提取和分析语音信号特征：
- `audio_analysis.py` - MFCC、梅尔频谱、波形分析
- `prosody_metrics.py` - 韵律特征提取（F0、能量、语速、停顿）

### `synthesis/` - 语音合成
LLM 驱动的场景扩写和 TTS 合成：
- `generate_scene.py` - 使用 Qwen3-4B 扩写场景和表演指令
- `synthesize.py` - 使用 Qwen3-TTS 合成语音

### `visualization/` - 可视化
生成实验报告和对比图表：
- `generate_report.py` - 生成 Markdown 格式的实验报告
- `plot_comparison.py` - 绘制韵律对比图表（均值、效应量、轨迹）

## 使用示例

### 端到端生成
```bash
uv run python src/pipeline.py '台词是"你回来了"，情感是欣喜。' --output outputs/happy.wav
```

### 分步运行
```bash
# 1. 生成场景 JSON
uv run python src/synthesis/generate_scene.py '台词是"你回来了"，情感是愤怒。' --output outputs/angry.json

# 2. 合成语音
uv run python src/synthesis/synthesize.py outputs/angry.json --speaker Serena --output outputs/angry.wav
```

### 音频分析
```bash
uv run python src/audio/prosody_metrics.py outputs/happy.wav
```

### 消融实验
```bash
uv run python src/ablation/run_ablation.py
```
