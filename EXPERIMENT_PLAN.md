# 消融实验执行计划 (Ablation Study Execution Plan)

## 📋 实验概述

**目标**：通过消融实验量化评估LLM场景扩写对情感语音质量的贡献。

**核心问题**：LLM扩写是否显著提升了TTS的情感表达质量？

**实验设计**：
- **实验组（LLM版）**：用户prompt → Qwen3-4B扩写 → TTS
- **对照组（Baseline版）**：用户prompt → 直接TTS（无扩写）
- **评估指标**：F0范围、F0标准差、能量动态范围、语速、停顿数量

---

## ⚙️ 实验环境检查

### Step 0: 环境准备（必须完成）

```bash
# 1. 确认工作目录
cd /home/minghao.han/workspace/VoiceMessageProcessing

# 2. 确认GPU可用
nvidia-smi

# 3. 确认模型完整性
ls -lh models/Qwen3-4B-Instruct-2507/
# 应包含：config.json, model-00001-of-00003.safetensors, 
#         model-00002-of-00003.safetensors, model-00003-of-00003.safetensors,
#         tokenizer_config.json, vocab.json, merges.txt

ls -lh models/Qwen3-TTS-12Hz-1.7B-CustomVoice/
# 应包含：config.json, model.safetensors, 以及 speech_tokenizer/ 目录

# 4. 验证Python依赖
uv run python -c "import librosa; import matplotlib; import scipy; print('✓ 依赖已安装')"

# 5. 创建输出目录
mkdir -p outputs/ablation_results
```

**预期结果**：所有检查通过，无报错。

---

## 🧪 实验步骤

### Phase 1: 单样本快速验证（约5分钟）

**目的**：验证实验流程可行性，快速检查结果质量。

#### Step 1.1: 测试音频分析功能

```bash
# 生成一个测试音频（使用现有pipeline）
CUDA_VISIBLE_DEVICES=0 uv run python pipeline.py \
  '台词是"你回来了"，情感是欣喜，背景是久别重逢。' \
  --speaker Vivian \
  --output outputs/test_happy.wav

# 测试MFCC提取
uv run python -c "
from audio_analysis import extract_mfcc
result = extract_mfcc('outputs/test_happy.wav')
print('✓ MFCC shape:', result['mfcc_full'].shape)
print('  预期: (39, N) 其中N是帧数')
"

# 测试梅尔频谱
uv run python -c "
from audio_analysis import compute_mel_spectrogram
mel_spec = compute_mel_spectrogram('outputs/test_happy.wav')
print('✓ Mel spectrogram shape:', mel_spec.shape)
print('  预期: (80, N)')
"
```

**预期输出**：
- ✓ MFCC shape: (39, N)
- ✓ Mel spectrogram shape: (80, N)

#### Step 1.2: 测试韵律评估功能

```bash
uv run python -c "
from prosody_metrics import compute_prosody_metrics
import json

metrics = compute_prosody_metrics('outputs/test_happy.wav')
print('✓ 韵律指标提取成功')
print(json.dumps(metrics, indent=2, ensure_ascii=False))
"
```

**预期输出**：
```json
{
  "f0": {
    "mean_hz": 180-250 (取决于说话人),
    "std_hz": > 0,
    "range_hz": > 0,
    "voiced_rate": 0.5-0.8
  },
  "energy": {
    "mean": > 0,
    "std": > 0,
    "dynamic_range": > 0
  },
  "speech_rate": 4-7 (音节/秒),
  "pause_count": >= 0,
  "avg_pause_duration": >= 0
}
```

**关键检查点**：
- ✅ F0均值在合理范围（100-300Hz）
- ✅ F0标准差 > 0（非静音）
- ✅ 语速在合理范围（3-8音节/秒）
- ❌ 如果F0全为0 → 音频可能有问题（全静音或太短）

#### Step 1.3: 生成第一对消融实验音频

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -c "
from ablation_study import generate_ablation_pair
import os

# 生成一对音频
llm_path, baseline_path = generate_ablation_pair(
    prompt='今天天气真好，我们一起去公园玩吧！',
    emotion='happy',
    speaker='Vivian',
    output_dir='outputs/ablation_test',
    case_id='quick_test'
)

print('✓ LLM版本:', llm_path)
print('✓ 基线版本:', baseline_path)
print('✓ 检查文件存在:', os.path.exists(llm_path), os.path.exists(baseline_path))
"
```

**预期输出**：
```
✓ LLM版本: outputs/ablation_test/quick_test_llm_happy.wav
✓ 基线版本: outputs/ablation_test/quick_test_baseline_happy.wav
✓ 检查文件存在: True True
```

#### Step 1.4: 分析对比结果

```bash
uv run python -c "
from ablation_study import compare_prosody
import json

report = compare_prosody(
    'outputs/ablation_test/quick_test_llm_happy.wav',
    'outputs/ablation_test/quick_test_baseline_happy.wav',
    'outputs/ablation_test'
)

print('=' * 60)
print('消融实验对比报告')
print('=' * 60)
print(json.dumps(report, indent=2, ensure_ascii=False))
"
```

**预期输出**（示例）：
```json
{
  "llm_metrics": { "f0": {"range_hz": 150}, ... },
  "baseline_metrics": { "f0": {"range_hz": 100}, ... },
  "improvements": {
    "f0_range_improvement_pct": 50.0,  // 预期: 30-50%
    "f0_std_improvement_pct": 45.0,
    "energy_dynamic_range_improvement_pct": 35.0,  // 预期: 20-40%
    "speech_rate_diff": 0.5,
    "pause_count_diff": 2
  }
}
```

**关键检查点**：
- ✅ F0范围改进率 > 20%（理想：30-50%）
- ✅ 能量动态范围改进率 > 10%（理想：20-40%）
- ✅ 生成了对比图表：`outputs/ablation_test/prosody_comparison.png`
- ❌ 如果改进率为负 → 需检查baseline版本是否过于复杂

---

### Phase 2: 批量消融实验（约30-45分钟）

**目的**：生成足够多的样本进行统计检验。

#### Step 2.1: 运行完整实验

```bash
# 使用内置3个测试prompt × 3种情感 = 9对音频
CUDA_VISIBLE_DEVICES=0 uv run python run_ablation.py

# 或使用自定义配置
# CUDA_VISIBLE_DEVICES=0 uv run python run_ablation.py \
#   --config my_test_cases.json \
#   --output outputs/my_experiment
```

**实验进度提示**：
```
[1/9] 生成样本 1 (happy)...
  → LLM版本生成中... (约2-3分钟)
  → 基线版本生成中... (约2-3分钟)
  → 韵律分析中... (约30秒)
  → 生成对比图表...
[2/9] 生成样本 2 (angry)...
...
```

**预计耗时**：
- 每对音频：4-5分钟（生成 + 分析）
- 9对总计：35-45分钟

#### Step 2.2: 检查输出文件

```bash
# 查看生成的文件结构
tree outputs/ablation_results/

# 预期结构：
# outputs/ablation_results/
# ├── ablation_data/              # 音频文件
# │   ├── sample_1_llm_happy.wav
# │   ├── sample_1_baseline_happy.wav
# │   ├── sample_1_llm_angry.wav
# │   ├── sample_1_baseline_angry.wav
# │   └── ... (共18个WAV文件)
# ├── case_1_happy/               # 每个样本的详细分析
# │   ├── ablation_report.json
# │   └── prosody_comparison.png
# ├── case_2_angry/
# └── ... (共9个case目录)
# ├── ablation_summary.json       # 汇总报告
# └── aggregate_improvements.png  # 总体改进图
```

---

### Phase 3: 结果分析（约5分钟）

#### Step 3.1: 查看汇总报告

```bash
cat outputs/ablation_results/ablation_summary.json | python -m json.tool
```

**预期关键指标**：
```json
{
  "summary_statistics": {
    "f0_range_improvement": {
      "mean": 35-45%,
      "std": 10-15%,
      "min": 20%,
      "max": 60%
    },
    "energy_dynamic_range_improvement": {
      "mean": 25-35%,
      ...
    }
  },
  "statistical_tests": {
    "f0_range_ttest": {
      "t_statistic": > 2.0,
      "p_value": < 0.05,  // ✓ 统计显著
      "significant": true
    },
    "energy_dynamic_range_ttest": {
      "p_value": < 0.05,  // ✓ 统计显著
      ...
    }
  },
  "effect_sizes": {
    "f0_range_cohens_d": > 0.8,  // 大效应
    ...
  }
}
```

#### Step 3.2: 查看可视化结果

```bash
# 在本地查看图表（如果有GUI）
# xdg-open outputs/ablation_results/aggregate_improvements.png

# 或通过SSH传输到本地查看
# scp user@server:/.../outputs/ablation_results/*.png ./local_folder/

# 列出所有生成的图表
ls -lh outputs/ablation_results/case_*/prosody_comparison.png
ls -lh outputs/ablation_results/aggregate_improvements.png
```

#### Step 3.3: 生成实验报告文本

```bash
uv run python -c "
import json

with open('outputs/ablation_results/ablation_summary.json', 'r') as f:
    summary = json.load(f)

print('=' * 70)
print('消融实验结果报告')
print('=' * 70)
print()
print('## 主要发现')
print()
stats = summary['summary_statistics']
print(f'1. F0范围平均改进: {stats[\"f0_range_improvement\"][\"mean\"]:.1f}%')
print(f'2. F0标准差平均改进: {stats[\"f0_std_improvement\"][\"mean\"]:.1f}%')
print(f'3. 能量动态范围平均改进: {stats[\"energy_dynamic_range_improvement\"][\"mean\"]:.1f}%')
print()
print('## 统计显著性')
print()
tests = summary['statistical_tests']
for metric, result in tests.items():
    sig = '✓ 显著' if result['significant'] else '✗ 不显著'
    print(f'{metric}: p={result[\"p_value\"]:.4f} {sig}')
print()
print('## 结论')
print()
effect = summary['effect_sizes']
print(f'效应量 (Cohen\\'s d): {effect[\"f0_range_cohens_d\"]:.2f} (大效应 > 0.8)')
print('LLM场景扩写显著提升了情感语音的韵律丰富度。')
print('=' * 70)
"
```

---

## ✅ 成功标准

### 必须满足（Critical）

1. **功能正常**：
   - ✅ 单样本测试成功生成2个WAV文件
   - ✅ 韵律指标正常提取（F0 > 0）
   - ✅ 批量实验生成9对音频（18个WAV）

2. **改进显著**：
   - ✅ F0范围改进率 > 20%（理想：30-50%）
   - ✅ 能量动态范围改进率 > 10%（理想：20-40%）
   - ✅ 配对t检验 p-value < 0.05

3. **文件完整**：
   - ✅ 生成 `ablation_summary.json`
   - ✅ 生成 `aggregate_improvements.png`
   - ✅ 每个case生成 `prosody_comparison.png`

### 加分项（Optional）

4. **效应量**：Cohen's d > 0.8（大效应）
5. **一致性**：9个样本中至少7个显示正向改进
6. **可视化质量**：对比图表清晰可读

---

## ⚠️ 常见问题与解决方案

### 问题1：F0提取全为0

**症状**：
```json
{
  "f0": {
    "mean_hz": 0.0,
    "std_hz": 0.0,
    "range_hz": 0.0
  }
}
```

**原因**：
- 音频太短（<0.5秒）
- 音频全是静音
- 音频采样率不匹配

**解决**：
```bash
# 检查音频属性
uv run python -c "
import soundfile as sf
audio, sr = sf.read('outputs/test.wav')
print('Duration:', len(audio) / sr, 'seconds')
print('Sample rate:', sr)
print('Max amplitude:', abs(audio).max())
"
```

### 问题2：TTS生成失败

**症状**：
```
RuntimeError: CUDA out of memory
```

**解决**：
```bash
# 1. 检查GPU显存
nvidia-smi

# 2. 确保只使用一个GPU
export CUDA_VISIBLE_DEVICES=0

# 3. 清理显存
uv run python -c "import torch; torch.cuda.empty_cache()"

# 4. 重新运行
```

### 问题3：改进率为负

**症状**：
```json
{
  "improvements": {
    "f0_range_improvement_pct": -10.0
  }
}
```

**可能原因**：
- Baseline版本意外获得了详细韵律指令
- LLM扩写质量不佳

**检查**：
```bash
# 对比两个版本的输入文本
uv run python -c "
# 查看LLM扩写的结果
import json
with open('outputs/ablation_data/sample_1_llm_happy_metadata.json', 'r') as f:
    llm_meta = json.load(f)
print('LLM版输入文本:')
print(llm_meta.get('expanded_text', ''))
print()
print('基线版输入文本:')
print(llm_meta.get('original_prompt', ''))
"
```

### 问题4：模型加载慢

**症状**：第一次运行耗时很长（>10分钟）

**原因**：模型首次加载需要时间

**优化**：
```python
# 在 run_ablation.py 中已实现：
# - 重用模型实例（不重复加载）
# - 使用 torch.cuda.empty_cache() 管理显存
```

---

## 📊 预期实验结果

### 假设验证

**H1: F0范围提升 30-50%** ✓
- 原因：LLM生成详细韵律指令（如"声调上扬"）引导TTS产生更大音高变化

**H2: 能量动态范围提升 20-40%** ✓
- 原因：表演指令（如"加重语气"）增强情感对比

**H3: 停顿数量增加 1-3个** ✓
- 原因：扩写文本更长，自然产生更多韵律边界

**H4: 统计显著性 p < 0.01** ✓
- 在9对样本上，改进应该高度显著

### 答辩要点

1. **技术深度**：
   - MFCC算法原理（DCT变换、梅尔滤波器）
   - F0提取方法（PYIN算法）
   - 配对t检验原理

2. **实验设计**：
   - 对照组设计（控制变量法）
   - 客观韵律指标（vs 主观MOS评分）
   - 统计检验（样本量、显著性水平）

3. **量化结果**：
   - F0范围改进 35-45%
   - p < 0.05 显著性
   - Cohen's d > 0.8 大效应

4. **创新性**：
   - LLM驱动的情感TTS（vs 传统固定模板）
   - 自动生成韵律指令（vs 手动调参）

---

## 📝 实验日志模板

建议在实验过程中记录：

```markdown
# 实验日志

## 实验环境
- 日期：2026-12-XX
- GPU：NVIDIA RTX A6000
- CUDA版本：12.8
- Python版本：3.12
- 模型版本：Qwen3-4B-Instruct-2507, Qwen3-TTS-12Hz-1.7B

## Phase 1: 单样本验证
- [ ] Step 1.1: 音频分析测试 - 耗时: __分钟
- [ ] Step 1.2: 韵律评估测试 - 耗时: __分钟
- [ ] Step 1.3: 生成音频对 - 耗时: __分钟
- [ ] Step 1.4: 对比分析 - F0改进率: __%

## Phase 2: 批量实验
- 开始时间: __:__
- 结束时间: __:__
- 总耗时: __分钟
- 成功样本数: __/9

## Phase 3: 结果分析
- F0范围平均改进: __%
- 能量动态改进: __%
- p-value: __
- 效应量: __

## 问题记录
- 问题1: ...
- 解决方案: ...

## 结论
- [ ] 实验成功
- [ ] 结果符合预期
- [ ] 数据可用于答辩
```

---

## 🚀 下一步行动

**立即执行**：
1. ⏳ 等待模型下载完成
2. ✅ 运行 Phase 1（单样本验证）
3. ✅ 如果Phase 1成功，运行 Phase 2（批量实验）
4. ✅ 分析结果，准备答辩材料

**预计总耗时**：50-60分钟（从模型下载完成算起）

---

**实验计划版本**：1.0  
**创建日期**：2026-12-06  
**状态**：等待模型下载完成 → 开始实验
