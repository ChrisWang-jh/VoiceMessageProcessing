"""运行消融实验的主脚本

对比 LLM 扩写版（扩写台词 + 表演指令）和基线版（原句 + 简单情感标签）
的韵律质量。设计为 3 段台词 × 3 种情感 = 9 对样本，保证同一台词在不同
情感下对照，控制内容变量。
"""
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import json
import argparse
from typing import List, Dict

import torch

from src.synthesis.generate_scene import load_scene_model, generate_scene
from src.synthesis.synthesize import load_tts_model, synthesize
from src.ablation.ablation_study import run_ablation_experiment


# 英文情感标签 → 中文，用于 prompt 与基线指令。
EMOTION_CN = {
    "happy": "欣喜",
    "angry": "愤怒",
    "sad": "难过",
    "excited": "兴奋",
    "calm": "平静",
}

# 默认 3 段中性台词，可在三种情感下朗读，便于做因子设计。
DEFAULT_LINES = ["你回来了", "我们明天再谈吧", "这件事我知道了"]
DEFAULT_EMOTIONS = ["happy", "angry", "sad"]


def build_cases(lines: List[str], emotions: List[str]) -> List[Dict]:
    """按台词 × 情感展开为实验样本列表。"""
    cases = []
    for line in lines:
        for emotion in emotions:
            cases.append({
                "line": line,
                "emotion": emotion,
                "emotion_cn": EMOTION_CN.get(emotion, emotion),
                "prompt": f"台词是'{line}'，情感是{EMOTION_CN.get(emotion, emotion)}",
            })
    return cases


def synthesize_llm_version(scene, speaker: str, output_path: Path,
                           tts_model) -> Dict:
    """生成 LLM 扩写版本：复用阶段 1 的扩写台词与表演指令，交给 TTS。"""
    print(f"  [LLM版] 台词: {scene.text}")
    print(f"  [LLM版] 指令: {scene.instruct}")
    synthesize(scene.text, scene.instruct, speaker, output_path, model = tts_model)
    return {"text": scene.text, "instruct": scene.instruct,
            "original_line": scene.original_line, "scene": scene.scene}


def synthesize_baseline_version(case: Dict, speaker: str, output_path: Path,
                                tts_model) -> Dict:
    """生成基线版本：直接用原始台词 + 简单情感标签，不经过 LLM 扩写。"""
    instruct = f"以{case['emotion_cn']}的情感朗读"
    print(f"  [基线版] 台词: {case['line']}")
    print(f"  [基线版] 指令: {instruct}")
    synthesize(case["line"], instruct, speaker, output_path, model = tts_model)
    return {"text": case["line"], "instruct": instruct}


def main():
    parser = argparse.ArgumentParser(description = "运行消融实验")
    parser.add_argument("--config", type = str, help = "测试样本配置文件（JSON 格式）")
    parser.add_argument("--output", type = str, default = "outputs/ablation_results",
                        help = "实验结果输出目录")
    parser.add_argument("--data-dir", type = str, default = "outputs/ablation_data",
                        help = "成对音频输出目录")
    parser.add_argument("--speaker", type = str, default = "Vivian", help = "说话人音色")
    args = parser.parse_args()

    # 构造测试样本：配置文件可给 lines/emotions，也兼容旧的 prompts/emotions。
    if args.config:
        config = json.loads(Path(args.config).read_text(encoding = "utf-8"))
        if "lines" in config:
            lines, emotions = config["lines"], config["emotions"]
        elif "prompts" in config and "emotions" in config:
            # 旧格式：prompt 已包含情感，直接一对一配对。
            lines = None
            pairs = list(zip(config["prompts"], config["emotions"]))
        else:
            raise SystemExit("配置文件需要 lines+emotions 或 prompts+emotions 字段")
    else:
        lines, emotions = DEFAULT_LINES, DEFAULT_EMOTIONS
        pairs = None

    if lines is not None:
        cases = build_cases(lines, emotions)
    else:
        cases = []
        for prompt, emotion in pairs:
            # 旧格式无法可靠拆出台词，把引号内的内容当作台词；否则整句用作台词。
            if "'" in prompt and "'" in prompt[prompt.index("'") + 1:]:
                line = prompt.split("'")[1]
            else:
                line = prompt
            cases.append({
                "line": line, "emotion": emotion,
                "emotion_cn": EMOTION_CN.get(emotion, emotion),
                "prompt": prompt,
            })

    print(f"测试样本: {len(cases)} 对（{args.speaker}）")
    for c in cases:
        print(f"  - [{c['emotion']}] {c['prompt']}")

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents = True, exist_ok = True)

    # 阶段 1：加载 LLM 一次，为所有样本生成扩写结果。
    print("\n" + "=" * 60)
    print("阶段1: LLM 场景扩写")
    print("=" * 60)
    tokenizer, llm_model = load_scene_model()
    scenes = []
    for i, case in enumerate(cases, 1):
        print(f"\n[{i}/{len(cases)}] {case['prompt']}")
        try:
            scenes.append(generate_scene(case["prompt"], tokenizer, llm_model))
        except Exception as e:
            print(f"  [错误] LLM 扩写失败: {e}")
            scenes.append(None)
    del llm_model
    torch.cuda.empty_cache()

    # 阶段 2：加载 TTS 一次，为所有样本生成 LLM 版与基线版音频。
    print("\n" + "=" * 60)
    print("阶段2: 合成成对音频")
    print("=" * 60)
    tts_model = load_tts_model()
    test_cases = []
    for i, (case, scene) in enumerate(zip(cases, scenes), 1):
        if scene is None:
            continue
        print(f"\n[{i}/{len(cases)}] {case['prompt']}")
        llm_path = data_dir / f"sample_{i}_llm_{case['emotion']}.wav"
        baseline_path = data_dir / f"sample_{i}_baseline_{case['emotion']}.wav"
        try:
            llm_meta = synthesize_llm_version(scene, args.speaker, llm_path,
                                              tts_model)
            baseline_meta = synthesize_baseline_version(case, args.speaker,
                                                        baseline_path, tts_model)
        except Exception as e:
            print(f"  [错误] 合成失败: {e}")
            continue

        metadata = {
            "index": i, "prompt": case["prompt"],
            "original_line": case["line"], "emotion": case["emotion"],
            "speaker": args.speaker,
            "llm_text": llm_meta["text"], "llm_instruct": llm_meta["instruct"],
            "llm_original_line": llm_meta["original_line"],
            "llm_scene": llm_meta["scene"],
            "baseline_text": baseline_meta["text"],
            "baseline_instruct": baseline_meta["instruct"],
            "llm_audio": str(llm_path), "baseline_audio": str(baseline_path),
        }
        (data_dir / f"sample_{i}_{case['emotion']}_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii = False, indent = 2), encoding = "utf-8")

        test_cases.append({
            "prompt": case["prompt"], "emotion": case["emotion"],
            "speaker": args.speaker,
            "llm_audio": str(llm_path), "baseline_audio": str(baseline_path),
        })
    del tts_model
    torch.cuda.empty_cache()

    if not test_cases:
        print("❌ 没有成功生成的测试样本，实验终止。")
        return

    print(f"\n✓ 成功准备 {len(test_cases)}/{len(cases)} 个测试样本")

    # 阶段 3：韵律分析与统计检验。
    print("\n" + "=" * 60)
    print("阶段3: 韵律分析与统计检验")
    print("=" * 60)
    run_ablation_experiment(test_cases = test_cases,
                            output_base_dir = Path(args.output))
    print(f"\n✓ 实验完成！结果保存在: {args.output}")


if __name__ == "__main__":
    main()
