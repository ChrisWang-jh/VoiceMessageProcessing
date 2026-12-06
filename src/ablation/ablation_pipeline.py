"""
消融实验流程：生成LLM版本和Baseline版本的成对音频样本
用于量化LLM扩写对情感语音质量的影响
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

# 强制离线模式，避免网络请求
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# 添加项目根目录到路径，以便导入generate_scene
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.synthesis.generate_scene import Scene, SYSTEM_PROMPT
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate_scene_data(prompt: str) -> Dict:
    """调用LLM生成场景数据（复用generate_scene.py的逻辑）

    Args:
        prompt: 用户prompt，例如"台词是'你回来了'，情感是欣喜"

    Returns:
        场景JSON字典
    """
    # 加载语言模型（使用符号链接后的路径）
    model_path = ROOT / "models" / "Qwen2.5-3B-Instruct"

    print(f"加载本地模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        local_files_only=True,
    )

    # 生成场景
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        tokens = model.generate(**inputs, max_new_tokens=512, do_sample=False)

    response = tokenizer.decode(
        tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True
    )

    # 校验并返回
    scene = Scene.model_validate_json(response)

    # 释放模型显存
    del model, tokenizer
    torch.cuda.empty_cache()

    return scene.model_dump()


def synthesize_llm_version(
    scene_data: Dict,
    speaker: str,
    output_path: Path
) -> Path:
    """使用完整LLM流程合成语音（扩写 + 详细指令）

    Args:
        scene_data: LLM生成的场景数据
        speaker: 说话人音色
        output_path: 输出音频路径

    Returns:
        生成的音频文件路径
    """
    # 加载TTS模型
    model = Qwen3TTSModel.from_pretrained(
        str(ROOT / "models" / "Qwen3-TTS-12Hz-1.7B-CustomVoice"),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        local_files_only=True,
    )

    # 使用LLM生成的扩写台词和详细指令
    wavs, sample_rate = model.generate_custom_voice(
        text=scene_data["text"],
        instruct=scene_data["instruct"],
        language="Chinese",
        speaker=speaker,
    )

    # 保存音频
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, wavs[0], sample_rate)

    # 释放模型显存
    del model
    torch.cuda.empty_cache()

    return output_path


def synthesize_baseline_version(
    original_line: str,
    emotion: str,
    speaker: str,
    output_path: Path
) -> Path:
    """直接TTS合成（跳过LLM扩写，使用简单情感标签）

    这是消融实验的对照组：
    - text: 只用原始台词，不扩写
    - instruct: 简单情感标签 "以{emotion}的情感朗读"

    Args:
        original_line: 原始台词
        emotion: 情感标签
        speaker: 说话人音色
        output_path: 输出音频路径

    Returns:
        生成的音频文件路径
    """
    # 加载TTS模型
    model = Qwen3TTSModel.from_pretrained(
        str(ROOT / "models" / "Qwen3-TTS-12Hz-1.7B-CustomVoice"),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        local_files_only=True,
    )

    # 使用原始台词 + 简单情感指令（无LLM扩写）
    simple_instruct = f"以{emotion}的情感朗读"

    wavs, sample_rate = model.generate_custom_voice(
        text=original_line,
        instruct=simple_instruct,
        language="Chinese",
        speaker=speaker,
    )

    # 保存音频
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, wavs[0], sample_rate)

    # 释放模型显存
    del model
    torch.cuda.empty_cache()

    return output_path


def run_ablation_study(
    prompt: str,
    case_id: str,
    speaker: str = "Vivian",
    output_dir: Path = None
) -> Dict:
    """运行单个样本的消融实验，生成成对音频

    Args:
        prompt: 用户prompt
        case_id: 样本ID（用于文件命名）
        speaker: 说话人音色
        output_dir: 输出目录

    Returns:
        包含元数据的字典
    """
    if output_dir is None:
        output_dir = ROOT / "outputs" / "ablation"

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"处理样本: {case_id}")
    print(f"Prompt: {prompt}")
    print(f"{'='*60}")

    # Step 1: 生成场景数据（LLM扩写）
    print("\n[1/3] 调用LLM生成场景数据...")
    scene_data = generate_scene_data(prompt)

    print(f"  原始台词: {scene_data['original_line']}")
    print(f"  情感: {scene_data['emotion']}")
    print(f"  扩写台词: {scene_data['text']}")
    print(f"  表演指令: {scene_data['instruct'][:50]}...")

    # Step 2: 生成LLM版本（完整流程）
    print("\n[2/3] 生成LLM版本（扩写 + 详细指令）...")
    llm_audio_path = output_dir / f"{case_id}_llm.wav"
    synthesize_llm_version(scene_data, speaker, llm_audio_path)
    print(f"  已保存: {llm_audio_path}")

    # Step 3: 生成Baseline版本（跳过扩写）
    print("\n[3/3] 生成Baseline版本（原句 + 简单指令）...")
    baseline_audio_path = output_dir / f"{case_id}_baseline.wav"
    synthesize_baseline_version(
        scene_data["original_line"],
        scene_data["emotion"],
        speaker,
        baseline_audio_path
    )
    print(f"  已保存: {baseline_audio_path}")

    # 保存元数据
    metadata = {
        "case_id": case_id,
        "prompt": prompt,
        "original_line": scene_data["original_line"],
        "emotion": scene_data["emotion"],
        "scene": scene_data["scene"],
        "llm_text": scene_data["text"],
        "llm_instruct": scene_data["instruct"],
        "baseline_text": scene_data["original_line"],
        "baseline_instruct": f"以{scene_data['emotion']}的情感朗读",
        "speaker": speaker,
        "llm_audio": str(llm_audio_path),
        "baseline_audio": str(baseline_audio_path)
    }

    metadata_path = output_dir / f"{case_id}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"\n  元数据已保存: {metadata_path}")

    return metadata


def batch_ablation(test_cases_file: Path, speaker: str = "Vivian", output_dir: Path = None):
    """批量运行消融实验

    Args:
        test_cases_file: 测试样本JSON文件路径
        speaker: 说话人音色
        output_dir: 输出目录
    """
    # 加载测试样本
    test_cases = json.loads(test_cases_file.read_text(encoding="utf-8"))

    total = len(test_cases)
    print(f"\n开始批量消融实验")
    print(f"测试样本数: {total}")
    print(f"说话人: {speaker}")
    print(f"输出目录: {output_dir or ROOT / 'outputs' / 'ablation'}")

    results = []
    for i, case in enumerate(test_cases, 1):
        print(f"\n进度: {i}/{total}")

        prompt = f"台词是'{case['line']}'，情感是{case['emotion']}"

        try:
            metadata = run_ablation_study(
                prompt=prompt,
                case_id=case["id"],
                speaker=speaker,
                output_dir=output_dir
            )
            results.append(metadata)
            print(f"✓ {case['id']} 完成")

        except Exception as e:
            print(f"✗ {case['id']} 失败: {e}")
            continue

    # 保存汇总元数据
    if output_dir is None:
        output_dir = ROOT / "outputs" / "ablation"

    summary_path = output_dir / "ablation_summary.json"
    summary_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2)
    )

    print(f"\n{'='*60}")
    print(f"批量实验完成！")
    print(f"成功: {len(results)}/{total}")
    print(f"汇总文件: {summary_path}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="消融实验：对比LLM扩写版本和Baseline版本"
    )
    parser.add_argument(
        "--mode",
        choices=["single", "batch"],
        default="batch",
        help="运行模式：single（单个样本）或batch（批量）"
    )
    parser.add_argument(
        "--prompt",
        help="单个样本模式：用户prompt"
    )
    parser.add_argument(
        "--case-id",
        help="单个样本模式：样本ID"
    )
    parser.add_argument(
        "--test-cases",
        type=Path,
        default=ROOT / "test_cases.json",
        help="批量模式：测试样本JSON文件"
    )
    parser.add_argument(
        "--speaker",
        default="Vivian",
        help="说话人音色"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="输出目录"
    )

    args = parser.parse_args()

    if args.mode == "single":
        if not args.prompt or not args.case_id:
            parser.error("单个样本模式需要 --prompt 和 --case-id 参数")

        run_ablation_study(
            prompt=args.prompt,
            case_id=args.case_id,
            speaker=args.speaker,
            output_dir=args.output_dir
        )

    else:  # batch mode
        batch_ablation(
            test_cases_file=args.test_cases,
            speaker=args.speaker,
            output_dir=args.output_dir
        )


if __name__ == "__main__":
    main()
