"""调试消融实验脚本"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.synthesis.generate_scene import Scene, SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parent
model_path = ROOT / "models" / "Qwen2.5-3B-Instruct"

print(f"加载模型: {model_path}")
print(f"模型存在: {model_path.exists()}")

try:
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    print("✓ Tokenizer 加载成功")

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        local_files_only=True,
    )
    print("✓ Model 加载成功")

    # 测试生成
    prompt = "台词是'你回来了'，情感是欣喜"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    print(f"\n✓ Chat template 应用成功")
    print(f"Prompt length: {len(prompt_text)} chars")

    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    print(f"✓ Tokenization 成功")

    with torch.inference_mode():
        tokens = model.generate(**inputs, max_new_tokens=512, do_sample=False)

    response = tokenizer.decode(
        tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True
    )

    print(f"\n✓ 生成成功")
    print(f"Response length: {len(response)} chars")
    print(f"Response preview: {response[:200]}...")

    # 验证JSON
    scene = Scene.model_validate_json(response)
    print(f"\n✓ JSON 解析成功")
    print(f"Original line: {scene.original_line}")
    print(f"Emotion: {scene.emotion}")
    print(f"Scene: {scene.scene}")

except Exception as e:
    import traceback
    print(f"\n✗ 错误: {e}")
    traceback.print_exc()
