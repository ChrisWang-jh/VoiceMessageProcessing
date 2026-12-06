"""测试使用fast tokenizer"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path.cwd()
model_path = ROOT / "models" / "Qwen2.5-3B-Instruct"

print(f"模型路径: {model_path}")
print(f"存在: {model_path.exists()}")

# 检查目录中的文件
print("\n目录内容:")
for f in sorted(model_path.iterdir()):
    if f.is_file():
        print(f"  - {f.name}")

# 尝试加载fast tokenizer
try:
    print("\n尝试加载 fast tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        use_fast=True,  # 强制使用fast tokenizer
        trust_remote_code=True
    )
    print("✓ Fast tokenizer 加载成功！")
    print(f"  Tokenizer类型: {type(tokenizer).__name__}")
    print(f"  词表大小: {len(tokenizer)}")

    # 测试编码
    text = "你好，世界！"
    tokens = tokenizer.encode(text)
    print(f"\n测试编码: '{text}'")
    print(f"  Token IDs: {tokens}")
    print(f"  解码回来: '{tokenizer.decode(tokens)}'")

except Exception as e:
    import traceback
    print(f"\n✗ 加载失败: {e}")
    traceback.print_exc()

    # 尝试slow tokenizer
    print("\n\n尝试加载 slow tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True,
            use_fast=False,
            trust_remote_code=True
        )
        print("✓ Slow tokenizer 加载成功！")
        print(f"  Tokenizer类型: {type(tokenizer).__name__}")
    except Exception as e2:
        print(f"✗ Slow tokenizer 也失败: {e2}")
        traceback.print_exc()
