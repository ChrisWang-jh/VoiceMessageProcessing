"""下载缺失的tokenizer文件"""
from huggingface_hub import hf_hub_download
import os

# 设置镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

model_id = "Qwen/Qwen2.5-3B-Instruct"
local_dir = "Qwen/Qwen2___5-3B-Instruct"

files_to_download = [
    "vocab.json",
    "merges.txt",
    "tokenizer.json"
]

for filename in files_to_download:
    try:
        print(f"下载 {filename}...")
        hf_hub_download(
            repo_id=model_id,
            filename=filename,
            local_dir=local_dir,
            local_dir_use_symlinks=False
        )
        print(f"  ✓ {filename} 下载完成")
    except Exception as e:
        print(f"  ⚠ {filename} 下载失败或不存在: {e}")

print("\n完成！")
