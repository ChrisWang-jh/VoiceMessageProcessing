"""下载 Qwen3-4B-Instruct-2507 模型"""
from huggingface_hub import snapshot_download
import os
from pathlib import Path

# 设置镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

model_id = "Qwen/Qwen3-4B-Instruct-2507"
local_dir = Path("models/Qwen3-4B-Instruct-2507")

print(f"开始下载 {model_id}...")
print(f"保存到: {local_dir}")
print("\n这个模型约8GB，可能需要一些时间...\n")

try:
    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
        resume_download=True,  # 支持断点续传
        max_workers=4,
    )
    print(f"\n✓ 模型下载完成！")
    print(f"保存在: {local_dir.absolute()}")

    # 验证关键文件
    required_files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]

    print("\n验证关键文件:")
    all_good = True
    for fname in required_files:
        fpath = local_dir / fname
        if fpath.exists():
            print(f"  ✓ {fname}")
        else:
            print(f"  ✗ {fname} 缺失")
            all_good = False

    if all_good:
        print("\n模型文件完整，可以使用！")
    else:
        print("\n警告: 部分文件缺失，可能需要重新下载")

except Exception as e:
    print(f"\n✗ 下载失败: {e}")
    import traceback
    traceback.print_exc()
