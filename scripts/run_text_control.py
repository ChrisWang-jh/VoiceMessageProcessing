"""补充对照：同文本条件（text-only control）

主实验对比 LLM 版（扩写文本 + 详细表演指令）与基线版（原句 + 简单情感标签），
两者同时改变了文本长度和指令详略。本脚本加入第三条件 C：
    C = LLM 扩写后的文本 + 简单情感标签（与基线相同的指令模板）

由此可拆解：
    A vs B  总效应（LLM 全流程）
    C vs B  文本扩写本身的效应
    A vs C  详细表演指令单独的效应
"""
import warnings
warnings.filterwarnings('ignore')

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats

from src.synthesis.synthesize import load_tts_model, synthesize
from src.audio.prosody_metrics import compute_prosody_metrics
from run_ablation import EMOTION_CN


def load_metadata(data_dir: Path) -> List[Dict]:
    """读取消融数据目录下所有样本元数据。"""
    metas = []
    for p in sorted(data_dir.glob("sample_*_metadata.json")):
        try:
            metas.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"[跳过] {p.name}: {e}")
    return metas


def collect(metrics: Dict) -> Dict:
    """从韵律指标里取出用于统计的标量。"""
    return {
        "f0_range": metrics["f0"]["range_hz"],
        "f0_std": metrics["f0"]["std_hz"],
        "energy_range": metrics["energy"]["dynamic_range"],
        "speech_rate": metrics["speech_rate"]["syllables_per_second"],
        "pause_count": metrics["pauses"]["count"],
    }


def paired(a: List[float], b: List[float]) -> Dict:
    """a 相对 b 的平均改进与配对 t 检验。"""
    a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
    diff = a_arr - b_arr
    out = {"n": int(len(diff)), "a_mean": float(a_arr.mean()),
           "b_mean": float(b_arr.mean()), "mean_diff": float(diff.mean())}
    if len(diff) >= 2:
        t, p = stats.ttest_rel(a_arr, b_arr)
        sd = float(diff.std(ddof=1))
        out.update({
            "t_statistic": float(t), "p_value": float(p),
            "significant": bool(p < 0.05),
            "cohens_dz": float(diff.mean() / sd) if sd > 0 else 0.0,
        })
    return out


def main():
    parser = argparse.ArgumentParser(description="生成同文本对照条件并比较")
    parser.add_argument("--data-dir", default="outputs/ablation_data")
    parser.add_argument("--output", default="outputs/ablation_results")
    parser.add_argument("--speaker", default="Vivian")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = load_metadata(data_dir)
    if not metas:
        raise SystemExit(f"未找到元数据: {data_dir}")

    # 加载 TTS 一次，生成同文本条件音频。
    tts_model = load_tts_model()
    rows = []
    for meta in metas:
        emotion_cn = EMOTION_CN.get(meta["emotion"], meta["emotion"])
        instruct = f"以{emotion_cn}的情感朗读"
        path = data_dir / f"sample_{meta['index']}_textonly_{meta['emotion']}.wav"
        print(f"\n[{meta['index']}] {meta['llm_text']}")
        print(f"  指令: {instruct}")
        synthesize(meta["llm_text"], instruct, args.speaker, path, model=tts_model)

        m_llm = compute_prosody_metrics(Path(meta["llm_audio"]))
        m_text = compute_prosody_metrics(path)
        m_base = compute_prosody_metrics(Path(meta["baseline_audio"]))
        rows.append({
            "index": meta["index"], "emotion": meta["emotion"],
            "prompt": meta["prompt"], "llm_text": meta["llm_text"],
            "textonly_audio": str(path),
            "llm": collect(m_llm), "textonly": collect(m_text),
            "baseline": collect(m_base),
        })

    # 三种对比：A vs B、C vs B、A vs C。
    keys = ["f0_range", "f0_std", "energy_range", "speech_rate", "pause_count"]
    comparisons = {}
    for name, a_key, b_key in [
        ("A_llm_vs_B_baseline", "llm", "baseline"),
        ("C_textonly_vs_B_baseline", "textonly", "baseline"),
        ("A_llm_vs_C_textonly", "llm", "textonly"),
    ]:
        comparisons[name] = {
            k: paired([r[a_key][k] for r in rows], [r[b_key][k] for r in rows])
            for k in keys
        }

    summary = {"n_cases": len(rows), "comparisons": comparisons,
               "per_case": rows}
    out_path = out_dir / "text_control_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                   default=str), encoding="utf-8")

    print("\n" + "=" * 70)
    print("三条件拆解（均值与配对检验）")
    print("=" * 70)
    labels = {
        "A_llm_vs_B_baseline": "A LLM全流程 vs B 基线",
        "C_textonly_vs_B_baseline": "C 同文本/简单指令 vs B 基线（文本扩写效应）",
        "A_llm_vs_C_textonly": "A vs C（详细指令单独效应）",
    }
    for name in comparisons:
        print(f"\n{labels[name]}")
        for k in keys:
            r = comparisons[name][k]
            p = r.get("p_value")
            ptxt = f"p={p:.4f}" if p is not None else "样本不足"
            print(f"  {k:14s} A={r['a_mean']:.3f}  B={r['b_mean']:.3f}  "
                  f"差={r['mean_diff']:+.3f}  {ptxt}")
    print(f"\n已保存: {out_path}")


if __name__ == "__main__":
    main()
