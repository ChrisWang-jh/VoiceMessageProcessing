"""重复采样稳定性实验

TTS 使用随机采样（do_sample=true, temperature=0.9），单次生成的结果里混有
采样噪声。本脚本对每个样本的三种条件各重复生成 N 次，用逐样本均值做配对
检验，并报告条件内的重复标准差，用来区分"真实效应"与"采样噪声"。

条件：
    A = LLM 扩写文本 + LLM 详细表演指令
    B = 原始台词 + 简单情感标签
    C = LLM 扩写文本 + 简单情感标签（同文本对照）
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

METRIC_KEYS = ["f0_range", "f0_std", "energy_range", "speech_rate", "pause_count"]


def collect(metrics: Dict) -> Dict:
    return {
        "f0_range": metrics["f0"]["range_hz"],
        "f0_std": metrics["f0"]["std_hz"],
        "energy_range": metrics["energy"]["dynamic_range"],
        "speech_rate": metrics["speech_rate"]["syllables_per_second"],
        "pause_count": metrics["pauses"]["count"],
    }


def paired(a, b) -> Dict:
    a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
    diff = a_arr - b_arr
    out = {"n": int(len(diff)), "a_mean": float(a_arr.mean()),
           "b_mean": float(b_arr.mean()), "mean_diff": float(diff.mean())}
    if len(diff) >= 2:
        t, p = stats.ttest_rel(a_arr, b_arr)
        sd = float(diff.std(ddof=1))
        out.update({"t_statistic": float(t), "p_value": float(p),
                    "significant": bool(p < 0.05),
                    "cohens_dz": float(diff.mean() / sd) if sd > 0 else 0.0})
    return out


def main():
    parser = argparse.ArgumentParser(description="重复采样稳定性实验")
    parser.add_argument("--data-dir", default="outputs/ablation_data")
    parser.add_argument("--output", default="outputs/ablation_results")
    parser.add_argument("--speaker", default="Vivian")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    repeat_dir = data_dir / "repeats"
    repeat_dir.mkdir(parents=True, exist_ok=True)

    metas = [json.loads(p.read_text(encoding="utf-8"))
             for p in sorted(data_dir.glob("sample_*_metadata.json"))]
    if not metas:
        raise SystemExit(f"未找到元数据: {data_dir}")

    tts_model = load_tts_model()
    results = []
    for meta in metas:
        idx, emotion = meta["index"], meta["emotion"]
        emotion_cn = EMOTION_CN.get(emotion, emotion)
        simple = f"以{emotion_cn}的情感朗读"
        conds = {
            "A": (meta["llm_text"], meta["llm_instruct"]),
            "B": (meta["original_line"], simple),
            "C": (meta["llm_text"], simple),
        }
        per_cond = {c: {k: [] for k in METRIC_KEYS} for c in conds}
        for name, (text, instruct) in conds.items():
            for r in range(args.repeats):
                path = repeat_dir / f"sample_{idx}_{name}_r{r+1}_{emotion}.wav"
                print(f"[{idx}] {name} repeat {r+1}/{args.repeats}")
                synthesize(text, instruct, args.speaker, path, model=tts_model)
                vals = collect(compute_prosody_metrics(path))
                for k in METRIC_KEYS:
                    per_cond[name][k].append(vals[k])

        # 逐条件取重复均值
        means = {c: {k: float(np.mean(v)) for k, v in per_cond[c].items()}
                 for c in per_cond}
        # 条件内重复标准差（采样噪声）
        rep_std = {c: {k: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
                       for k, v in per_cond[c].items()}
                   for c in per_cond}
        results.append({"index": idx, "emotion": emotion, "prompt": meta["prompt"],
                        "means": means, "repeat_std": rep_std})

    comparisons = {}
    for name, a_key, b_key in [
        ("A_llm_vs_B_baseline", "A", "B"),
        ("C_textonly_vs_B_baseline", "C", "B"),
        ("A_llm_vs_C_textonly", "A", "C"),
    ]:
        comparisons[name] = {
            k: paired([r["means"][a_key][k] for r in results],
                      [r["means"][b_key][k] for r in results])
            for k in METRIC_KEYS
        }

    summary = {"repeats": args.repeats, "n_cases": len(results),
               "comparisons": comparisons, "per_case": results}
    out_path = out_dir / "repeat_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                   default=str), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"重复 {args.repeats} 次的逐样本均值配对检验")
    print("=" * 70)
    labels = {
        "A_llm_vs_B_baseline": "A LLM全流程 vs B 基线",
        "C_textonly_vs_B_baseline": "C 同文本/简单指令 vs B 基线",
        "A_llm_vs_C_textonly": "A vs C（详细指令单独效应）",
    }
    for name in comparisons:
        print(f"\n{labels[name]}")
        for k in METRIC_KEYS:
            r = comparisons[name][k]
            p = r.get("p_value")
            ptxt = f"p={p:.4f}" if p is not None else "样本不足"
            print(f"  {k:14s} A={r['a_mean']:.3f}  B={r['b_mean']:.3f}  "
                  f"差={r['mean_diff']:+.3f}  {ptxt}")
    print(f"\n已保存: {out_path}")


if __name__ == "__main__":
    main()
