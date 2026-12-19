#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合并版 perf_by_ratio: 50k & 100k 双尺度同图。
4 行 (EQT P/S, PhaseNet P/S) x 3 列 (CRPS/Precision/Recall), 横轴 = 5 个配比 (仅注入档 2.5-100%, 无 0%)。
颜色区分规模: 50k = 蓝 (tab:blue), 100k = 橙 (tab:orange);
散点形状区分配比: 1-1-1-1 方, 6-1-1-1 圆, 1-6-1-1 菱, 1-1-6-1 三角, 1-1-1-6 x。
散点画全部 run; 异常标灰: Dixon's Q 检验 (95%, 组 = 同 model+scale+err+ratio,
各 3 个 run; precision/recall 剔低值, crps 剔高值; EQT precision/recall 另含
P 或 S = 0 规则), 被剔 run 标灰并从 median 中剔除;
median 不画线, 统一圆形点 (scale 色实心 + 黑边)。图例文字用 "training sets"。
"""
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INJ = "/home/eczx/syd_projects/instance_prep/inject_train"
EXT = "/media/eczx/Elements/dataset_quality/instance_prep/inject_train"
CFG = [("50k", os.path.join(EXT, "50k_reinj"), "train 40k"),
       ("100k", os.path.join(EXT, "instance100k_reinj"), "train 87k")]
LEVELS = ["2.5", "5", "7.5", "10", "15", "20", "30", "40", "50",
          "60", "70", "80", "90", "100"]
RATIOS = ["1-1-1-1", "6-1-1-1", "1-6-1-1", "1-1-6-1", "1-1-1-6"]
SEEDS = [1234, 42, 0]
MODELS = ["eqt", "phasenet"]
TITLES = {"eqt": "EQTransformer", "phasenet": "PhaseNet"}
# 颜色: 50k 蓝, 100k 橙 (与 perf_by_errcount / perf_by_error_merged 一致)
CSCALE = {"50k": "tab:blue", "100k": "tab:orange"}
# 形状: 配比 -> marker
RMARK = {"1-1-1-1": "s", "6-1-1-1": "o", "1-6-1-1": "D",
         "1-1-6-1": "^", "1-1-1-6": "x"}
RLBL = {"1-1-1-1": "Balanced", "1-1-1-6": "IT-dom", "1-1-6-1": "FE-dom",
        "1-6-1-1": "EN-dom", "6-1-1-1": "UE-dom"}
COL_TH = float(os.environ.get("COL_TH", "0.3"))
METRICS = [("crps", "CRPS (s)"), ("precision", "Precision"),
           ("recall", "Recall")]


# Dixon's Q 检验临界值 (alpha=0.95, 单侧)
QCRIT = {3: 0.970, 4: 0.829, 5: 0.710, 6: 0.625, 7: 0.568,
         8: 0.608, 9: 0.564, 10: 0.530}


def dixon_low_mask(vals):
    """Dixon's Q 低值离群剔除, 返回布尔保留掩码。"""
    vals = np.asarray(vals, dtype=float)
    keep = np.ones(len(vals), dtype=bool)
    while keep.sum() >= 3:
        v = vals[keep]
        order = np.argsort(v)
        x = v[order]
        rng = x[-1] - x[0]
        q = (x[1] - x[0]) / rng if rng > 0 else 0.0
        if q > QCRIT.get(len(x), QCRIT[10]):
            cur = np.where(keep)[0][order[0]]
            keep[cur] = False
        else:
            break
    return keep


def dixon_high_mask(vals):
    """Dixon's Q 高值离群剔除, 返回布尔保留掩码 (用于 CRPS)。"""
    return dixon_low_mask(-np.asarray(vals, dtype=float))


def collect():
    rows, missing = [], []
    for scale, tree, _ in CFG:
        for m in MODELS:
            for ri, r in enumerate(RATIOS):
                for e in LEVELS:
                    for s in SEEDS:
                        d = os.path.join(tree, r, f"seed{s}", f"{m}_{e}p")
                        mj = os.path.join(d, "test_metrics.json")
                        cj = os.path.join(d, "crps_test.csv")
                        if not (os.path.exists(mj) and os.path.exists(cj)):
                            missing.append((scale, r, e, s, m))
                            continue
                        f = json.load(open(mj))
                        c = pd.read_csv(cj)
                        rows.append(dict(scale=scale, model=m, ratio_i=ri,
                                         ratio=r, err=e, seed=s,
                                         crps_p=c.crps_p.mean(),
                                         crps_s=c.crps_s.mean(),
                                         precision_p=f["precision_p"],
                                         precision_s=f["precision_s"],
                                         recall_p=f["recall_p"],
                                         recall_s=f["recall_s"],
                                         f1_p=f["f1_p"], f1_s=f["f1_s"]))
    df = pd.DataFrame(rows)
    df["col_p"] = df.f1_p < COL_TH
    df["col_s"] = df.f1_s < COL_TH
    # Dixon's Q 离群标记: 组 = (model, scale, err, ratio), 各 3 个 run
    for ph in ["p", "s"]:
        for met in ["precision", "recall"]:
            df[f"flag_{ph}_{met}"] = False
        df[f"flag_crps_{ph}"] = False
    for m in MODELS:
        for scale, _, _ in CFG:
            sub_e = df[(df.model == m) & (df.scale == scale)]
            for (e, r), g in sub_e.groupby(["err", "ratio"]):
                for ph in ["p", "s"]:
                    for met in ["precision", "recall"]:
                        col = f"{met}_{ph}"
                        km = dixon_low_mask(g[col].to_numpy())
                        df.loc[g.index[~km], f"flag_{ph}_{met}"] = True
                    kc = dixon_high_mask(g[f"crps_{ph}"].to_numpy())
                    df.loc[g.index[~kc], f"flag_crps_{ph}"] = True
    for m in MODELS:
        n = {c: int(df[(df.model == m)][c].sum()) for c in
             ["flag_p_precision", "flag_p_recall", "flag_s_precision",
              "flag_s_recall", "flag_crps_p", "flag_crps_s"]}
        print(f"  Dixon Q outliers ({m}): {n}")
    print(f"实取 {len(df)}, 缺 {len(missing)}, "
          f"P崩塌 {int(df.col_p.sum())}, S崩塌 {int(df.col_s.sum())} (th={COL_TH:g})")
    for x in missing:
        print("  缺:", x)
    return df


def main():
    df = collect()
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(4, 3, figsize=(15, 15))
    for i, (m, ph) in enumerate([(m, ph) for m in MODELS for ph in ["p", "s"]]):
        for j, (metric, ylab) in enumerate(METRICS):
            ax = axes[i][j]
            k = f"{metric}_{ph}"
            for scale in ["50k", "100k"]:
                sub = df[(df.model == m) & (df.scale == scale)].copy()
                # 剔除规则 (逐面板): crps 用 Dixon 高值; EQT-S precision/recall
                # 用 P或S=0; 其余用 Dixon 低值
                if metric == "crps":
                    sub["keep"] = ~sub[f"flag_crps_{ph}"]
                elif m == "eqt" and ph == "s":
                    sub["keep"] = ~((sub.precision_p == 0) | (sub.recall_p == 0)
                                    | (sub.precision_s == 0)
                                    | (sub.recall_s == 0))
                else:
                    sub["keep"] = ~sub[f"flag_{ph}_{metric}"]
                c = CSCALE[scale]
                off = -0.18 if scale == "50k" else 0.18
                # 散点画全部 run (被剔的灰), median 用剔除后的 run
                for ratio, grp in sub.groupby("ratio"):
                    mk = RMARK.get(ratio, "o")
                    x = grp.ratio_i + off + rng.uniform(-0.06, 0.06, len(grp))
                    kb = grp.keep.to_numpy()
                    ax.scatter(x[kb], grp[k][kb], s=20, alpha=0.5, c=c,
                               marker=mk, edgecolors="none", zorder=4)
                    if (~kb).any():
                        ax.scatter(x[~kb], grp[k][~kb], s=20, alpha=0.55,
                                   c="0.55", marker=mk, edgecolors="none",
                                   zorder=3)
                gm = (sub[sub.keep].groupby("ratio_i")[k].median())
                # median: 不画线, 统一圆形点, scale 色实心 + 黑边
                ax.scatter(gm.index + off, gm.values, s=75, c=c, marker="o",
                           edgecolors="k", linewidths=0.8, zorder=6)
            ax.set_xticks(range(len(RATIOS)))
            ax.set_xticklabels([RLBL.get(r, r) for r in RATIOS], fontsize=9)
            ax.set_xlim(-0.5, len(RATIOS) - 0.5)
            ax.grid(alpha=0.4)
            ax.set_title(f"{TITLES[m]} - {ph.upper()} ({metric})", fontsize=11.5)
            if i == 3:
                ax.set_xlabel("composition ratio")
            ax.set_ylabel(ylab)
            if j > 0:
                ax.set_ylim(0, 1)
                ax.set_yticks(np.arange(0, 1.01, 0.2))
    scale_handles = [
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor=CSCALE["50k"], markersize=7, alpha=0.7,
               linestyle="none", label="50k training sets"),
        Line2D([0], [0], marker="o", color="k",
               markerfacecolor=CSCALE["50k"], markersize=9, linestyle="none",
               markeredgewidth=0.8, label="50k median"),
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor=CSCALE["100k"], markersize=7, alpha=0.7,
               linestyle="none", label="100k training sets"),
        Line2D([0], [0], marker="o", color="k",
               markerfacecolor=CSCALE["100k"], markersize=9, linestyle="none",
               markeredgewidth=0.8, label="100k median"),
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor="0.55", markersize=7, alpha=0.7,
               linestyle="none", label="anomalies"),
    ]
    ratio_handles = [Line2D([0], [0], marker=mk, color="0.35",
                            linestyle="none", markersize=8,
                            label=RLBL.get(r, r))
                     for r, mk in RMARK.items()]
    fig.subplots_adjust(left=0.06, right=0.995, top=0.965, bottom=0.10,
                        hspace=0.42, wspace=0.2)
    fig.legend(ratio_handles, [h.get_label() for h in ratio_handles],
               loc="lower center", ncol=5, fontsize=10.5, frameon=False,
               bbox_to_anchor=(0.5, 0.006))
    fig.legend(scale_handles, [h.get_label() for h in scale_handles],
               loc="lower center", ncol=5, fontsize=11, frameon=False,
               bbox_to_anchor=(0.5, 0.041))
    outs = [os.path.join(INJ, "perf_by_ratio_merged.png"),
            os.path.join(INJ, "perf_by_ratio_merged.tif"),
            os.path.join(EXT, "perf_by_ratio_merged.png"),
            os.path.join(EXT, "perf_by_ratio_merged.tif")]
    fig.savefig(outs[0], dpi=300)
    fig.savefig(outs[1], dpi=300)
    plt.close(fig)
    for p in outs[2:]:
        shutil.copy(outs[0] if p.endswith(".png") else outs[1], p)
    print("saved:", *outs, sep="\n  ")


if __name__ == "__main__":
    main()
