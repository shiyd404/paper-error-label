#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合并版 perf_by_error: 50k & 100k 双尺度同图。
4 行 (EQT P/S, PhaseNet P/S) x 3 列 (CRPS/Precision/Recall), 横轴 = 误差比例 0-100%。
颜色区分规模: 50k = 蓝 (tab:blue), 100k = 橙 (tab:orange);
形状区分配比: 1-1-1-1 方, 6-1-1-1 圆, 1-6-1-1 菱, 1-1-6-1 三角, 1-1-1-6 x, 默认(error0) 圆。
散点画全部 run, 不剔除;
50k/100k 的 0% 组 = 旧 error0 (seed 0/42/1234) + error0_recheck 新种子 (NEW_SEEDS)。
剔除规则: precision/recall 面板 (EQT-P, PhaseNet P/S) 用 Dixon's Q 检验
剔除低值离群 (组 = 同 model+scale+level+ratio; error0 组 9 个 run,
带错组各 3 个; 仅剔除显著低值, 高值不动), 被剔 run 在该面板标灰并从
median/mean 剔除; crps 面板 (全部模型与相位) 用 Dixon's Q 检验剔除
高值离群, 用 crps 自己的值, 与 precision/recall 无关;
EQT-S precision/recall 面板: run 级 P 或 S 的 precision/recall 任一为 0
则标灰并剔除。
median (实线) 与 mean (虚线) 在剔除后按组统计:
组 = 同 (model, phase, scale, level) 的全部 run (error0 组为干净 run)。
图例中 "runs" 一律写作 "training sets"。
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
CFG = [("50k", os.path.join(EXT, "50k_reinj"), os.path.join(EXT, "50k")),
       ("100k", os.path.join(EXT, "instance100k_reinj"),
        os.path.join(EXT, "instance100k"))]
LEVELS = [0, 2.5, 5, 7.5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100]
RATIOS = ["1-1-1-1", "6-1-1-1", "1-6-1-1", "1-1-6-1", "1-1-1-6"]
SEEDS = [1234, 42, 0]
NEW_SEEDS = [5252, 5373, 1763, 470, 9256, 9870]   # error0_recheck series, 50k & 100k
MODELS = ["eqt", "phasenet"]
TITLES = {"eqt": "EQTransformer", "phasenet": "PhaseNet"}
# 颜色: 50k 蓝, 100k 橙 (与 perf_by_errcount 一致)
CSCALE = {"50k": "tab:blue", "100k": "tab:orange"}
# 形状: 配比 -> marker (error0 等未列出的默认圆)
RMARK = {"1-1-1-1": "s", "6-1-1-1": "o", "1-6-1-1": "D",
         "1-1-6-1": "^", "1-1-1-6": "x"}
RLBL = {"1-1-1-1": "Balanced", "1-1-1-6": "IT-dom", "1-1-6-1": "FE-dom",
        "1-6-1-1": "EN-dom", "6-1-1-1": "UE-dom"}
COL_TH = float(os.environ.get("COL_TH", "0.3"))
METRICS = [("crps", "CRPS (s)"), ("precision", "Precision"),
           ("recall", "Recall")]


def collect():
    rows, missing = [], []
    for scale, tree, old in CFG:
        for m in MODELS:
            for s in SEEDS:                      # 0%: 旧树 error0
                d = os.path.join(old, "error0", f"seed{s}", m)
                mj = os.path.join(d, "test_metrics.json")
                cj = os.path.join(d, "crps.csv")
                if not (os.path.exists(mj) and os.path.exists(cj)):
                    missing.append((scale, 0, "error0", s, m))
                    continue
                f = json.load(open(mj))
                c = pd.read_csv(cj)
                rows.append(dict(scale=scale, model=m, level=0.0,
                                 ratio="error0", seed=s,
                                 crps_p=c.crps_p.mean(), crps_s=c.crps_s.mean(),
                                 precision_p=f["precision_p"],
                                 precision_s=f["precision_s"],
                                 recall_p=f["recall_p"], recall_s=f["recall_s"],
                                 f1_p=f["f1_p"], f1_s=f["f1_s"]))
            for lv in LEVELS:
                if lv == 0:
                    continue
                for r in RATIOS:
                    for s in SEEDS:
                        d = os.path.join(tree, r, f"seed{s}", f"{m}_{lv:g}p")
                        mj = os.path.join(d, "test_metrics.json")
                        cj = os.path.join(d, "crps_test.csv")
                        if not (os.path.exists(mj) and os.path.exists(cj)):
                            missing.append((scale, lv, r, s, m))
                            continue
                        f = json.load(open(mj))
                        c = pd.read_csv(cj)
                        rows.append(dict(scale=scale, model=m, level=float(lv),
                                         ratio=r, seed=s,
                                         crps_p=c.crps_p.mean(),
                                         crps_s=c.crps_s.mean(),
                                         precision_p=f["precision_p"],
                                         precision_s=f["precision_s"],
                                         recall_p=f["recall_p"],
                                         recall_s=f["recall_s"],
                                         f1_p=f["f1_p"], f1_s=f["f1_s"]))
    # 50k 0% 追加 error0_recheck 新种子系列 (与旧 error0 同组)
    recheck_root = os.path.join(EXT, "50k", "error0_recheck")
    for m in MODELS:
        for s in NEW_SEEDS:
            d = os.path.join(recheck_root, f"seed{s}", m)
            mj = os.path.join(d, "test_metrics.json")
            cj = os.path.join(d, "crps.csv")
            if not (os.path.exists(mj) and os.path.exists(cj)):
                missing.append(("50k", 0, f"recheck_seed{s}", s, m))
                continue
            f = json.load(open(mj))
            c = pd.read_csv(cj)
            rows.append(dict(scale="50k", model=m, level=0.0,
                             ratio="error0", seed=s,
                             crps_p=c.crps_p.mean(), crps_s=c.crps_s.mean(),
                             precision_p=f["precision_p"],
                             precision_s=f["precision_s"],
                             recall_p=f["recall_p"], recall_s=f["recall_s"],
                             f1_p=f["f1_p"], f1_s=f["f1_s"]))
    # 100k 0% 追加 error0_recheck 新种子系列 (与旧 error0 同组)
    recheck_root100 = os.path.join(EXT, "instance100k", "error0_recheck")
    for m in MODELS:
        for s in NEW_SEEDS:
            d = os.path.join(recheck_root100, f"seed{s}", m)
            mj = os.path.join(d, "test_metrics.json")
            cj = os.path.join(d, "crps.csv")
            if not (os.path.exists(mj) and os.path.exists(cj)):
                missing.append(("100k", 0, f"recheck_seed{s}", s, m))
                continue
            f = json.load(open(mj))
            c = pd.read_csv(cj)
            rows.append(dict(scale="100k", model=m, level=0.0,
                             ratio="error0", seed=s,
                             crps_p=c.crps_p.mean(), crps_s=c.crps_s.mean(),
                             precision_p=f["precision_p"],
                             precision_s=f["precision_s"],
                             recall_p=f["recall_p"], recall_s=f["recall_s"],
                             f1_p=f["f1_p"], f1_s=f["f1_s"]))
    df = pd.DataFrame(rows)
    df["col_p"] = df.f1_p < COL_TH
    df["col_s"] = df.f1_s < COL_TH
    # Dixon's Q 低值离群标记: 全部模型与相位, 组 = (model, scale, level, ratio)
    # error0 组 9 个 run, 带错组各 3 个; 仅剔除显著低值
    for ph in ["p", "s"]:
        for met in ["precision", "recall"]:
            df[f"flag_{ph}_{met}"] = False
    df["flag_crps_p"] = False
    df["flag_crps_s"] = False
    for m in MODELS:
        for scale in ["50k", "100k"]:
            sub_e = df[(df.model == m) & (df.scale == scale)]
            for (lv, ratio), g in sub_e.groupby(["level", "ratio"]):
                for ph in ["p", "s"]:
                    for met in ["precision", "recall"]:
                        col = f"{met}_{ph}"
                        km = dixon_low_mask(g[col].to_numpy())
                        df.loc[g.index[~km], f"flag_{ph}_{met}"] = True
                    kc = dixon_high_mask(g[f"crps_{ph}"].to_numpy())
                    df.loc[g.index[~kc], f"flag_crps_{ph}"] = True
    for m in MODELS:
        npp = int(df[(df.model == m)].flag_p_precision.sum())
        npr = int(df[(df.model == m)].flag_p_recall.sum())
        nsp = int(df[(df.model == m)].flag_s_precision.sum())
        nsr = int(df[(df.model == m)].flag_s_recall.sum())
        ncp = int(df[(df.model == m)].flag_crps_p.sum())
        ncs = int(df[(df.model == m)].flag_crps_s.sum())
        print(f"  Dixon Q low-outliers ({m}): P-prec {npp}, P-rec {npr}, "
              f"S-prec {nsp}, S-rec {nsr}; CRPS high: P {ncp}, S {ncs}")
    print(f"实取 {len(df)}, 缺 {len(missing)}, "
          f"P崩塌 {int(df.col_p.sum())}, S崩塌 {int(df.col_s.sum())} (th={COL_TH:g})")
    for x in missing:
        print("  缺:", x)
    return df


def mad_mask(vals, k=3.0):
    """返回布尔保留掩码: 下界 = max(med - k*MAD/0.6745, 0)。
    下界>0 时保留 >= 下界的点; 下界==0 时只保留 >0 的点 (=0 也不要)。"""
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return np.zeros(0, dtype=bool)
    med = np.median(vals)
    mad = np.median(np.abs(vals - med))
    thr = max(med - k * mad / 0.6745, 0.0)
    if thr > 0:
        return vals >= thr
    return vals > 0


def mad_keep(vals, k=3.0):
    """合并 MAD 下界剔除: 下界 = max(med - k*MAD/0.6745, 0)。"""
    vals = np.asarray(vals, dtype=float)
    return vals[mad_mask(vals, k)]


# Dixon's Q 检验临界值 (alpha=0.95, 单侧)
QCRIT = {3: 0.970, 4: 0.829, 5: 0.710, 6: 0.625, 7: 0.568,
         8: 0.608, 9: 0.564, 10: 0.530}


def dixon_low_mask(vals):
    """Dixon's Q 低值离群剔除, 返回布尔保留掩码。
    组内升序后仅检验最小值: Q = (x1-x0)/(xn-x0), Q>Qcrit(n) 则剔除 x0,
    迭代进行直到不显著或剩余 n<3; 高值离群一律不动。"""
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
                c = CSCALE[scale]
                off = -0.33 if scale == "50k" else 0.33
                # 剔除规则 (逐面板):
                #  EQT-S precision/recall: run 级 P 或 S 的 precision/recall
                #    任一为 0
                #  precision/recall 面板 (EQT-P, PhaseNet P/S): Dixon's Q
                #    低值离群, 各用对应指标 (组=同 level+ratio)
                #  crps 面板 (全部): Dixon's Q 高值离群, 用 crps 自己的值
                if metric == "crps":
                    sub["keep"] = ~sub[f"flag_crps_{ph}"]
                elif m == "eqt" and ph == "s":
                    sub["keep"] = ~((sub.precision_p == 0) | (sub.recall_p == 0)
                                    | (sub.precision_s == 0)
                                    | (sub.recall_s == 0))
                else:
                    sub["keep"] = ~sub[f"flag_{ph}_{metric}"]
                n_rm = int((~sub.keep).sum())
                if n_rm:
                    print(f"  remove {m} {ph} {scale}: {n_rm} runs "
                          f"(P or S precision/recall = 0)")
                # 散点: 保留点按规模着色, 被剔除点画灰
                for ratio, grp in sub.groupby("ratio"):
                    mk = RMARK.get(ratio, "o")
                    x = grp.level + off + rng.uniform(-0.12, 0.12, len(grp))
                    kb = grp.keep.to_numpy()
                    ax.scatter(x[kb], grp[k][kb], s=20, alpha=0.5, c=c,
                               marker=mk, zorder=4)
                    if (~kb).any():
                        ax.scatter(x[~kb], grp[k][~kb], s=20, alpha=0.55,
                                   c="0.55", marker=mk, zorder=3)
                # median / mean: 在 keep 掩码之后统计
                # (precision/recall: Dixon's Q 低值离群; crps: Dixon's Q
                #  高值离群; EQT-S precision/recall 另含 =0 规则)
                # 组 = 该误差比例下全部 run (error0 组为干净 run), 不区分配比
                med_src = sub[(sub.level > 0) & sub.keep]
                base_src = sub[(sub.level == 0) & sub.keep]
                xs = np.array(sorted(sub[sub.level > 0].level.unique()))
                gm = (med_src.groupby("level")[k].agg(["median", "mean"])
                      .reindex(xs))
                ys_med = gm["median"].to_numpy()
                ys_mean = gm["mean"].to_numpy()
                if len(base_src):
                    xs = np.insert(xs, 0, 0.0)
                    ys_med = np.insert(ys_med, 0, base_src[k].median())
                    ys_mean = np.insert(ys_mean, 0, base_src[k].mean())
                else:
                    xs = np.insert(xs, 0, 0.0)
                    ys_med = np.insert(ys_med, 0, np.nan)
                    ys_mean = np.insert(ys_mean, 0, np.nan)
                ax.plot(xs + off, ys_med, "-", c=c, lw=2.0, alpha=0.9, zorder=6)
                ax.plot(xs + off, ys_mean, "--", c=c, lw=1.6, alpha=0.9, zorder=6)
            ax.set_xticks(LEVELS)
            ax.tick_params(axis="x", rotation=60)
            ax.set_xlim(-1.2, 101.2)
            ax.grid(alpha=0.4)
            ax.set_title(f"{TITLES[m]} - {ph.upper()} ({metric})", fontsize=11.5)
            if i == 3:
                ax.set_xlabel("Error percentage (%)", labelpad=-6)
            ax.set_ylabel(ylab)
            if j > 0:
                ax.set_ylim(0, 1)
                ax.set_yticks(np.arange(0, 1.01, 0.2))
    scale_handles = [
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor=CSCALE["50k"], markersize=7, alpha=0.7,
               linestyle="none", label="50k training sets"),
        Line2D([0], [0], color=CSCALE["50k"], lw=2.0, label="50k median"),
        Line2D([0], [0], color=CSCALE["50k"], lw=1.6, ls="--", label="50k mean"),
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor=CSCALE["100k"], markersize=7, alpha=0.7,
               linestyle="none", label="100k training sets"),
        Line2D([0], [0], color=CSCALE["100k"], lw=2.0, label="100k median"),
        Line2D([0], [0], color=CSCALE["100k"], lw=1.6, ls="--",
               label="100k mean"),
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor="0.55", markersize=7, alpha=0.7,
               linestyle="none", label="anomalies"),
    ]
    ratio_handles = [Line2D([0], [0], marker=mk, color="0.35",
                            linestyle="none", markersize=8,
                            label=RLBL.get(r, r))
                     for r, mk in RMARK.items()]
    fig.subplots_adjust(left=0.06, right=0.995, top=0.965, bottom=0.14,
                        hspace=0.42, wspace=0.2)
    fig.legend(ratio_handles, [h.get_label() for h in ratio_handles],
               loc="lower center", ncol=5, fontsize=10.5, frameon=False,
               bbox_to_anchor=(0.5, 0.006))
    fig.legend(scale_handles, [h.get_label() for h in scale_handles],
               loc="lower center", ncol=7, fontsize=10.5, frameon=False,
               bbox_to_anchor=(0.5, 0.05))
    outs = [os.path.join(INJ, "perf_by_error_merged.png"),
            os.path.join(INJ, "perf_by_error_merged.tif"),
            os.path.join(EXT, "perf_by_error_merged.png"),
            os.path.join(EXT, "perf_by_error_merged.tif")]
    fig.savefig(outs[0], dpi=300)
    fig.savefig(outs[1], dpi=300)
    plt.close(fig)
    for p in outs[2:]:
        shutil.copy(outs[0] if p.endswith(".png") else outs[1], p)
    print("saved:", *outs, sep="\n  ")


if __name__ == "__main__":
    main()
