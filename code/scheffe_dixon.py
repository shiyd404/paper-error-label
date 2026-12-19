# -*- coding: utf-8 -*-
"""剔除 Dixon's Q 异常后的一阶 Scheffe 回归 (与 perf_by_error_merged 图同口径)。
因变量: recall_p / recall_s; 自变量: clean + 4 错误类型比例 (和为 1)。
剔除规则 (逐面板): precision/recall 用 Dixon 低值离群 (95%, 组 = 同
model+scale+level+ratio, error0 组 9 个, 带错组 3 个);
EQT-S 另剔除 P 或 S precision/recall = 0 的 run; PhaseNet 仅 Dixon。
分组回归: scale x model x phase, 报 n / r2 / adj_r2 / 5 个系数。"""
import json, os
import numpy as np
import pandas as pd

EXT = "/media/eczx/Elements/dataset_quality/instance_prep/inject_train"
CFG = [("50k", os.path.join(EXT, "50k_reinj"), os.path.join(EXT, "50k")),
       ("100k", os.path.join(EXT, "instance100k_reinj"),
        os.path.join(EXT, "instance100k"))]
LEVELS = ["2.5", "5", "7.5", "10", "15", "20", "30", "40", "50", "60",
          "70", "80", "90", "100"]
RW = {"6-1-1-1": (6/9, 1/9, 1/9, 1/9), "1-6-1-1": (1/9, 6/9, 1/9, 1/9),
      "1-1-6-1": (1/9, 1/9, 6/9, 1/9), "1-1-1-6": (1/9, 1/9, 1/9, 6/9),
      "1-1-1-1": (0.25, 0.25, 0.25, 0.25)}
COMP = ["clean", "unlabeled_eq", "eq_in_noise", "false_eq", "inaccurate_timing"]
SEEDS = [1234, 42, 0]
NEW_SEEDS = [5252, 5373, 1763, 470, 9256, 9870]
QCRIT = {3: 0.970, 4: 0.829, 5: 0.710, 6: 0.625, 7: 0.568,
         8: 0.608, 9: 0.564, 10: 0.530}


def dixon_low_mask(vals):
    vals = np.asarray(vals, dtype=float)
    keep = np.ones(len(vals), dtype=bool)
    while keep.sum() >= 3:
        v = vals[keep]
        order = np.argsort(v)
        x = v[order]
        rng = x[-1] - x[0]
        q = (x[1] - x[0]) / rng if rng > 0 else 0.0
        if q > QCRIT.get(len(x), QCRIT[10]):
            keep[np.where(keep)[0][order[0]]] = False
        else:
            break
    return keep


def load():
    rows = []
    for scale, tree, old in CFG:
        for m in ["eqt", "phasenet"]:
            for s in SEEDS:  # 旧 error0 (3 种子)
                mj = os.path.join(old, "error0", f"seed{s}", m,
                                  "test_metrics.json")
                if os.path.exists(mj):
                    f = json.load(open(mj))
                    rows.append(dict(scale=scale, model=m, seed=s,
                                     ratio="error0", err=0.0,
                                     recall_p=f["recall_p"],
                                     recall_s=f["recall_s"]))
            for s in NEW_SEEDS:  # error0_recheck 新种子 (两尺度)
                mj = os.path.join(old, "error0_recheck", f"seed{s}", m,
                                  "test_metrics.json")
                if os.path.exists(mj):
                    f = json.load(open(mj))
                    rows.append(dict(scale=scale, model=m, seed=s,
                                     ratio="error0", err=0.0,
                                     recall_p=f["recall_p"],
                                     recall_s=f["recall_s"]))
            for r in RW:
                for lv in LEVELS:
                    e = float(lv) / 100.0
                    for s in SEEDS:
                        mj = os.path.join(tree, r, f"seed{s}", f"{m}_{lv}p",
                                          "test_metrics.json")
                        if not os.path.exists(mj):
                            continue
                        f = json.load(open(mj))
                        rows.append(dict(scale=scale, model=m, seed=s,
                                         ratio=r, err=e,
                                         recall_p=f["recall_p"],
                                         recall_s=f["recall_s"],
                                         precision_p=f["precision_p"],
                                         precision_s=f["precision_s"]))
    df = pd.DataFrame(rows)
    for j, c in enumerate(COMP[1:]):
        df[c] = df.err * df.ratio.map(lambda r: RW.get(r, (0, 0, 0, 0))[j])
    df["clean"] = 1.0 - df.err
    # Dixon 低值离群标记: 组 = (model, scale, err, ratio)
    for ph in ["p", "s"]:
        df[f"flag_{ph}"] = False
    for m in ["eqt", "phasenet"]:
        for scale, _, _ in CFG:
            sub = df[(df.model == m) & (df.scale == scale)]
            for (e, r), g in sub.groupby(["err", "ratio"]):
                for ph in ["p", "s"]:
                    km = dixon_low_mask(g[f"recall_{ph}"].to_numpy())
                    df.loc[g.index[~km], f"flag_{ph}"] = True
    return df


def keep_mask(df, m, ph):
    """剔除掩码: recall_{ph} 的 Dixon 异常或 recall_{ph}=0。"""
    return ~(df[f"flag_{ph}"] | (df[f"recall_{ph}"] == 0))


def fit(g, ph):
    y = g[f"recall_{ph}"].values
    X = np.column_stack([np.ones(len(g)), g[COMP[1:]].values])
    n, p = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yh = X @ beta
    sse = float(((y - yh) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - sse / sst
    adj = 1 - (sse / (n - p)) / (sst / (n - 1))
    return dict(n=n, r2=r2, adj_r2=adj,
                **{f"b_{c}": (beta[0] if i == 0 else beta[0] + beta[i])
                   for i, c in enumerate(COMP)})


def main():
    df = load()
    print(f"total {len(df)}; Dixon flags: P {int(df.flag_p.sum())}, "
          f"S {int(df.flag_s.sum())}")
    pd.set_option("display.width", 250, "display.float_format",
                  lambda v: f"{v:.4f}")
    res = []
    for scale in ["50k", "100k"]:
        for m in ["eqt", "phasenet"]:
            for ph in ["p", "s"]:
                g = df[(df.scale == scale) & (df.model == m)].copy()
                km = keep_mask(g, m, ph)
                full = fit(g, ph)
                out = fit(g[km], ph)
                out.update(scale=scale, model=m.upper(), phase=ph.upper(),
                           removed=int((~km).sum()), r2_full=full["r2"],
                           adj_full=full["adj_r2"])
                res.append(out)
    cols = (["scale", "model", "phase", "n", "removed", "r2_full", "r2",
             "delta_r2", "adj_full", "adj_r2"] + [f"b_{c}" for c in COMP])
    r = pd.DataFrame(res)
    r["delta_r2"] = r.r2 - r.r2_full
    r = r[cols]
    print(r.to_string(index=False))
    r.to_csv(os.path.join(EXT, "scheffe_dixon_recall.csv"), index=False)
    print("saved:", os.path.join(EXT, "scheffe_dixon_recall.csv"))


if __name__ == "__main__":
    main()
