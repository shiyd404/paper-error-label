#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CRPS 评估: 模型 P/S 概率曲线(累积成分布) vs 软标签累积分布, 曲线面积差。

口径与 evaluate_test 完全一致: test.csv/test.hdf5 全 12000 采样点, ZNE 流,
model.annotate 逐条推理。软标签: P/S 处 sigma=30 采样点高斯。
CRPS = Σ(F_pred − F_obs)² · Δt (Δt=0.01s), F 为各自归一化累积曲线。
范围: 1-1-1-1 配比 × {eqt, phasenet} × 6 误差水平 × seed42 (12 run)。
并行: 波形按 bucket 排序预读 (bucket 整读缓存); GPU 逐条 annotate。
"""
import json
import os
import sys
import time
from collections import OrderedDict

import h5py
import numpy as np
import pandas as pd
from obspy import Stream, Trace

PREP = "/home/eczx/syd_projects/instance_prep"
EXT = "/media/eczx/Elements/dataset_quality/instance_prep/inject_train"
TEST_DIR = os.path.join(PREP, "test")
OUT_CSV = os.path.join(PREP, "inject_train", "crps_summary.csv")
LOG = os.path.join(PREP, "inject_train", "crps_eval.log")

sys.path.insert(0, PREP)
sys.argv = ["instance_train.py"]
import instance_train as it          # noqa: E402

FS = 100.0
SIGMA = 30.0
SEED = "seed42"
RATIO = "1-1-1-1"
RATIOS = ["1-1-1-1", "1-1-1-6", "1-1-6-1", "1-6-1-1", "6-1-1-1"]
SEEDS = ["seed0", "seed42", "seed1234"]
LEVELS = [2.5, 5, 7.5, 10, 15, 20]
MODELS = ["eqt", "phasenet"]
DT = 1.0 / FS
NPTS = 12000


def all_runs():
    """全部 run: error0 + error1(1%) + 5 配比 × 6 水平 × 3 seed × 2 模型。"""
    out = []
    for seed in SEEDS:
        for m in MODELS:
            out.append((None, seed, m, 0.0))
    for ratio in RATIOS:
        for seed in SEEDS:
            for m in MODELS:
                out.append((ratio, seed, m, 1.0))
        for lv in LEVELS:
            for seed in SEEDS:
                for m in MODELS:
                    out.append((ratio, seed, m, lv))
    return out


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def gauss_cdf(n, center, sigma=SIGMA):
    x = np.arange(n, dtype=np.float64)
    g = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    s = g.sum()
    return np.cumsum(g) / s if s > 0 else np.zeros(n)


def prob_cdf(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 0, None)
    s = p.sum()
    return np.cumsum(p) / s if s > 0 else np.zeros(len(p))


def crps(f_pred, f_obs):
    return float(np.sum((f_pred - f_obs) ** 2) * DT)


def annotate_probs(model, st):
    """返回 (P 概率数组, S 概率数组), 与输入等长 (100 Hz)。"""
    out = model.annotate(st)
    pp = ps = None
    for tr in out:
        ch = tr.stats.channel
        if ch.endswith("_P") or ch.endswith("prob_P"):
            pp = tr.data
        elif ch.endswith("_S") or ch.endswith("prob_S"):
            ps = tr.data
    if pp is None or ps is None:
        raise RuntimeError(f"annotate 输出缺少概率道: {[t.stats.channel for t in out]}")
    # blinding 边缘裁剪 (eqt -100/侧, phasenet -200/侧) -> 对称补零回 12000
    def pad(a):
        if len(a) >= NPTS:
            return np.asarray(a[:NPTS], dtype=np.float64)
        miss = NPTS - len(a)
        left = miss // 2
        return np.pad(np.asarray(a, dtype=np.float64), (left, miss - left))
    return pad(pp), pad(ps)


def eval_run(model, meta, f, chunk=500, batch_size=512):
    """chunk 级 annotate: 每次处理 chunk 条波形 (station 唯一编号), GPU 批推理。"""
    names = meta["trace_name"].astype(str).tolist()
    p_true = meta["trace_P_arrival_sample"].astype(float).values
    s_true = meta["trace_S_arrival_sample"].astype(float).values
    order = np.argsort([n.split("$")[0] for n in names])
    cache = OrderedDict()
    recs = {}
    t0 = time.time()
    for c0 in range(0, len(order), chunk):
        idx = order[c0:c0 + chunk]
        st_all = Stream()
        for k, i in enumerate(idx):
            tn = names[i]
            b = tn.split("$")[0]
            if b not in cache:
                if len(cache) >= 4:
                    cache.popitem(last=False)
                cache[b] = f[f"data/{b}"]
            x = np.asarray(cache[b][int(tn.split("$")[1].split(",")[0])],
                           dtype=np.float32)
            for c, comp in enumerate(["Z", "N", "E"]):
                st_all += Trace(data=x[c],
                                header={"delta": DT, "station": f"W{k:05d}",
                                        "channel": comp})
        out = model.annotate(st_all, batch_size=batch_size)
        probs = {}
        for tr in out:
            ch = tr.stats.channel
            if ch.endswith("_P") or ch.endswith("_S"):
                probs.setdefault(tr.stats.station, {})[
                    "P" if ch.endswith("_P") else "S"] = np.asarray(tr.data)
        for k, i in enumerate(idx):
            d = probs.get(f"W{k:05d}", {})
            pp, ps = d.get("P"), d.get("S")
            if pp is None or ps is None:
                recs[i] = (names[i], np.nan, np.nan)
                continue
            def pad(a):
                a = np.clip(np.asarray(a, dtype=np.float64), 0, None)
                if len(a) >= NPTS:
                    return a[:NPTS]
                miss = NPTS - len(a)
                left = miss // 2
                return np.pad(a, (left, miss - left))
            cp = crps(prob_cdf(pad(pp)), gauss_cdf(NPTS, p_true[i]))
            cs = crps(prob_cdf(pad(ps)), gauss_cdf(NPTS, s_true[i]))
            recs[i] = (names[i], cp, cs)
        done = min(c0 + chunk, len(order))
        el = time.time() - t0
        log(f"    {done}/{len(order)} 已用 {el/60:.1f}min "
            f"速率 {done/el:.1f}/s")
    df = pd.DataFrame([recs[i] for i in range(len(names))],
                      columns=["trace_name", "crps_p", "crps_s"])
    return df


def main():
    meta = pd.read_csv(os.path.join(TEST_DIR, "test.csv"), low_memory=False)
    meta = meta.dropna(subset=["trace_P_arrival_sample",
                               "trace_S_arrival_sample"])
    log(f"测试集 {len(meta)} 条")
    f = h5py.File(os.path.join(TEST_DIR, "test.hdf5"), "r")
    import torch
    summary = []
    done = set()
    if os.path.exists(OUT_CSV):
        old = pd.read_csv(OUT_CSV)
        # 兼容旧版(无 ratio/seed 列, 均为 1-1-1-1/seed42)
        if "ratio" not in old.columns:
            old["ratio"] = RATIO
            old["seed"] = SEED
        # 统一为 dict 行, 防止 namedtuple 位置错位
        summary = [{k: (v if not (isinstance(v, float) and np.isnan(v)) else None)
                    for k, v in r.items()} for r in
                   old[["ratio", "seed", "model", "level", "n", "crps_p",
                        "crps_p_se", "crps_s", "crps_s_se"]].to_dict("records")]
        done = {(str(s["ratio"]), str(s["seed"]), s["model"], float(s["level"]))
                for s in summary}
    todo = [r for r in all_runs()
            if (r[0] or RATIO, r[1], r[2], r[3]) not in done]
    log(f"已完成 {len(done)}, 待推理 {len(todo)}")
    for k, (ratio, seed, m, lv) in enumerate(todo):
        rname = ratio or "error0"
        if lv == 0.0:
            run_dir = os.path.join(EXT, "error0", seed, m)
            ckpt = os.path.join(run_dir, f"{m}_0p_"
                                + str(json.load(open(os.path.join(
                                    run_dir, "test_metrics.json")))["best_epoch"])
                                + ".pt")
            tag = f"{m}_0p"
        else:
            base = EXT
            run_dir = os.path.join(base, ratio, seed, f"{m}_{lv:g}p")
            mj = os.path.join(run_dir, "test_metrics.json")
            if not os.path.exists(mj):
                log(f"  跳过(缺 test_metrics.json): {run_dir}")
                continue
            prev = json.load(open(mj))
            ckpt = os.path.join(run_dir, f"{m}_{lv:g}p_{prev['best_epoch']}.pt")
            tag = f"{m}_{lv:g}p"
        if not os.path.exists(ckpt):
            log(f"  跳过(缺 ckpt): {ckpt}")
            continue
        it.MODEL_TYPE = m
        model = it.get_model().to("cuda")
        model.load_state_dict(torch.load(ckpt, map_location="cuda",
                                         weights_only=False))
        model.eval()
        t0 = time.time()
        df = eval_run(model, meta, f)
        per = os.path.join(PREP, "inject_train",
                           f"crps_{rname}_{tag}_{seed}.csv")
        df.to_csv(per, index=False)
        cp, cs = df["crps_p"].mean(), df["crps_s"].mean()
        sep, ses = (df["crps_p"].std() / np.sqrt(len(df)),
                    df["crps_s"].std() / np.sqrt(len(df)))
        rname = ratio or "error0"
        log(f"  [{k+1}/{len(todo)}] {rname}/{seed}/{tag}: "
            f"CRPS_P={cp:.4f}±{sep:.4f} CRPS_S={cs:.4f}±{ses:.4f} "
            f"({time.time()-t0:.0f}s)")
        summary.append(dict(ratio=rname, seed=seed, model=m, level=lv,
                            n=len(df), crps_p=cp, crps_p_se=sep,
                            crps_s=cs, crps_s_se=ses))
        pd.DataFrame(summary).to_csv(OUT_CSV, index=False)
        del model
        torch.cuda.empty_cache()
    f.close()
    log("全部结束")


if __name__ == "__main__":
    main()
