# -*- coding: utf-8 -*-
"""instance_error_inject: 按错误比例生成 instance 训练数据 (离线 npy)

流程 (参考 instance_eqt/make_data_offline.py):
  1. 从 instance_prep/train 读取 40k 波形, 经 seisbench generator
     (windowContainPS -> RandomWindow -> ChangeDtype -> 独立高斯软标签(sigma=30,
     同 instance_train.LabelDataset: P/S 各自独立高斯, N=clip(1-yp-ys,0,1)))
     生成概率标签训练数据; EQT 窗口 6000/标签[N,P,S], PhaseNet 窗口 3001/标签[P,S,N]
  2. seed shuffle 后前 x% 保持干净, 剩余按 ratio (unlabeled:eq_in_noise:false_eq:inaccurate_timing)
     注入四类错误:
     - unlabeled_eq : 替换为 instance_prep/unlabled{60|30}.hdf5/csv 的样本,
       窗口保证任意 3 个及以上到时 (标注 P/S + 两 original 模型预测到时) 落入,
       窗口位置随机 (到时位置不固定)
     - eq_in_noise  : 标签 N=1, P=0, S=0, 波形不变
     - false_eq     : 波形替换为 instance/noise 数据 (排除 labelerrors
       noise_reports/instance_noise_report.csv 中的样本), 标签不变
     - inaccurate_timing : 按 snr 公式 sigmap/sigmas 采样 P/S 偏移,
       超过容差 (|dP|>0.2s, |dS|>0.5s) 才接受, 重采样直至满足

用法:
  python instance_error_inject.py infer          # 给 unlabled30/60.csv 补预测到时列
  python instance_error_inject.py gen eqt        # 生成 EQT 数据
  python instance_error_inject.py gen phasenet   # 生成 PhaseNet 数据
"""
import os, sys, time
import copy
import numpy as np
import pandas as pd
import torch
import h5py

import seisbench.data as sbd
import seisbench.generate as sbg

# ---------------------------------------------------------------------
# 路径配置
# ---------------------------------------------------------------------
INSTANCE_PREP = "/home/eczx/syd_projects/instance_prep"
TRAIN_DIR = os.path.join(
    INSTANCE_PREP, "train_aug" if os.environ.get("TRAIN_AUGMENT") == "1"
    else "train")
SB_DIR = os.path.join(INSTANCE_PREP, "_sb")            # WaveformDataset 符号链接目录
NOISE_DIR = "/media/eczx/Elements/测震数据/instance/noise"
NOISE_REPORT = ("/media/eczx/Elements/dataset_quality/labelerrors-main/"
                "labelerrors-main/noise_reports/instance_noise_report.csv")
OUT_ROOT = os.path.join(INSTANCE_PREP, "preprocessed_inject")

SAMPLING_RATE = 100.0
SIGMA = 30                      # 高斯软标签 (采样点)
ARRIVAL_COLS = ["trace_P_arrival_sample", "trace_S_arrival_sample",
                "p_pn", "s_pn", "p_eqt", "s_eqt"]


def _sb_link(name, hdf5, csv):
    """建立 WaveformDataset 可识别的符号链接目录 (waveforms.hdf5 + metadata.csv)
    竞态安全: 并行进程可能同时通过存在性检查, FileExistsError 视为已建好"""
    d = os.path.join(SB_DIR, name)
    os.makedirs(d, exist_ok=True)
    for link, target in [("waveforms.hdf5", hdf5), ("metadata.csv", csv)]:
        p = os.path.join(d, link)
        if not os.path.exists(p):
            try:
                os.symlink(target, p)
            except FileExistsError:
                pass
    return d


# ---------------------------------------------------------------------
# 1. 窗口/扰动函数 (作为 generator augmentations, 逻辑同 make_data_offline)
# ---------------------------------------------------------------------
def window_contain_ps(sample, window_length):
    """随机窗口包含 P/S, 到时在窗口内位置随机 (同 windowContainPS)"""
    x_data, y_label = sample["X"]
    p, s = int(y_label["trace_P_arrival_sample"]), int(y_label["trace_S_arrival_sample"])
    gap = s - p
    max_before_p = max(int(window_length - gap), 0)
    before_p = np.random.randint(0, max_before_p + 1)
    start = p - before_p
    end = start + window_length
    total = x_data.shape[-1]
    if start < 0:
        start, end = 0, window_length
    if end > total:
        end = total
        start = total - window_length
    sample["X"] = (x_data[:, start:end], y_label)
    y_label["trace_P_arrival_sample"] = p - start
    y_label["trace_S_arrival_sample"] = s - start
    return sample


def window_contain_mps(sample, window_length, arr_cols=ARRIVAL_COLS):
    """multiplet 窗口: 保证 >=3 个到时落入且标注 P/S 必在窗口内, 位置随机
    (预测到时仅在与各自标注锚点相距 < window/2 时才参与定位, 排除远离谱群)"""
    x_data, y_label = sample["X"]
    p0 = float(y_label["trace_P_arrival_sample"])
    s0 = float(y_label["trace_S_arrival_sample"])
    cands = [v for v in (p0, s0) if not np.isnan(v)]
    for c, anchor in [("p_pn", p0), ("s_pn", s0), ("p_eqt", p0), ("s_eqt", s0)]:
        if c in y_label:
            v = float(y_label[c])
            if not np.isnan(v) and abs(v - anchor) < window_length / 2:
                cands.append(v)
    total = x_data.shape[-1]
    if len(cands) >= 2:
        lo, hi = min(cands), max(cands)
    else:  # 防御
        p, s = int(np.nan_to_num(p0)), int(np.nan_to_num(s0))
        lo, hi = min(p, s), max(p, s)
    if hi - lo > window_length:  # 防御: 取跨度最小的连续 3 个到时
        arrs_s = sorted(cands)
        spans = [(arrs_s[i + 2] - arrs_s[i], arrs_s[i], arrs_s[i + 2])
                 for i in range(len(arrs_s) - 2)]
        spans.sort()
        _, lo, hi = spans[0]
    hi_start = int(min(max(hi - window_length, 0), total - window_length))
    lo_start = int(max(min(lo, total - window_length), 0))
    start = np.random.randint(min(hi_start, lo_start), max(hi_start, lo_start) + 1) \
        if hi_start != lo_start else hi_start
    end = start + window_length
    sample["X"] = (x_data[:, start:end], y_label)
    y_label["trace_P_arrival_sample"] = float(y_label["trace_P_arrival_sample"]) - start
    y_label["trace_S_arrival_sample"] = float(y_label["trace_S_arrival_sample"]) - start
    return sample


def sigmap_sigmas(snr):
    """make_data_offline.py 中的两个 SNR 采样公式 (返回秒)"""
    sigmap = np.where(snr <= 100, -0.1967 * np.log10(snr) + 0.4632, 0.072)
    sigmas = np.where(snr <= 100, -0.2204 * np.log10(snr) + 0.5652, 0.1244)
    return float(sigmap), float(sigmas)


def perturb_wrapper(window_length):
    """inaccurate_timing: 扰动 P/S 标注 (须超容差 p0.2s/s0.5s), 再切窗。
    向量化批量重采样 (每次 2 万组, 上限 500 批 = 1000 万组);
    仍未满足则标注原样输出并记录到 inaccurate_fallback.log ——
    旧实现 200 次失败后静默保留原标注 (高 SNR 段约 13% 假注入)。"""
    def _fn(sample):
        x_data, y_label = sample["X"]
        dbg = os.environ.get("INJECT_DEBUG_LOG")
        snr = np.nanmean([float(y_label.get(c, np.nan))
                          for c in ("trace_Z_snr_db", "trace_N_snr_db",
                                    "trace_E_snr_db")])
        if not np.isfinite(snr) or snr <= 0:
            snr = 10.0
        sp, ss = sigmap_sigmas(snr)
        p = float(y_label["trace_P_arrival_sample"])
        s = float(y_label["trace_S_arrival_sample"])
        total = x_data.shape[-1]
        applied = None
        B = 20000
        for _ in range(500):          # 上限 500 x 20000 = 1000 万组
            dp = np.rint(np.random.normal(0, sp, B)
                         * SAMPLING_RATE).astype(np.int64)
            ds = np.rint(np.random.normal(0, ss, B)
                         * SAMPLING_RATE).astype(np.int64)
            pn_, sn_ = p + dp, s + ds
            ok = (np.abs(dp) > 20) & (np.abs(ds) > 50) \
                & (pn_ >= 0) & (pn_ < total) \
                & (sn_ >= 0) & (sn_ < total) & (pn_ < sn_)
            if ok.any():
                j = int(np.argmax(ok))
                applied = (int(dp[j]), int(ds[j]))
                y_label["trace_P_arrival_sample"] = float(pn_[j])
                y_label["trace_S_arrival_sample"] = float(sn_[j])
                break
        if applied is None:
            # 1000 万组仍未满足容差: 标注原样输出, 但逐条记录备查
            with open(os.path.join(INSTANCE_PREP,
                                   "inaccurate_fallback.log"), "a") as _f:
                _f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} "
                         f"snr={snr:.2f} p={p:.1f} s={s:.1f} total={total} "
                         f"sp={sp:.4f} ss={ss:.4f} UNPERTURBED\n")
        out = window_contain_ps(sample, window_length)
        if dbg:
            yl = out["X"][1]
            adp, ads = applied if applied else (0, 0)
            with open(dbg, "a") as _f:
                _f.write(f"{snr:.3f} {adp} {ads} {p:.1f} {s:.1f} "
                         f"{yl['trace_P_arrival_sample']:.1f} "
                         f"{yl['trace_S_arrival_sample']:.1f}\n")
        return out
    return _fn


# ---------------------------------------------------------------------
# 2. generator 构建
# ---------------------------------------------------------------------
def independent_gauss_labeller(model_labels):
    """高斯软标签 (sigma=SIGMA): P/S 各自以标注到时为中心独立作高斯,
    N = clip(1 - yp - ys, 0, 1)。与 instance_train.LabelDataset 完全一致
    (不使用 seisbench ProbabilisticLabeller 的跨通道归一化, 否则 P/S 近距
    时峰值会被互相推开)。model_labels: eqt [N,P,S] / phasenet [P,S,N]。"""
    ip, isn = model_labels.index("P"), model_labels.index("S")
    inn = model_labels.index("N")

    def _fn(sample):
        x_data, y_label = sample["X"]
        T = x_data.shape[-1]
        t = np.arange(T, dtype=np.float32)
        yp = np.exp(-0.5 * ((t - float(y_label["trace_P_arrival_sample"]))
                            / SIGMA) ** 2)
        ys = np.exp(-0.5 * ((t - float(y_label["trace_S_arrival_sample"]))
                            / SIGMA) ** 2)
        yn = np.clip(1.0 - yp - ys, 0.0, 1.0)
        y = np.zeros((len(model_labels), T), dtype=np.float32)
        y[ip], y[isn], y[inn] = yp, ys, yn
        sample["y"] = (y, copy.deepcopy(y_label))
        return sample
    return _fn


def build_generators(model_type, seed=42):
    """返回 (gen_clean, gen_inaccurate, gen_unlabled, cfg)"""
    cfg = {
        "eqt": dict(window=6000, labels=["N", "P", "S"], unlabled="unlabled60"),
        "phasenet": dict(window=3001, labels=["P", "S", "N"], unlabled="unlabled30"),
    }[model_type]

    _aug = os.environ.get("TRAIN_AUGMENT") == "1"
    train_sb = _sb_link("train_aug" if _aug else "train",
                        f"{TRAIN_DIR}/train.hdf5", f"{TRAIN_DIR}/train.csv")
    train_ds = sbd.WaveformDataset(train_sb, sampling_rate=100)
    W = cfg["window"]

    def make_gen(inaccurate=False):
        g = sbg.GenericGenerator(train_ds)
        fns = [perturb_wrapper(W)] if inaccurate else \
              [lambda s: window_contain_ps(s, W)]
        g.add_augmentations(fns + [
            sbg.RandomWindow(windowlen=W, strategy="pad"),
            sbg.ChangeDtype(np.float32),
            independent_gauss_labeller(cfg["labels"]),
            sbg.ChangeDtype(np.float32, key="y"),
        ])
        return g

    unlabled = cfg["unlabled"]
    ul_sb = _sb_link(unlabled,
                     f"{INSTANCE_PREP}/{unlabled}.hdf5",
                     f"{INSTANCE_PREP}/{unlabled}.csv")
    ul_ds = sbd.WaveformDataset(ul_sb, sampling_rate=100)
    gen_unlabled = sbg.GenericGenerator(ul_ds)
    gen_unlabled.add_augmentations([
        lambda s: window_contain_mps(s, W),
        sbg.RandomWindow(windowlen=W, strategy="pad"),
        sbg.ChangeDtype(np.float32),
        independent_gauss_labeller(cfg["labels"]),
        sbg.ChangeDtype(np.float32, key="y"),
    ])
    # 标注 P/S 齐全的样本索引 (排除 NaN 行)
    m = ul_ds.metadata
    gen_unlabled.ul_valid = np.where(
        m[["trace_P_arrival_sample", "trace_S_arrival_sample"]].notna().all(axis=1))[0]
    return make_gen(False), make_gen(True), gen_unlabled, cfg


# ---------------------------------------------------------------------
# 3. 给 unlabled30/60.csv 补充模型预测到时列
# ---------------------------------------------------------------------
def infer_unlabled_picks(thresh=0.4, force=False):
    from obspy import Stream, Trace
    import seisbench.models as sbm
    pn = sbm.PhaseNet.from_pretrained("original")
    eqt = sbm.EQTransformer.from_pretrained("original")
    for m in (pn, eqt):
        m.cuda(); m.eval()

    for tag in ["unlabled30", "unlabled60"]:
        csv_path = f"{INSTANCE_PREP}/{tag}.csv"
        df = pd.read_csv(csv_path, low_memory=False)
        if not force and all(c in df.columns for c in ["p_pn", "s_pn", "p_eqt", "s_eqt"]):
            print(f"{tag}: 预测到时列已存在, 跳过", flush=True)
            continue
        f = h5py.File(f"{INSTANCE_PREP}/{tag}.hdf5", "r")
        res = {c: np.full(len(df), np.nan) for c in ["p_pn", "s_pn", "p_eqt", "s_eqt"]}
        t0 = time.time()

        def nearest(pk_list, target):
            """取与标注到时最近的拾取, 无则 NaN"""
            if not pk_list:
                return np.nan
            arr = np.asarray(pk_list)
            return arr[np.argmin(np.abs(arr - target))]

        with torch.no_grad():
            for i, tn in enumerate(df["trace_name"].astype(str)):
                b = tn.split("$")[0]
                j = int(tn.split("$")[1].split(",")[0])
                x = f[f"data/{b}"][j].astype(np.float32)
                st = Stream([Trace(data=x[c], header={"delta": 1 / SAMPLING_RATE,
                                                      "station": "STA", "channel": comp})
                             for c, comp in enumerate(["Z", "N", "E"])])
                start = st[0].stats.starttime
                p_t, s_t = df["trace_P_arrival_sample"].iloc[i], df["trace_S_arrival_sample"].iloc[i]
                picks = pn.classify(st, P_threshold=thresh, S_threshold=thresh)
                p_list = [(pk.peak_time - start) * SAMPLING_RATE
                          for pk in picks.picks if pk.phase == "P"]
                s_list = [(pk.peak_time - start) * SAMPLING_RATE
                          for pk in picks.picks if pk.phase == "S"]
                res["p_pn"][i] = nearest(p_list, p_t)
                res["s_pn"][i] = nearest(s_list, s_t)
                picks = eqt.classify(st, P_threshold=thresh, S_threshold=thresh)
                p_list = [(pk.peak_time - start) * SAMPLING_RATE
                          for pk in picks.picks if pk.phase == "P"]
                s_list = [(pk.peak_time - start) * SAMPLING_RATE
                          for pk in picks.picks if pk.phase == "S"]
                res["p_eqt"][i] = nearest(p_list, p_t)
                res["s_eqt"][i] = nearest(s_list, s_t)
                if (i + 1) % 500 == 0:
                    print(f"{tag}: {i+1}/{len(df)}, {time.time()-t0:.0f}s", flush=True)
        f.close()
        for c, v in res.items():
            df[c] = v
        df.to_csv(csv_path, index=False)
        n_ok = int((~np.isnan(df["p_pn"]) & ~np.isnan(df["s_pn"])).sum())
        print(f"{tag}: 预测到时已写入 ({n_ok}/{len(df)} 有 P&S 预测)", flush=True)


# ---------------------------------------------------------------------
# 4. 主函数
# ---------------------------------------------------------------------
def instance_error_inject(model_type="eqt", seed=42, x=90, ratio=(6, 1, 1, 1),
                          out_dir=None, limit=None):
    """生成带错误注入的训练数据 (离线 npy, 只输出注入错误的非干净样本)

    参数:
        model_type : "eqt" (窗口6000, 标签[N,P,S]) | "phasenet" (窗口3001, 标签[P,S,N])
        seed       : 随机种子 (决定 shuffle 与错误分配)
        x          : 前 x% 样本保持干净 (不输出), 只输出剩余 (100-x)% 的注入样本
        ratio      : (unlabeled_eq, eq_in_noise, false_eq, inaccurate_timing)
        out_dir    : 输出目录, 默认 {OUT_ROOT}/{model_type}_{100-x}p
        limit      : 只生成前 limit 个注入样本 (调试用)
    返回:
        dict(x_path, y_path, meta_path)
    """
    assert model_type in ("eqt", "phasenet")
    for tag in ["unlabled30", "unlabled60"]:
        df = pd.read_csv(f"{INSTANCE_PREP}/{tag}.csv", low_memory=False, nrows=1)
        assert all(c in df.columns for c in ["p_pn", "s_pn", "p_eqt", "s_eqt"]), \
            f"{tag}.csv 缺少预测到时列, 请先运行: python instance_error_inject.py infer"

    gen_clean, gen_inaccurate, gen_unlabled, cfg = build_generators(model_type, seed)
    W = cfg["window"]
    labels = cfg["labels"]
    i_n = labels.index("N")

    # ---- 噪声池 (false_eq), 排除 noise_report ----
    noise_meta = pd.read_csv(f"{NOISE_DIR}/metadata.csv", low_memory=False)
    report = pd.read_csv(NOISE_REPORT, low_memory=False)
    exclude = set(report["trace_name"].astype(str))
    noise_names = [t for t in noise_meta["trace_name"].astype(str) if t not in exclude]
    assert len(noise_names) > 0
    noise_f = h5py.File(f"{NOISE_DIR}/waveforms.hdf5", "r")

    def read_noise(rng):
        tn = noise_names[rng.integers(0, len(noise_names))]
        b = tn.split("$")[0]
        j = int(tn.split("$")[1].split(",")[0])
        x = noise_f[f"data/{b}"][j].astype(np.float32)
        if x.shape[-1] >= W:
            s0 = rng.integers(0, x.shape[-1] - W + 1)
            return x[:, s0:s0 + W].copy()
        out = np.zeros((3, W), dtype=np.float32)
        out[:, :x.shape[-1]] = x
        return out

    # ---- 样本分配: seed shuffle, 前 x% 干净 (不输出), 其余按 ratio 注入 ----
    n_ds = len(gen_clean)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_ds)
    n_clean = int(round(n_ds * x / 100))
    pool = order[n_clean:]
    r = np.asarray(ratio, dtype=float)
    r = r / r.sum()
    counts = np.floor(len(pool) * r).astype(int)
    counts[np.argmax(r)] += len(pool) - counts.sum()   # 取整误差给最大比例项
    etypes = (["unlabled_eq"] * counts[0] + ["eq_in_noise"] * counts[1]
              + ["false_eq"] * counts[2] + ["inaccurate_timing"] * counts[3])
    n_out = len(pool)
    if limit:
        n_out = min(n_out, limit)
    err_pct = int(round(100 - x))
    print(f"model={model_type}, 数据集={n_ds}, 干净={n_clean} (不输出), "
          f"输出注入样本={n_out} ({err_pct}%), "
          f"分配={dict(zip(['unlabled','eq_in_noise','false_eq','inaccurate'], counts))}",
          flush=True)

    out_dir = out_dir or os.path.join(OUT_ROOT, f"{model_type}_{err_pct}p")
    os.makedirs(out_dir, exist_ok=True)
    x_path = os.path.join(out_dir, f"X_{err_pct}p.npy")
    y_path = os.path.join(out_dir, f"y_{err_pct}p.npy")
    X = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float32,
                                  shape=(n_out, 3, W))
    Y = np.lib.format.open_memmap(y_path, mode="w+", dtype=np.float32,
                                  shape=(n_out, 3, W))
    meta_rows = []

    t0 = time.time()
    for out_i in range(n_out):
        et = etypes[out_i]
        src_i = int(pool[out_i])
        np.random.seed((seed, src_i))          # 窗口/扰动随机性确定化
        if et == "unlabled_eq":
            j = int(gen_unlabled.ul_valid[
                np.random.default_rng((seed, src_i, 991)).integers(0, len(gen_unlabled.ul_valid))])
            smp = gen_unlabled[j]
        elif et == "inaccurate_timing":
            smp = gen_inaccurate[src_i]
        else:
            smp = gen_clean[src_i]
        xi = np.asarray(smp["X"], dtype=np.float32)
        yi = np.asarray(smp["y"], dtype=np.float32).copy()

        if et == "eq_in_noise":
            yi[i_n, :] = 1.0
            for k in range(3):
                if k != i_n:
                    yi[k, :] = 0.0
        elif et == "false_eq":
            xi = read_noise(np.random.default_rng((seed, src_i, 992)))
        meta_rows.append({"idx": out_i, "src_idx": src_i, "trace_name": "",
                          "error_type": et})
        X[out_i] = xi
        Y[out_i] = yi
        if (out_i + 1) % 2000 == 0:
            print(f"{model_type}: {out_i+1}/{n_out}, {(time.time()-t0)/60:.1f}min", flush=True)
    noise_f.close()

    X.flush(); Y.flush()
    del X, Y
    meta = pd.DataFrame(meta_rows)
    meta["trace_name"] = pd.read_csv(f"{TRAIN_DIR}/train.csv", low_memory=False) \
        .iloc[meta["src_idx"]]["trace_name"].values
    meta_path = os.path.join(out_dir, f"meta_{err_pct}p.csv")
    meta.to_csv(meta_path, index=False)
    print(f"完成: {x_path}, {y_path}, {meta_path}", flush=True)
    return {"x_path": x_path, "y_path": y_path, "meta_path": meta_path}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "gen"
    if cmd == "infer":
        infer_unlabled_picks()
    else:
        mt = sys.argv[2] if len(sys.argv) > 2 else "eqt"
        res = instance_error_inject(model_type="eqt", seed=0, x=0, ratio=(1, 1, 1, 6))
        print(res)
