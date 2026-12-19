# -*- coding: utf-8 -*-
"""instance 污染数据训练 + 测试评估 (EQTransformer / PhaseNet)

训练数据构成 (与 instance_error_inject.py 完全一致):
  1. 从 instance_prep/train 的 40k 中, 用与注入脚本相同的 seed permutation
     取前 x% (默认 95% -> 38000) 为干净样本; 每条用 np.random.seed((seed, i)) 经
     seisbench generator (windowContainPS -> RandomWindow -> ChangeDtype ->
     独立高斯软标签 sigma=30, 同 instance_error_inject.independent_gauss_labeller)
     生成, 与注入脚本中该样本的波形/标签逐点一致
  2. X_PCT < 100: 加载 preprocessed_inject/{model}_{err}p/ 的误差数据
     (默认 5% -> 2000 条), 干净 + 误差 = 40000, 用 seed 打乱后训练
  3. X_PCT = 100 (ERR_PCT=0): 全干净训练, 直接用 train 40k, 不读
     preprocessed_inject; 结果输出到 inject_train/error0/seed{SEED}/{model}/

训练配置: batch=512, lr=1e-3, Adam, 原始论文损失
  - EQTransformer: 加权 BCE (0.05/0.4/0.55, [N,P,S]), 输入 ZNE (component_order)
  - PhaseNet: 向量交叉熵 (seisbench 示例 03a), [P,S,N], blinding(200,200)
早停: 验证 loss 4 位小数连续 5 个 epoch 无新最小值; 取验证 loss 最小 epoch
验证集: instance_prep/validation (5k); 测试集: instance_prep/test (5k)
测试: classify 阈值 P=0.1/S=0.1, 容差 P=0.2s / S=0.5s, 输出 recall/precision/F1

用法: python instance_train.py eqt|phasenet
环境变量: ERR_PCT=5  X_PCT=95  N_EPOCHS=50  SMOKE=1  TEST_LIMIT=500
          SEED=42 (模型初始化/样本顺序/batch shuffle 统一种子)
          OUT_DIR=/path (显式覆盖输出目录, 如 0% 复查 run)
"""
import os, sys, time, json
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import h5py

import seisbench.models as sbm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instance_error_inject as iei   # 复用 build_generators, 保证干净样本一致

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ---------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------
# MODEL_TYPE = sys.argv[1].lower()          # "eqt" | "phasenet"
MODEL_TYPE = "phasenet"
assert MODEL_TYPE in ("eqt", "phasenet")

INSTANCE_PREP = "/home/eczx/syd_projects/instance_prep"
TRAIN_DIR = os.path.join(
    INSTANCE_PREP, "train_aug" if os.environ.get("TRAIN_AUGMENT") == "1"
    else "train")
VAL_DIR = os.path.join(INSTANCE_PREP, "validation")
TEST_DIR = os.path.join(INSTANCE_PREP, "test")
OUT_ROOT = os.path.join(INSTANCE_PREP, "inject_train")
CLEAN_CACHE = os.path.join(OUT_ROOT, "_clean_cache")

SEED = int(os.environ.get("SEED", "0"))
X_PCT = int(os.environ.get("X_PCT", "0"))
ERR_PCT = 100 - X_PCT                 # 误差比例 (%)
WINDOW = 6000 if MODEL_TYPE == "eqt" else 3001
SIGMA = 30.0
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 512))
NUM_WORKERS = 4
LR = 1e-3
N_EPOCHS = int(os.environ.get("N_EPOCHS", 50))
PATIENCE = 5
P_THRESH = float(os.environ.get("TH_P", 0.4))
S_THRESH = float(os.environ.get("TH_S", 0.4))
P_TOL, S_TOL = 0.2, 0.5
SAMPLING_RATE = 100.0
SMOKE = os.environ.get("SMOKE", "0") == "1"
TEST_LIMIT = int(os.environ.get("TEST_LIMIT", 0))

OUT_DIR = os.path.join(OUT_ROOT, f"{MODEL_TYPE}_{ERR_PCT}p")
CKPT_PREFIX = f"{MODEL_TYPE}_{ERR_PCT}p"
if ERR_PCT == 0:    # X_PCT=100: 全干净训练, 结果按种子分目录
    OUT_DIR = os.path.join(OUT_ROOT, "error0", f"seed{SEED}", MODEL_TYPE)
if os.environ.get("OUT_DIR"):        # 显式指定输出目录 (如 0% 复查 run)
    OUT_DIR = os.environ["OUT_DIR"]
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CLEAN_CACHE, exist_ok=True)


# ---------------------------------------------------------------------
# 验证集: 惰性读取 hdf5 + 随机窗口 (同 train_single_dpure)
# ---------------------------------------------------------------------
class Hdf5WaveformDataset(Dataset):
    def __init__(self, hdf5_path, meta_csv, window=WINDOW, seed=SEED):
        self.hdf5_path = hdf5_path
        self.window = window
        self.seed = seed
        meta = pd.read_csv(meta_csv, low_memory=False)
        self.trace_names = meta["trace_name"].astype(str).tolist()
        self.p_samples = meta["trace_P_arrival_sample"].astype(float).values
        self.s_samples = meta["trace_S_arrival_sample"].astype(float).values
        self._f = None
        self._pid = None
        self._epoch = 0

    def set_epoch(self, e):
        self._epoch = e

    def _open(self):
        import os as _os
        pid = _os.getpid()
        if self._pid != pid:
            if self._f is not None:
                try:
                    self._f.close()
                except Exception:
                    pass
            self._f = h5py.File(self.hdf5_path, "r")
            self._pid = pid

    def _read(self, bucket, idx):
        self._open()
        return self._f[f"data/{bucket}"][idx]

    def __len__(self):
        return len(self.trace_names)

    def __getitem__(self, i):
        tn = self.trace_names[i]
        bucket = tn.split("$")[0]
        idx = int(tn.split("$")[1].split(",")[0])
        x = self._read(bucket, idx).astype(np.float32)   # (3, 12000) ZNE

        p = int(self.p_samples[i])
        s = int(self.s_samples[i])
        rng = np.random.default_rng((self.seed, i, self._epoch))
        gap = s - p
        max_before_p = max(int(self.window - gap), 0)
        before_p = rng.integers(0, max_before_p + 1)
        start = int(p - before_p)
        end = start + self.window
        total = x.shape[-1]
        if start < 0:
            start, end = 0, self.window
        if end > total:
            end = total
            start = total - self.window
        xw = x[:, start:end].copy()
        return {"X": xw, "p": p - start, "s": s - start}


class LabelDataset(Dataset):
    """高斯软标签 (sigma=30): eqt [N,P,S] / phasenet [P,S,N]"""
    def __init__(self, base, kind):
        self.base = base
        self.kind = kind

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = self.base[i]
        T = item["X"].shape[-1]
        p, s = item["p"], item["s"]
        t = np.arange(T, dtype=np.float32)
        yp = np.exp(-0.5 * ((t - p) / SIGMA) ** 2)
        ys = np.exp(-0.5 * ((t - s) / SIGMA) ** 2)
        yn = np.clip(1.0 - yp - ys, 0.0, 1.0)
        if self.kind == "eqt":
            y = np.stack([yn, yp, ys]).astype(np.float32)
        else:
            y = np.stack([yp, ys, yn]).astype(np.float32)
        return {"X": item["X"], "y": y}


class ArrayDataset(Dataset):
    """训练用: 两个 (memmap) 数组拼接, idx_map 为 42-seed 打乱后的索引"""
    def __init__(self, xs_list, ys_list, idx_map):
        self.xs_list = xs_list
        self.ys_list = ys_list
        bounds = np.cumsum([len(x) for x in xs_list])
        self.bounds = bounds
        self.idx_map = idx_map

    def __len__(self):
        return len(self.idx_map)

    def __getitem__(self, k):
        gi = int(self.idx_map[k])
        bi = int(np.searchsorted(self.bounds, gi, side="right"))
        li = gi if bi == 0 else gi - int(self.bounds[bi - 1])
        return {"X": np.asarray(self.xs_list[bi][li], dtype=np.float32),
                "y": np.asarray(self.ys_list[bi][li], dtype=np.float32)}


def collate(batch):
    return {"X": torch.from_numpy(np.stack([b["X"] for b in batch])),
            "y": torch.from_numpy(np.stack([b["y"] for b in batch]))}


# ---------------------------------------------------------------------
# 训练数据: 干净样本 (与 instance_error_inject 一致) + 注入误差数据
# ---------------------------------------------------------------------
def build_train_arrays():
    if ERR_PCT == 0:
        # X_PCT=100: 全干净训练, 直接用 train 全部样本, 不读 preprocessed_inject
        x_inj = y_inj = None
        n_err = 0
    else:
        err_dir = os.path.join(iei.OUT_ROOT, f"{MODEL_TYPE}_{ERR_PCT}p")
        x_inj = np.load(os.path.join(err_dir, f"X_{ERR_PCT}p.npy"), mmap_mode="r")
        y_inj = np.load(os.path.join(err_dir, f"y_{ERR_PCT}p.npy"), mmap_mode="r")
        n_err = len(x_inj)

    gen_clean, _, _, cfg = iei.build_generators(MODEL_TYPE, seed=SEED)
    n_ds = len(gen_clean)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(n_ds)
    n_clean = n_ds - n_err            # 干净数由误差数据量反推, 与注入脚本互补
    actual_x = 100.0 * n_clean / n_ds
    print(f"名义误差 {ERR_PCT}%, 实际误差 {100 - actual_x:.2f}% (n_err={n_err})",
          flush=True)
    clean_idx = order[:n_clean]
    if ERR_PCT > 0:
        assert set(int(i) for i in order[n_clean:]) != set()  # 注入用的 pool = order[n_clean:]

    _aug_tag = "_aug" if os.environ.get("TRAIN_AUGMENT") == "1" else ""
    cache_x = os.path.join(CLEAN_CACHE, f"{MODEL_TYPE}_{ERR_PCT}p_seed{SEED}{_aug_tag}_clean_X.npy")
    cache_y = os.path.join(CLEAN_CACHE, f"{MODEL_TYPE}_{ERR_PCT}p_seed{SEED}{_aug_tag}_clean_y.npy")
    if os.path.exists(cache_x) and os.path.exists(cache_y):
        Xc = np.lib.format.open_memmap(cache_x, mode="r")
        Yc = np.lib.format.open_memmap(cache_y, mode="r")
        assert len(Xc) == n_clean
        print(f"干净样本缓存已存在: {cache_x} ({len(Xc)} 条)", flush=True)
    else:
        Xc = np.lib.format.open_memmap(cache_x, mode="w+", dtype=np.float32,
                                       shape=(n_clean, 3, WINDOW))
        Yc = np.lib.format.open_memmap(cache_y, mode="w+", dtype=np.float32,
                                       shape=(n_clean, 3, WINDOW))
        t0 = time.time()
        for k, i in enumerate(clean_idx):
            np.random.seed((SEED, int(i)))      # 与注入脚本同一随机序列
            smp = gen_clean[int(i)]
            Xc[k] = smp["X"]
            Yc[k] = smp["y"]
            if (k + 1) % 4000 == 0:
                print(f"干净样本生成: {k+1}/{n_clean}, "
                      f"{(time.time()-t0)/60:.1f}min", flush=True)
        Xc.flush(); Yc.flush()
        print(f"干净样本完成: {n_clean} 条, {(time.time()-t0)/60:.1f}min", flush=True)
    if ERR_PCT == 0:
        return (Xc,), (Yc,), n_clean
    return (Xc, np.asarray(x_inj)), (Yc, np.asarray(y_inj)), n_clean


# ---------------------------------------------------------------------
# 模型 / 损失
# ---------------------------------------------------------------------
def get_model():
    if MODEL_TYPE == "eqt":
        return sbm.EQTransformer(phases="PS", norm="std")
    return sbm.PhaseNet(phases="PSN", norm="std",
                        default_args={"blinding": (200, 200)})


def loss_fn(model, y_pred, y_true):
    if MODEL_TYPE == "eqt":
        weights = torch.tensor([0.05, 0.4, 0.55], device=y_pred[0].device,
                               dtype=y_pred[0].dtype).view(1, -1, 1)
        pred = torch.clamp(torch.stack(y_pred, dim=1), 1e-5, 1 - 1e-5)
        bce = -(y_true * torch.log(pred) + (1 - y_true) * torch.log(1 - pred))
        return (bce * weights).mean()
    h = y_true * torch.log(y_pred + 1e-5)
    h = h.mean(-1).sum(-1)
    return -h.mean()


def forward_pred(model, x):
    x_pre = model.annotate_batch_pre(x, {})
    return model(x_pre)


def run_epoch(model, loader, optimizer=None, log_prefix=""):
    training = optimizer is not None
    model.train() if training else model.eval()
    total, n = 0.0, 0
    t0 = time.time()
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for b, batch in enumerate(loader):
            x = batch["X"].to(model.device, non_blocking=True)
            y = batch["y"].to(model.device, non_blocking=True)
            pred = forward_pred(model, x)
            loss = loss_fn(model, pred, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item()
            n += 1
            if training and (b + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  batch {b+1}/{len(loader)}, loss={total/n:.6f}, "
                      f"{el:.0f}s", flush=True)
    avg = total / max(n, 1)
    print(f"{log_prefix} avg loss: {avg:.8f}", flush=True)
    return avg


# ---------------------------------------------------------------------
# 测试集评估 (classify, 阈值 0.1/0.1, 容差 P0.2/S0.5)
# ---------------------------------------------------------------------
def evaluate_test(model):
    from obspy import Stream, Trace

    meta = pd.read_csv(os.path.join(TEST_DIR, "test.csv"), low_memory=False)
    names = meta["trace_name"].astype(str).tolist()
    if TEST_LIMIT:
        names = names[:TEST_LIMIT]
        meta = meta.iloc[:TEST_LIMIT]
    p_true = meta["trace_P_arrival_sample"].astype(float).values / SAMPLING_RATE
    s_true = meta["trace_S_arrival_sample"].astype(float).values / SAMPLING_RATE

    f = h5py.File(os.path.join(TEST_DIR, "test.hdf5"), "r")
    cache = OrderedDict()
    cache_cap = 6

    def read(tn):
        b = tn.split("$")[0]
        i = int(tn.split("$")[1].split(",")[0])
        if b not in cache:
            if len(cache) >= cache_cap:
                cache.popitem(last=False)
            cache[b] = f[f"data/{b}"][:]
        cache.move_to_end(b)
        return cache[b][i]

    rec_p = rec_s = prec_p = prec_s = 0
    ntp = nts = npp = nps = 0
    per_file = []
    t0 = time.time()

    for i, tn in enumerate(names):
        x = read(tn).astype(np.float32)      # (3,12000) ZNE, 模型要求 ZNE
        st = Stream([Trace(data=x[c], header={"delta": 1 / SAMPLING_RATE,
                                              "station": "STA",
                                              "channel": comp})
                     for c, comp in enumerate(["Z", "N", "E"])])
        picks = model.classify(st, P_threshold=P_THRESH, S_threshold=S_THRESH)
        pp, ps_ = [], []
        for pk in picks.picks:
            if pk.phase == "P":
                pp.append(pk.peak_time - st[0].stats.starttime)
            elif pk.phase == "S":
                ps_.append(pk.peak_time - st[0].stats.starttime)
        tp_, sp_ = p_true[i], s_true[i]

        tp_c = int(np.any(np.abs(tp_ - np.array(pp)) <= P_TOL)) if len(pp) else 0
        prc_p_c = int(np.any(np.abs(np.array(pp) - tp_) <= P_TOL)) if len(pp) else 0
        ts_c = int(np.any(np.abs(sp_ - np.array(ps_)) <= S_TOL)) if len(ps_) else 0
        prc_s_c = int(np.any(np.abs(np.array(ps_) - sp_) <= S_TOL)) if len(ps_) else 0

        rec_p += tp_c; prec_p += prc_p_c
        rec_s += ts_c; prec_s += prc_s_c
        ntp += 1; nts += 1; npp += len(pp); nps += len(ps_)
        per_file.append({
            "trace_name": tn, "recall_p": tp_c, "precision_p": prc_p_c,
            "recall_s": ts_c, "precision_s": prc_s_c,
            "pred_p": len(pp), "pred_s": len(ps_),
        })
        if (i + 1) % 500 == 0:
            el = time.time() - t0
            print(f"  test {i+1}/{len(names)}, {el/60:.1f}min", flush=True)

    f.close()
    r_p = rec_p / ntp
    r_s = rec_s / nts
    p_p = prec_p / npp if npp else 0.0
    p_s = prec_s / nps if nps else 0.0
    f1_p = 2 * p_p * r_p / (p_p + r_p) if (p_p + r_p) else 0.0
    f1_s = 2 * p_s * r_s / (p_s + r_s) if (p_s + r_s) else 0.0
    metrics = {
        "p_tol": P_TOL, "s_tol": S_TOL,
        "thresholds": {"P": P_THRESH, "S": S_THRESH},
        "recall_p": r_p, "precision_p": p_p, "f1_p": f1_p,
        "recall_s": r_s, "precision_s": p_s, "f1_s": f1_s,
        "n_test": len(names), "n_pred_p": npp, "n_pred_s": nps,
    }
    return metrics, pd.DataFrame(per_file)


# ---------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"模型: {MODEL_TYPE}, 误差比例: {ERR_PCT}%, 输出: {OUT_DIR}", flush=True)
    xs, ys, n_clean = build_train_arrays()
    n_total = sum(len(x) for x in xs)
    print(f"训练数据: 干净 {n_clean} + 误差 {n_total - n_clean} = {n_total}",
          flush=True)

    val_base = Hdf5WaveformDataset(os.path.join(VAL_DIR, "validation.hdf5"),
                                   os.path.join(VAL_DIR, "validation.csv"))
    val_data = LabelDataset(val_base, MODEL_TYPE)

    rng = np.random.default_rng(SEED)
    idx_map = rng.permutation(n_total)        # 40k 整体 42-seed 打乱
    if SMOKE:
        idx_map = idx_map[:2000]
    train_ds = ArrayDataset(list(xs), list(ys), idx_map)
    val_ds = Subset(val_data, np.arange(len(val_data)).tolist())

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              persistent_workers=(NUM_WORKERS > 0),
                              prefetch_factor=4, collate_fn=collate, generator=g)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True,
                            persistent_workers=(NUM_WORKERS > 0),
                            prefetch_factor=4, collate_fn=collate)

    model = get_model()
    model.to_preferred_device(verbose=True)
    assert str(model.device).startswith("cuda"), "必须使用 GPU"
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    lines = [f"model = {MODEL_TYPE}\n", f"seed = {SEED}\n",
             f"x_pct = {X_PCT} (err {ERR_PCT}%), train={len(train_ds)} "
             f"(clean {n_clean} + err {n_total - n_clean}), val={len(val_ds)}\n"]
    best_val_rounded = float("inf")
    epochs_no_improve = 0
    val_losses = []
    stopped_epoch = None

    for t in range(N_EPOCHS):
        val_base.set_epoch(t)
        print(f"Epoch {t+1}\n-------------------------------", flush=True)
        lines.append(f"Epoch {t+1}\n-------------------------------\n")
        tr = run_epoch(model, train_loader, optimizer, "Train")
        va = run_epoch(model, val_loader, log_prefix="Val")
        lines.append(f"Train avg loss: {tr:.8f}\n")
        lines.append(f"Val avg loss: {va:.8f}\n")

        torch.save(model.state_dict(), os.path.join(OUT_DIR, f"{CKPT_PREFIX}_{t}.pt"))
        val_losses.append((t, va))

        va_r = round(va, 4)
        if va_r < best_val_rounded:
            best_val_rounded = va_r
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        print(f"val loss(4dp)={va_r}, 连续未改进={epochs_no_improve}", flush=True)

        if epochs_no_improve >= PATIENCE:
            stopped_epoch = t
            print(f"Early stopping triggered at epoch {t+1}", flush=True)
            lines.append(f"Early stopping at epoch {t+1}\n")
            break

    best_epoch, best_val = min(val_losses, key=lambda x: x[1])
    print(f"验证 loss 最小的 epoch: {best_epoch} (val={best_val:.6f})", flush=True)
    lines.append(f"Best val epoch = {best_epoch}, val loss = {best_val:.8f}\n")

    ckpt = os.path.join(OUT_DIR, f"{CKPT_PREFIX}_{best_epoch}.pt")
    model.load_state_dict(torch.load(ckpt, map_location=model.device))
    model.eval()

    metrics, per_file = evaluate_test(model)
    metrics["best_epoch"] = best_epoch
    metrics["val_loss"] = best_val
    metrics["stopped_epoch"] = stopped_epoch
    metrics["train_config"] = {"batch_size": BATCH_SIZE, "lr": LR,
                               "window": WINDOW, "sigma": SIGMA,
                               "x_pct": X_PCT, "err_pct": ERR_PCT,
                               "patience": PATIENCE,
                               "early_stop": "val loss 4dp, patience 5"}

    with open(os.path.join(OUT_DIR, "error_per.txt"), "w") as fo:
        fo.writelines(lines)
    with open(os.path.join(OUT_DIR, "test_metrics.json"), "w") as fo:
        json.dump(metrics, fo, indent=2)
    pd.DataFrame([metrics]).to_csv(os.path.join(OUT_DIR, "test_metrics.csv"),
                                   index=False)
    per_file.to_csv(os.path.join(OUT_DIR, "test_results.csv"), index=False)

    print("=" * 50, flush=True)
    print(f"TEST ({MODEL_TYPE}, P tol={P_TOL}s, S tol={S_TOL}s, "
          f"thr {P_THRESH}/{S_THRESH}):", flush=True)
    print(f"  P: recall={metrics['recall_p']:.4f} "
          f"precision={metrics['precision_p']:.4f} f1={metrics['f1_p']:.4f}",
          flush=True)
    print(f"  S: recall={metrics['recall_s']:.4f} "
          f"precision={metrics['precision_s']:.4f} f1={metrics['f1_s']:.4f}",
          flush=True)
    print(f"结果已写入 {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
