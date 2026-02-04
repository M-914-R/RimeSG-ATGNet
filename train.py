# -*- coding: utf-8 -*-
import os
import time
import random
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import json

from model import HSTGNN

# ===== RIME HPO（你已添加的文件）=====
from rime_hpo import RimeBounds, RimeHPO


# ============================================================
# 参数设置
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--device", type=str, default="cuda", help="")
parser.add_argument("--data", type=str, default="cleaned_dataset2", help="dataset name (without extension)")
parser.add_argument("--input_dim", type=int, default=1, help="input_dim")
parser.add_argument("--channels", type=int, default=128, help="hidden dimension")
parser.add_argument("--num_nodes", type=int, default=3, help="number of nodes (3 for DO_mgl,pH,Turb)")
parser.add_argument("--input_len", type=int, default=12, help="input_len")
parser.add_argument("--output_len", type=int, default=4, help="out_len")

parser.add_argument("--batch_size", type=int, default=64, help="batch size")
parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
parser.add_argument("--dropout", type=float, default=0.1, help="dropout rate")
parser.add_argument("--weight_decay", type=float, default=0.0001, help="weight decay rate")
parser.add_argument("--epochs", type=int, default=500, help="")
parser.add_argument("--print_every", type=int, default=50, help="")
parser.add_argument("--save", type=str, default="./log/" + str(time.strftime("%Y-%m-%d-%H_%M_%S")) + "-",
                    help="save path")
parser.add_argument("--es_patience", type=int, default=50, help="early stop patience")

# ===== ARIMA baseline 配置 =====
parser.add_argument("--use_arima", type=int, default=1, help="1: use ARIMA baseline; 0: disable")
parser.add_argument("--arima_p", type=int, default=2, help="ARIMA p")
parser.add_argument("--arima_d", type=int, default=0, help="ARIMA d")
parser.add_argument("--arima_q", type=int, default=2, help="ARIMA q")
parser.add_argument("--arima_cache_dir", type=str, default="./arima_cache", help="cache dir for ARIMA baseline")

# ===== 模型结构参数 =====
parser.add_argument("--hidden_dim", type=int, default=64, help="model hidden dim")
parser.add_argument("--top_k", type=int, default=1, help="TimesNet top_k")
parser.add_argument("--e_layers", type=int, default=2, help="TimesNet encoder layers")
parser.add_argument("--times_num_layers", type=int, default=1, help="TimesBlock internal conv layers")

# ===== SG 滤波配置（仅作用于输入 X）=====
# 注意：你说 SG 一直使用，因此这里不再给 use_sg 开关，只保留可优化的窗口和阶数
parser.add_argument("--sg_window", type=int, default=11, help="SG window length (odd). auto-adjust if too long")
parser.add_argument("--sg_poly", type=int, default=3, help="SG polyorder")

# ===== RIME 雾凇优化配置 =====
parser.add_argument("--use_rime", type=int, default=1, help="1: enable RIME HPO; 0: disable")
parser.add_argument("--rime_seed", type=int, default=42, help="RIME random seed")
parser.add_argument("--rime_pop", type=int, default=6, help="RIME population size")
parser.add_argument("--rime_iters", type=int, default=6, help="RIME iterations")
parser.add_argument("--rime_coalesce", type=float, default=0.85, help="RIME coalesce")
parser.add_argument("--rime_disperse", type=float, default=0.25, help="RIME disperse")
parser.add_argument("--rime_freeze_ratio", type=float, default=0.2, help="RIME freeze ratio")

# RIME 评估策略：用少量 epoch/批次做快速验证，返回 valid_loss
parser.add_argument("--rime_eval_epochs", type=int, default=20, help="epochs for each RIME candidate evaluation")
parser.add_argument("--rime_max_train_batches", type=int, default=60, help="max train batches per eval (speed)")
parser.add_argument("--rime_max_val_batches", type=int, default=60, help="max val batches per eval (speed)")

# RIME 搜索空间（连续边界）
parser.add_argument("--rime_lr_min", type=float, default=1e-4)
parser.add_argument("--rime_lr_max", type=float, default=5e-3)
parser.add_argument("--rime_wd_min", type=float, default=0.0)
parser.add_argument("--rime_wd_max", type=float, default=5e-4)

args = parser.parse_args()

timestamp = time.strftime("%Y-%m-%d-%H_%M_%S")
args.save = f"./log/{timestamp}-{args.data}-out{args.output_len}/"


# ============================================================
# 固定随机种子
# ============================================================
def seed_it(seed=42):
    random.seed(seed)
    os.environ["PYTHONSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = True


# ============================================================
# Early Stopping
# ============================================================
class EarlyStopping:
    def __init__(self, patience=30, verbose=False, save_path="checkpoint.pth"):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.save_path = save_path
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f"Validation loss decreased ({self.val_loss_min:.6f} → {val_loss:.6f}). Saving model ...")
        torch.save(model.state_dict(), self.save_path)
        self.val_loss_min = val_loss


# ============================================================
# 数据序列构造
# ============================================================
def create_inout_sequences(data_scaled, input_len, output_len):
    X, Y = [], []
    for i in range(len(data_scaled) - input_len - output_len):
        X.append(data_scaled[i:i + input_len])  # [L,3]
        Y.append(data_scaled[i + input_len:i + input_len + output_len])  # [out_len,3]
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


# ============================================================
# ARIMA baseline（按样本 rolling window）+ 缓存
#   输出 y_arima 与 Y 完全对齐（scaled space）
#   形状: [num_samples, out_len, 3]
# ============================================================
def compute_arima_baseline_scaled(data_scaled: np.ndarray,
                                  input_len: int,
                                  output_len: int,
                                  order=(2, 0, 2),
                                  cache_path: str = None,
                                  max_iter: int = 50,
                                  use_simple_fallback: bool = True) -> np.ndarray:
    if cache_path is not None and os.path.exists(cache_path):
        arr = np.load(cache_path)
        return arr.astype(np.float32)

    if cache_path is not None:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    try:
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
        import warnings
        has_statsmodels = True
    except Exception:
        print(" 未检测到 statsmodels（或导入失败），ARIMA baseline 将退化为“最后值持久性预测”。")
        has_statsmodels = False

    T = data_scaled.shape[0]
    num_samples = T - input_len - output_len
    y_arima = np.zeros((num_samples, output_len, 3), dtype=np.float32)

    p, d, q = order

    def _safe_orders():
        oq = min(int(q), 1)
        yield (int(p), int(d), int(oq))
        yield (int(p), 0, 0)
        yield (1, 0, 0)
        yield (0, 0, 0)

    for i in range(num_samples):
        window = data_scaled[i:i + input_len]  # [L,3]

        for j in range(3):
            series = window[:, j].astype(np.float64)

            def _fallback():
                y_arima[i, :, j] = series[-1]

            if not has_statsmodels:
                _fallback()
                continue

            ok = False
            for ord_try in _safe_orders():
                try:
                    with warnings.catch_warnings(record=True) as wlist:
                        warnings.simplefilter("always", category=ConvergenceWarning)
                        warnings.simplefilter("ignore", category=RuntimeWarning)

                        model = ARIMA(
                            series,
                            order=ord_try,
                            enforce_stationarity=False,
                            enforce_invertibility=False
                        )
                        fit = model.fit(method_kwargs={"maxiter": int(max_iter)}, disp=0)

                        has_conv_warn = any(issubclass(w.category, ConvergenceWarning) for w in wlist)
                        if has_conv_warn:
                            continue

                        fc = fit.forecast(steps=output_len)
                        y_arima[i, :, j] = np.asarray(fc, dtype=np.float32)
                        ok = True
                        break
                except Exception:
                    continue

            if not ok:
                _fallback()

        if (i + 1) % 200 == 0:
            print(f"ARIMA baseline computing: {i+1}/{num_samples}")

    if cache_path is not None:
        np.save(cache_path, y_arima)

    return y_arima.astype(np.float32)


# ============================================================
# SG 滤波（仅用于输入 X，不改变标签 Y）
#   说明：SG 一直启用，因此 load_dataset 中固定 use_sg=True
# ============================================================
def _make_valid_sg_window(win: int, series_len: int) -> int:
    win = int(win)
    if win < 3:
        win = 3
    if win % 2 == 0:
        win += 1
    if series_len < 3:
        return 1
    if win > series_len:
        win = series_len if (series_len % 2 == 1) else (series_len - 1)
    if win < 3:
        return 1
    return win


def apply_sg_filter_on_inputs(data_raw: np.ndarray,
                              window_length: int = 11,
                              polyorder: int = 3) -> np.ndarray:
    try:
        from scipy.signal import savgol_filter
    except Exception as e:
        print("⚠️ 未检测到 scipy，无法使用 SG 滤波，将自动退化为不滤波。错误：", str(e))
        return data_raw.astype(np.float32)

    T = data_raw.shape[0]
    win = _make_valid_sg_window(window_length, T)
    if win <= 1:
        return data_raw.astype(np.float32)

    poly = int(polyorder)
    if poly >= win:
        poly = max(1, win - 2)

    data_sg = data_raw.copy().astype(np.float32)
    for j in range(data_raw.shape[1]):
        x = data_raw[:, j].astype(np.float64)
        data_sg[:, j] = savgol_filter(x, window_length=win, polyorder=poly).astype(np.float32)
    return data_sg


# ============================================================
# 数据加载：StandardScaler + SG(INPUT only) + ARIMA baseline
#   - SG 固定启用（X 始终用 SG）
#   - Y 永远来自原始数据（scaled）
# ============================================================
def load_dataset(file_path, input_len, output_len, batch_size,
                 train_ratio=0.8, val_ratio=0.1,
                 target_cols=("DO_mgl", "pH", "Turb"),
                 use_arima=True,
                 arima_order=(2, 0, 2),
                 arima_cache_dir="./arima_cache",
                 data_tag="dataset",
                 sg_window=11,
                 sg_poly=3):
    print(f" 加载数据文件: {file_path}")
    if file_path.lower().endswith(".csv"):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    for c in target_cols:
        if c not in df.columns:
            raise ValueError(f"缺少目标列: {c}，当前列={df.columns.tolist()}")

    data_raw = df[list(target_cols)].values.astype(np.float32)  # [T,3]

    # X 输入：固定 SG
    data_x_raw = apply_sg_filter_on_inputs(
        data_raw=data_raw,
        window_length=int(sg_window),
        polyorder=int(sg_poly)
    )

    scaler = StandardScaler()
    data_scaled_y = scaler.fit_transform(data_raw).astype(np.float32)   # Y 使用原始数据 scaled
    data_scaled_x = scaler.transform(data_x_raw).astype(np.float32)     # X 使用 SG 后输入 scaled（同一 scaler）

    X, _ = create_inout_sequences(data_scaled_x, input_len, output_len)
    _, Y = create_inout_sequences(data_scaled_y, input_len, output_len)
    n = len(X)

    # ===== ARIMA baseline =====
    if use_arima:
        os.makedirs(arima_cache_dir, exist_ok=True)
        cache_name = f"{data_tag}-L{input_len}-O{output_len}-order{arima_order[0]}{arima_order[1]}{arima_order[2]}.npy"
        cache_path = os.path.join(arima_cache_dir, cache_name)
        Y_arima = compute_arima_baseline_scaled(
            data_scaled=data_scaled_y,
            input_len=input_len,
            output_len=output_len,
            order=arima_order,
            cache_path=cache_path
        )
        if len(Y_arima) != n:
            raise RuntimeError(f"ARIMA baseline length mismatch: {len(Y_arima)} vs {n}")
    else:
        Y_arima = np.zeros_like(Y, dtype=np.float32)

    n_train = int(n * train_ratio)
    n_val = int(n * (train_ratio + val_ratio))

    X_train, Y_train, A_train = X[:n_train], Y[:n_train], Y_arima[:n_train]
    X_val,   Y_val,   A_val   = X[n_train:n_val], Y[n_train:n_val], Y_arima[n_train:n_val]
    X_test,  Y_test,  A_test  = X[n_val:], Y[n_val:], Y_arima[n_val:]

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(Y_train), torch.tensor(A_train)),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val), torch.tensor(Y_val), torch.tensor(A_val)),
        batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test), torch.tensor(Y_test), torch.tensor(A_test)),
        batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, test_loader, Y_test, scaler, list(target_cols)


# ============================================================
# 指标函数（保持你原逻辑不变）
# ============================================================
def _flatten_tensors(pred, true, mask_value=None):
    pred = pred.reshape(-1)
    true = true.reshape(-1)
    if mask_value is not None:
        mask = torch.gt(true, mask_value)
        pred = torch.masked_select(pred, mask)
        true = torch.masked_select(true, mask)
    return pred, true


def MAE_torch(pred, true, mask_value=None):
    pred, true = _flatten_tensors(pred, true, mask_value)
    return torch.mean(torch.abs(true - pred))


def MAPE_torch(pred, true, mask_value=None):
    pred, true = _flatten_tensors(pred, true, mask_value)
    denom = torch.where(torch.abs(true) < 1e-6, torch.full_like(true, 1e-6), true)
    return torch.mean(torch.abs((true - pred) / denom))


def RMSE_torch(pred, true, mask_value=None):
    pred, true = _flatten_tensors(pred, true, mask_value)
    return torch.sqrt(torch.mean((pred - true) ** 2))


def WMAPE_torch(pred, true, mask_value=None):
    pred, true = _flatten_tensors(pred, true, mask_value)
    denom = torch.sum(torch.abs(true)) + 1e-6
    return torch.sum(torch.abs(pred - true)) / denom


def R2_torch(pred, true, mask_value=None):
    pred, true = _flatten_tensors(pred, true, mask_value)
    ss_res = torch.sum((true - pred) ** 2)
    ss_tot = torch.sum((true - torch.mean(true)) ** 2) + 1e-6
    return 1 - ss_res / ss_tot


def metric(pred, true):
    mae = MAE_torch(pred, true, 0.0).item()
    mape = MAPE_torch(pred, true, 0.0).item()
    rmse = RMSE_torch(pred, true, 0.0).item()
    wmape = WMAPE_torch(pred, true, 0.0).item()
    r2 = R2_torch(pred, true, 0.0).item()
    return mae, mape, rmse, wmape, r2


def metric_3vars(pred_3, true_3, var_names):
    per_var = {}
    maes, mapes, rmses, wmapes, r2s = [], [], [], [], []
    for i, vn in enumerate(var_names):
        p = pred_3[..., i]
        t = true_3[..., i]
        m = metric(p, t)
        per_var[vn] = m
        maes.append(m[0]); mapes.append(m[1]); rmses.append(m[2]); wmapes.append(m[3]); r2s.append(m[4])
    avg = (float(np.mean(maes)), float(np.mean(mapes)), float(np.mean(rmses)),
           float(np.mean(wmapes)), float(np.mean(r2s)))
    return per_var, avg


# ============================================================
# RIME 评估：给定 hp -> 返回验证 MAE-avg3（越小越好）
#   支持优化：lr/wd/dropout/hidden_dim/top_k/e_layers/times_num_layers + SG(window/poly)
#   注意：为了让 SG 超参在候选评估中生效，必须重建数据集/loader
# ============================================================
def rime_evaluate_candidate(hp: dict,
                            device: torch.device,
                            data_path: str,
                            target_cols: tuple) -> float:
    seed_it(6666)

    lr = float(hp.get("learning_rate", args.learning_rate))
    wd = float(hp.get("weight_decay", args.weight_decay))
    dropout = float(hp.get("dropout", args.dropout))

    hidden_dim = int(hp.get("hidden_dim", args.hidden_dim))
    top_k = int(hp.get("top_k", args.top_k))
    e_layers = int(hp.get("e_layers", args.e_layers))
    times_num_layers = int(hp.get("times_num_layers", args.times_num_layers))

    # ===== SG 始终启用，只优化 window/poly =====
    sg_window = int(hp.get("sg_window", args.sg_window))
    sg_poly = int(hp.get("sg_poly", args.sg_poly))

    # 每个候选重建 loader，确保 SG 的候选参数真实生效
    train_loader_c, val_loader_c, _, _, _, _ = load_dataset(
        file_path=data_path,
        input_len=args.input_len,
        output_len=args.output_len,
        batch_size=args.batch_size,
        target_cols=target_cols,
        use_arima=bool(args.use_arima),
        arima_order=(args.arima_p, args.arima_d, args.arima_q),
        arima_cache_dir=args.arima_cache_dir,
        data_tag=args.data,
        sg_window=sg_window,
        sg_poly=sg_poly
    )



    model = HSTGNN(
        num_nodes=3,
        input_len=args.input_len,
        hidden_dim=hidden_dim,
        output_len=args.output_len,
        dropout=dropout,
        top_k=top_k,
        e_layers=e_layers,
        times_num_layers=times_num_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    # 快速训练
    for _ in range(int(args.rime_eval_epochs)):
        model.train()
        nb = 0
        for X, Y, YA in train_loader_c:
            nb += 1
            if nb > int(args.rime_max_train_batches):
                break

            X, Y, YA = X.to(device), Y.to(device), YA.to(device)
            if X.ndim == 3:
                X = X.unsqueeze(-1)

            if args.output_len == 1:
                y_arima_step = YA[:, 0, :]
            else:
                y_arima_step = YA.permute(0, 2, 1).contiguous()

            optimizer.zero_grad(set_to_none=True)
            out = model(X, y_arima=y_arima_step)
            pred_3 = out[:, 0].permute(0, 2, 1).contiguous()
            true_3 = Y

            per_var_loss = []
            for i in range(3):
                per_var_loss.append(MAE_torch(pred_3[..., i], true_3[..., i]))
            loss_pred = torch.stack(per_var_loss).mean()

            loss_pred.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

    # 验证
    model.eval()
    val_loss_pred_list = []
    with torch.no_grad():
        nb = 0
        for Xv, Yv, YAv in val_loader_c:
            nb += 1
            if nb > int(args.rime_max_val_batches):
                break

            Xv, Yv, YAv = Xv.to(device), Yv.to(device), YAv.to(device)
            if Xv.ndim == 3:
                Xv = Xv.unsqueeze(-1)

            if args.output_len == 1:
                y_arima_step_v = YAv[:, 0, :]
            else:
                y_arima_step_v = YAv.permute(0, 2, 1).contiguous()

            out = model(Xv, y_arima=y_arima_step_v)
            pred_3v = out[:, 0].permute(0, 2, 1).contiguous()
            true_3v = Yv

            per_var_loss = []
            for i in range(3):
                per_var_loss.append(MAE_torch(pred_3v[..., i], true_3v[..., i]))
            loss_pred_v = torch.stack(per_var_loss).mean()

            val_loss_pred_list.append(float(loss_pred_v.item()))

    mvalid_loss = float(np.mean(val_loss_pred_list)) if len(val_loss_pred_list) > 0 else float("inf")
    return mvalid_loss


def save_params_compare(output_dir: str, preset: dict, best: dict):
    """
    输出：
      - params_compare.csv：两行（preset/best）
      - params_compare.json：同内容
    """
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    rows.append({"tag": "preset", **preset})
    rows.append({"tag": "rime_best", **best})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "params_compare.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(output_dir, "params_compare.json"), "w", encoding="utf-8") as f:
        json.dump({"preset": preset, "rime_best": best}, f, ensure_ascii=False, indent=2)


def save_rime_history(output_dir: str, history):
    """
    history: [(iter, best_fit, best_hp), ...]
    输出 rime_history.csv
    """
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for it, best_fit, best_hp in history:
        row = {"iter": int(it), "best_fit": float(best_fit)}
        for k, v in best_hp.items():
            row[k] = v
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, "rime_history.csv"), index=False, encoding="utf-8-sig")


# ============================================================
# 主函数
# ============================================================
def main():
    seed_it(6666)
    device = torch.device(args.device)

    data_path = f"data/cleaned/{args.data}.xlsx"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f" 找不到数据文件: {data_path}")

    target_cols = ["DO_mgl", "pH", "Turb"]
    print(f" 目标指标: {target_cols}（同时预测）")
    print(f" use_arima={bool(args.use_arima)} | arima_order=({args.arima_p},{args.arima_d},{args.arima_q})")
    print(f" SG(always ON) | sg_window={args.sg_window} | sg_poly={args.sg_poly} (SG仅作用于输入X，测试评价仍用原始Y)")
    print(f" use_rime={bool(args.use_rime)} | rime_pop={args.rime_pop} | rime_iters={args.rime_iters} | rime_eval_epochs={args.rime_eval_epochs}")

    # ===== 保存路径 =====
    os.makedirs(os.path.join(args.save, args.data), exist_ok=True)
    os.makedirs("results", exist_ok=True)
    output_dir = os.path.join(args.save, args.data)

    # ============================================================
    # RIME 超参优化（可选）：先优化，再进入“正式训练”
    # ============================================================
    preset_params = {
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "dropout": float(args.dropout),
        "hidden_dim": int(args.hidden_dim),
        "top_k": int(args.top_k),
        "e_layers": int(args.e_layers),
        "times_num_layers": int(args.times_num_layers),

        # SG 固定启用，只记录 window/poly
        "sg_window": int(args.sg_window),
        "sg_poly": int(args.sg_poly),

        "use_arima": int(bool(args.use_arima)),
        "arima_p": int(args.arima_p),
        "arima_d": int(args.arima_d),
        "arima_q": int(args.arima_q),
        "batch_size": int(args.batch_size),
        "input_len": int(args.input_len),
        "output_len": int(args.output_len),
    }

    best_params = preset_params.copy()
    rime_history = None



    if bool(args.use_rime):
        # 搜索空间：移除 use_sg，仅优化 sg_window/sg_poly
        bounds = RimeBounds(space={
            "learning_rate": (float(args.rime_lr_min), float(args.rime_lr_max)),
            "weight_decay": (float(args.rime_wd_min), float(args.rime_wd_max)),
            "dropout": (0.0, 0.35),
            "hidden_dim": [32, 48, 64, 80, 96, 128],
            "top_k": [1, 2],
            "e_layers": [1, 2, 3],
            "times_num_layers": [1, 2],

            # ===== SG 搜索（仅 window/poly）=====
            "sg_window": [7, 9, 11, 13, 15],
            "sg_poly": [2, 3, 4],
        })

        rime = RimeHPO(
            bounds=bounds,
            pop_size=int(args.rime_pop),
            iters=int(args.rime_iters),
            coalesce=float(args.rime_coalesce),
            disperse=float(args.rime_disperse),
            freeze_ratio=float(args.rime_freeze_ratio),
            seed=int(args.rime_seed),
        )

        def evaluator(hp):
            fit = rime_evaluate_candidate(
                hp=hp,
                device=device,
                data_path=data_path,
                target_cols=tuple(target_cols)
            )
            return fit

        print("\n================ RIME HPO START ================")
        best_hp, best_fit, history = rime.optimize(evaluator=evaluator, verbose=True)
        print("================ RIME HPO END ==================")
        print(f"[RIME] best_fit(valid MAE-avg3) = {best_fit:.6f}")
        print(f"[RIME] best_hp = {best_hp}")

        # 把最优超参写回 args（进入后续“正式训练”）
        args.learning_rate = float(best_hp.get("learning_rate", args.learning_rate))
        args.weight_decay = float(best_hp.get("weight_decay", args.weight_decay))
        args.dropout = float(best_hp.get("dropout", args.dropout))
        args.hidden_dim = int(best_hp.get("hidden_dim", args.hidden_dim))
        args.top_k = int(best_hp.get("top_k", args.top_k))
        args.e_layers = int(best_hp.get("e_layers", args.e_layers))
        args.times_num_layers = int(best_hp.get("times_num_layers", args.times_num_layers))

        # ===== SG 写回（仅 window/poly）=====
        args.sg_window = int(best_hp.get("sg_window", args.sg_window))
        args.sg_poly = int(best_hp.get("sg_poly", args.sg_poly))

        best_params = preset_params.copy()
        best_params.update({
            "learning_rate": float(args.learning_rate),
            "weight_decay": float(args.weight_decay),
            "dropout": float(args.dropout),
            "hidden_dim": int(args.hidden_dim),
            "top_k": int(args.top_k),
            "e_layers": int(args.e_layers),
            "times_num_layers": int(args.times_num_layers),

            "sg_window": int(args.sg_window),
            "sg_poly": int(args.sg_poly),

            "rime_best_fit_valid_mae_avg3": float(best_fit),
        })
        rime_history = history

        # 保存：预设 vs 最优 + 历史
        save_params_compare(output_dir=output_dir, preset=preset_params, best=best_params)
        if rime_history is not None:
            save_rime_history(output_dir=output_dir, history=rime_history)
        print(f"✅ RIME 参数对比已保存：{os.path.join(output_dir,'params_compare.csv')}")
        print(f"✅ RIME 历史已保存：{os.path.join(output_dir,'rime_history.csv')}")
    else:
        save_params_compare(output_dir=output_dir, preset=preset_params, best=best_params)
        print(f"✅ 未启用 RIME：已保存预设参数：{os.path.join(output_dir,'params_compare.csv')}")

    # ============================================================
    # 正式训练前：根据（可能被 RIME 更新的）SG 参数，重新加载一次数据
    #   关键点：若 SG 被优化，不重载 loader 会导致“正式训练仍用旧 SG”
    # ============================================================
    train_loader, val_loader, test_loader, Y_test_scaled, scaler3, var_names = load_dataset(
        data_path,
        args.input_len,
        args.output_len,
        args.batch_size,
        target_cols=tuple(target_cols),
        use_arima=bool(args.use_arima),
        arima_order=(args.arima_p, args.arima_d, args.arima_q),
        arima_cache_dir=args.arima_cache_dir,
        data_tag=args.data,
        sg_window=args.sg_window,
        sg_poly=args.sg_poly
    )

    # ============================================================
    # ===== 模型初始化（注意：不改模型名 HSTGNN）=====
    # ============================================================
    model = HSTGNN(
        num_nodes=3,
        input_len=args.input_len,
        hidden_dim=args.hidden_dim,
        output_len=args.output_len,
        dropout=args.dropout,
        top_k=args.top_k,
        e_layers=args.e_layers,
        times_num_layers=args.times_num_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    early_stopping = EarlyStopping(
        patience=args.es_patience,
        verbose=True,
        save_path=os.path.join(args.save, args.data, "best_model.pth")
    )

    print("start training...")
    result_rows = []

    # 保障目录存在
    os.makedirs(os.path.join(args.save, args.data), exist_ok=True)
    train_csv_path = os.path.join(args.save, args.data, "train.csv")

    # ============================================================
    # ===== 训练循环（保持你原来的打印与保存逻辑不变）=====
    # ============================================================
    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()

        # ------------------------
        # Train
        # ------------------------
        model.train()
        train_pred_all, train_true_all = [], []
        train_loss_pred_list = []

        for X, Y, YA in train_loader:
            X, Y, YA = X.to(device), Y.to(device), YA.to(device)

            if X.ndim == 3:
                X = X.unsqueeze(-1)  # [B,L,3,1]

            # YA: [B,out_len,3]（scaled）
            if args.output_len == 1:
                y_arima_step = YA[:, 0, :]  # [B,3]
            else:
                y_arima_step = YA.permute(0, 2, 1).contiguous()

            optimizer.zero_grad(set_to_none=True)

            out = model(X, y_arima=y_arima_step)  # [B,1,3,out_len]
            pred_3 = out[:, 0].permute(0, 2, 1).contiguous()  # [B,out_len,3]
            true_3 = Y  # [B,out_len,3]

            # 主损失：三指标 MAE 宏平均
            per_var_loss = []
            for i in range(3):
                per_var_loss.append(MAE_torch(pred_3[..., i], true_3[..., i]))
            loss_pred = torch.stack(per_var_loss).mean()

            loss = loss_pred
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            train_loss_pred_list.append(float(loss_pred.item()))
            train_pred_all.append(pred_3.detach().cpu())
            train_true_all.append(true_3.detach().cpu())

        train_pred_all = torch.cat(train_pred_all, dim=0)
        train_true_all = torch.cat(train_true_all, dim=0)
        train_per_var, train_avg = metric_3vars(train_pred_all, train_true_all, var_names)
        mtrain_loss = float(np.mean(train_loss_pred_list)) if len(train_loss_pred_list) > 0 else float("nan")

        # ------------------------
        # Val
        # ------------------------
        model.eval()
        val_pred_all, val_true_all = [], []
        val_loss_pred_list = []

        with torch.no_grad():
            for Xv, Yv, YAv in val_loader:
                Xv, Yv, YAv = Xv.to(device), Yv.to(device), YAv.to(device)

                if Xv.ndim == 3:
                    Xv = Xv.unsqueeze(-1)

                if args.output_len == 1:
                    y_arima_step_v = YAv[:, 0, :]  # [B,3]
                else:
                    y_arima_step_v = YAv.permute(0, 2, 1).contiguous()

                out = model(Xv, y_arima=y_arima_step_v)  # [B,1,3,out_len]
                pred_3v = out[:, 0].permute(0, 2, 1).contiguous()  # [B,out_len,3]
                true_3v = Yv

                per_var_loss = []
                for i in range(3):
                    per_var_loss.append(MAE_torch(pred_3v[..., i], true_3v[..., i]))
                loss_pred_v = torch.stack(per_var_loss).mean()

                val_loss_pred_list.append(float(loss_pred_v.item()))
                val_pred_all.append(pred_3v.cpu())
                val_true_all.append(true_3v.cpu())

        val_pred_all = torch.cat(val_pred_all, dim=0) if len(val_pred_all) > 0 else torch.empty(0)
        val_true_all = torch.cat(val_true_all, dim=0) if len(val_true_all) > 0 else torch.empty(0)

        val_per_var, val_avg = metric_3vars(val_pred_all, val_true_all, var_names)
        mvalid_loss = float(np.mean(val_loss_pred_list)) if len(val_loss_pred_list) > 0 else float("nan")

        ep_time = time.time() - ep_start

        # ------------------------
        # Print
        # ------------------------
        should_print = (epoch % args.print_every == 0) or (epoch == 1) or (epoch == args.epochs)
        if should_print:
            print(f"\nEpoch: {epoch:03d}/{args.epochs:03d} | Time: {ep_time:.2f}s")
            print(f"Train Loss(MAE-avg3): {mtrain_loss:.6f} | Valid Loss(MAE-avg3): {mvalid_loss:.6f}")

            print("Train Metrics (per variable):")
            for vn in var_names:
                mae, mape, rmse, wmape, r2 = train_per_var[vn]
                print(f"  [{vn:<6}] MAE:{mae:.6f} RMSE:{rmse:.6f} MAPE:{mape:.6f} WMAPE:{wmape:.6f} R2:{r2:.6f}")
            print("Train Metrics (AVG over 3 vars): "
                  f"MAE:{train_avg[0]:.6f} RMSE:{train_avg[2]:.6f} MAPE:{train_avg[1]:.6f} "
                  f"WMAPE:{train_avg[3]:.6f} R2:{train_avg[4]:.6f}")

            print("Valid Metrics (per variable):")
            for vn in var_names:
                mae, mape, rmse, wmape, r2 = val_per_var[vn]
                print(f"  [{vn:<6}] MAE:{mae:.6f} RMSE:{rmse:.6f} MAPE:{mape:.6f} WMAPE:{wmape:.6f} R2:{r2:.6f}")
            print("Valid Metrics (AVG over 3 vars): "
                  f"MAE:{val_avg[0]:.6f} RMSE:{val_avg[2]:.6f} MAPE:{val_avg[1]:.6f} "
                  f"WMAPE:{val_avg[3]:.6f} R2:{val_avg[4]:.6f}")

        # ------------------------
        # Save train log every epoch (csv)
        # ------------------------
        row = {
            "epoch": epoch,
            "epoch_time_sec": float(ep_time),
            "train_loss_mae_avg3": float(mtrain_loss),
            "valid_loss_mae_avg3": float(mvalid_loss),

            "train_avg_MAE": float(train_avg[0]), "train_avg_MAPE": float(train_avg[1]),
            "train_avg_RMSE": float(train_avg[2]),
            "train_avg_WMAPE": float(train_avg[3]), "train_avg_R2": float(train_avg[4]),

            "valid_avg_MAE": float(val_avg[0]), "valid_avg_MAPE": float(val_avg[1]),
            "valid_avg_RMSE": float(val_avg[2]),
            "valid_avg_WMAPE": float(val_avg[3]), "valid_avg_R2": float(val_avg[4]),

            "use_arima": int(bool(args.use_arima)),
            "arima_order": f"({args.arima_p},{args.arima_d},{args.arima_q})",
        }

        for vn in var_names:
            mae, mape, rmse, wmape, r2 = train_per_var[vn]
            row[f"train_{vn}_MAE"] = float(mae)
            row[f"train_{vn}_MAPE"] = float(mape)
            row[f"train_{vn}_RMSE"] = float(rmse)
            row[f"train_{vn}_WMAPE"] = float(wmape)
            row[f"train_{vn}_R2"] = float(r2)

            mae, mape, rmse, wmape, r2 = val_per_var[vn]
            row[f"valid_{vn}_MAE"] = float(mae)
            row[f"valid_{vn}_MAPE"] = float(mape)
            row[f"valid_{vn}_RMSE"] = float(rmse)
            row[f"valid_{vn}_WMAPE"] = float(wmape)
            row[f"valid_{vn}_R2"] = float(r2)

        result_rows.append(row)
        pd.DataFrame(result_rows).round(8).to_csv(train_csv_path, index=False)

        # ------------------------
        # Early stop
        # ------------------------
        early_stopping(mvalid_loss, model)

        if early_stopping.early_stop and epoch >= 50:
            print(f"Early stopping at epoch {epoch}")
            break

    # ============================================================
    # Test: load best model, save pred/real + save metrics
    #   ytrue 来自原始数据 scaled（未用 SG）
    # ============================================================
    best_path = os.path.join(args.save, args.data, "best_model.pth")
    if not os.path.exists(best_path):
        raise FileNotFoundError(f"best_model.pth not found at: {best_path}")

    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    outputs_scaled, reals_scaled = [], []
    with torch.no_grad():
        for Xt, Yt, YAt in test_loader:
            Xt, Yt, YAt = Xt.to(device), Yt.to(device), YAt.to(device)

            if Xt.ndim == 3:
                Xt = Xt.unsqueeze(-1)

            if args.output_len == 1:
                y_arima_step_t = YAt[:, 0, :]  # [B,3]
            else:
                y_arima_step_t = YAt.permute(0, 2, 1).contiguous()

            out = model(Xt, y_arima=y_arima_step_t)  # [B,1,3,out_len]
            pred_3 = out[:, 0].permute(0, 2, 1).contiguous()  # [B,out_len,3]

            outputs_scaled.append(pred_3.cpu())
            reals_scaled.append(Yt.cpu())

    yhat_scaled = torch.cat(outputs_scaled, dim=0)
    ytrue_scaled = torch.cat(reals_scaled, dim=0)

    def inverse_3vars(x_scaled_3: torch.Tensor) -> torch.Tensor:
        x_np = x_scaled_3.detach().cpu().numpy().astype(np.float32)
        orig_shape = x_np.shape
        x_flat = x_np.reshape(-1, 3)
        inv = scaler3.inverse_transform(x_flat)
        inv = inv.reshape(orig_shape)
        return torch.from_numpy(inv).float()

    yhat = inverse_3vars(yhat_scaled)
    ytrue = inverse_3vars(ytrue_scaled)

    # 保存预测与真实（逐 horizon）
    T, H = yhat.shape[0], yhat.shape[1]
    rows = []
    for t in range(T):
        for h in range(H):
            rows.append({
                "t": int(t),
                "horizon": int(h + 1),
                "DO_mgl_true": float(ytrue[t, h, 0]),
                "DO_mgl_pred": float(yhat[t, h, 0]),
                "pH_true": float(ytrue[t, h, 1]),
                "pH_pred": float(yhat[t, h, 1]),
                "Turb_true": float(ytrue[t, h, 2]),
                "Turb_pred": float(yhat[t, h, 2]),
            })

    output_dir = os.path.join(args.save, args.data)
    os.makedirs(output_dir, exist_ok=True)

    pred_real_path = os.path.join(output_dir, "pred_real_3vars.csv")
    pd.DataFrame(rows).to_csv(pred_real_path, index=False, encoding="utf-8-sig")
    print(f"\n✅ 测试集三指标真实值与预测值已保存到：{pred_real_path}")

    # 计算并打印测试指标
    test_per_var, test_avg = metric_3vars(yhat, ytrue, var_names)
    print("\n========== Test Results (All Horizons Combined) ==========")
    for vn in var_names:
        mae, mape, rmse, wmape, r2 = test_per_var[vn]
        print(f"[{vn:<6}] MAE:{mae:.6f} RMSE:{rmse:.6f} MAPE:{mape:.6f} WMAPE:{wmape:.6f} R2:{r2:.6f}")
    print("AVG over 3 vars: "
          f"MAE:{test_avg[0]:.6f} RMSE:{test_avg[2]:.6f} MAPE:{test_avg[1]:.6f} "
          f"WMAPE:{test_avg[3]:.6f} R2:{test_avg[4]:.6f}")

    # ------------------------
    # 保存测试指标到文件（csv + json）
    # ------------------------
    test_metrics = {
        "avg": {
            "MAE": float(test_avg[0]),
            "MAPE": float(test_avg[1]),
            "RMSE": float(test_avg[2]),
            "WMAPE": float(test_avg[3]),
            "R2": float(test_avg[4]),
        },
        "per_var": {}
    }
    for vn in var_names:
        mae, mape, rmse, wmape, r2 = test_per_var[vn]
        test_metrics["per_var"][vn] = {
            "MAE": float(mae),
            "MAPE": float(mape),
            "RMSE": float(rmse),
            "WMAPE": float(wmape),
            "R2": float(r2),
        }

    test_json_path = os.path.join(output_dir, "test_metrics.json")
    with open(test_json_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)

    test_csv_rows = []
    for vn in var_names:
        m = test_metrics["per_var"][vn]
        test_csv_rows.append({
            "var": vn,
            "MAE": m["MAE"],
            "MAPE": m["MAPE"],
            "RMSE": m["RMSE"],
            "WMAPE": m["WMAPE"],
            "R2": m["R2"],
        })
    test_csv_rows.append({
        "var": "AVG",
        "MAE": test_metrics["avg"]["MAE"],
        "MAPE": test_metrics["avg"]["MAPE"],
        "RMSE": test_metrics["avg"]["RMSE"],
        "WMAPE": test_metrics["avg"]["WMAPE"],
        "R2": test_metrics["avg"]["R2"],
    })
    test_csv_path = os.path.join(output_dir, "test_metrics.csv")
    pd.DataFrame(test_csv_rows).to_csv(test_csv_path, index=False, encoding="utf-8-sig")

    print(f"\n测试指标已保存：{test_csv_path}")
    print(f" 测试指标(JSON)已保存：{test_json_path}")


if __name__ == "__main__":
    t1 = time.time()
    main()
    t2 = time.time()
    print("Total time spent: {:.4f}".format(t2 - t1))
