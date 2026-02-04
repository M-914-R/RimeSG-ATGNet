import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft


# ------------------------------
# TimesNet2D Encoder Block (length-preserving)
# ------------------------------
class TimesBlock2D_Encoder(nn.Module):
    def __init__(self, hidden_dim: int, top_k: int = 2, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.top_k = max(1, int(top_k))

        blocks = []
        for _ in range(max(1, int(num_layers))):
            blocks += [
                nn.Conv2d(hidden_dim, 2 * hidden_dim, kernel_size=(1, 3), padding=(0, 1), groups=hidden_dim),
                nn.GLU(dim=1),
                nn.Conv2d(hidden_dim, 2 * hidden_dim, kernel_size=(3, 1), padding=(1, 0), groups=hidden_dim),
                nn.GLU(dim=1),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
                nn.Dropout(dropout),
            ]
        self.conv = nn.Sequential(*blocks)
        self.ln = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _fft_topk_period(x: torch.Tensor, k: int):
        # x: [B,L,H]
        xf = torch.fft.rfft(x, dim=1)                         # [B,F,H]
        freq_global = xf.abs().mean(dim=0).mean(dim=-1)       # [F]
        freq_global = freq_global.clone()
        if freq_global.numel() > 0:
            freq_global[0] = 0.0

        Freq = freq_global.shape[0]
        if Freq <= 1:
            return [], None

        kk = min(k, Freq - 1)
        cand = freq_global[1:]
        _, topi = torch.topk(cand, k=kk)
        freq_idx = topi + 1                                   # [kk]

        weights = xf.abs().mean(dim=-1)[:, freq_idx]           # [B,kk]
        weights = F.softmax(weights, dim=1)

        L = x.shape[1]
        periods = (L // torch.clamp(freq_idx, min=1)).clamp(min=1).detach().cpu().tolist()
        return periods, weights

    def forward(self, x: torch.Tensor):
        # x: [B,L,H]
        B, L, H = x.shape
        periods, weights = self._fft_topk_period(x, self.top_k)
        if len(periods) == 0:
            return self.ln(x)

        agg = 0.0
        for i, p in enumerate(periods):
            p = max(1, int(p))
            if L % p != 0:
                length = (L // p + 1) * p
                pad = torch.zeros(B, length - L, H, device=x.device, dtype=x.dtype)
                xt = torch.cat([x, pad], dim=1)
            else:
                length = L
                xt = x

            seg = length // p
            x2d = xt.view(B, seg, p, H).permute(0, 3, 1, 2).contiguous()  # [B,H,seg,p]
            y2d = self.conv(x2d)
            yt = y2d.permute(0, 2, 3, 1).contiguous().view(B, length, H)[:, :L, :]

            w = weights[:, i].view(B, 1, 1)
            agg = agg + yt * w

        return self.ln(x + agg)


# ------------------------------
# TimesNet context encoder (stacked TimesBlocks) -> context c_t
# ------------------------------
class TimesContextEncoder(nn.Module):
    """
    输入 x_h: [B,L,H] -> 输出 c: [B,L,H]
    """
    def __init__(self, hidden_dim: int, top_k: int, e_layers: int, times_num_layers: int, dropout: float):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TimesBlock2D_Encoder(hidden_dim, top_k=top_k, num_layers=times_num_layers, dropout=dropout)
            for _ in range(e_layers)
        ])
        # 控制 context 注入强度，初始小，避免“TimesNet 拖累 GRU”
        self.ctx_scale_raw = nn.Parameter(torch.tensor(-2.0))  # sigmoid≈0.12

    def forward(self, x_h: torch.Tensor):
        h = self.drop(x_h)
        for blk in self.blocks:
            h = blk(h)
            h = self.drop(h)
        scale = torch.sigmoid(self.ctx_scale_raw)
        return scale * h


# ------------------------------
# GRU Cell with TimesNet-conditioned gates
# ------------------------------
class TimesGRUCell(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        H = hidden_dim

        self.Wz = nn.Linear(H, H)
        self.Wr = nn.Linear(H, H)
        self.Wn = nn.Linear(H, H)

        self.Uz = nn.Linear(H, H, bias=False)
        self.Ur = nn.Linear(H, H, bias=False)
        self.Un = nn.Linear(H, H, bias=False)

        self.Cz = nn.Linear(H, H, bias=False)
        self.Cr = nn.Linear(H, H, bias=False)
        self.Cn = nn.Linear(H, H, bias=False)

        self.drop = nn.Dropout(dropout)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor, c_t: torch.Tensor):
        x_t = self.drop(x_t)
        c_t = self.drop(c_t)

        z = torch.sigmoid(self.Wz(x_t) + self.Uz(h_prev) + self.Cz(c_t))
        r = torch.sigmoid(self.Wr(x_t) + self.Ur(h_prev) + self.Cr(c_t))
        n = torch.tanh(   self.Wn(x_t) + self.Un(r * h_prev) + self.Cn(c_t))

        h = (1.0 - z) * h_prev + z * n
        return h


class TimesGRU(nn.Module):
    """
    x_h: [B,L,H], c: [B,L,H] -> h_seq: [B,L,H]
    """
    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.cell = TimesGRUCell(hidden_dim, dropout=dropout)

    def forward(self, x_h: torch.Tensor, c: torch.Tensor):
        B, L, H = x_h.shape
        h = torch.zeros(B, H, device=x_h.device, dtype=x_h.dtype)
        outs = []
        for t in range(L):
            h = self.cell(x_h[:, t, :], h, c[:, t, :])
            outs.append(h)
        return torch.stack(outs, dim=1)  # [B,L,H]


# ------------------------------
# Direct head (works for out_len=1 or >1)
# ------------------------------
class DirectMultiStepHead(nn.Module):
    def __init__(self, hidden_dim: int, num_nodes: int, input_len: int, output_len: int):
        super().__init__()
        self.to_nodes = nn.Linear(hidden_dim, num_nodes)
        self.time_proj = nn.Linear(input_len, output_len)

    def forward(self, x_h: torch.Tensor):
        # x_h: [B,L,H] -> [B,1,N,out_len]
        x_n = self.to_nodes(x_h)      # [B,L,N]
        x_n = x_n.permute(0, 2, 1)    # [B,N,L]
        y = self.time_proj(x_n)       # [B,N,out_len]
        return y.unsqueeze(1)


# ============================================================
# Final Model: HSTGNN (name unchanged)
#   ARIMA baseline + TimesNetGRU residual correction
# ============================================================
class HSTGNN(nn.Module):
    """
    输入:
      x: [B,L,N,1]  (scaled space)
    可选输入:
      y_arima: [B,N] 或 [B,1,N,1] 或 [B,N,out_len] 或 [B,1,N,out_len]  (scaled baseline)
    输出:
      y_hat: [B,1,N,out_len] (scaled) = y_arima + res_scale * delta
    """
    def __init__(
        self,
        num_nodes: int = 3,
        input_len: int = 12,
        hidden_dim: int = 64,
        output_len: int = 1,
        dropout: float = 0.1,
        # TimesNet context encoder
        top_k: int = 1,
        e_layers: int = 2,
        times_num_layers: int = 1,
        # ARIMA fusion config
        use_arima_in_encoder: bool = True,
        init_res_scale: float = -2.0,  # sigmoid ~ 0.12
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_len = input_len
        self.hidden_dim = hidden_dim
        self.output_len = output_len
        self.use_arima_in_encoder = bool(use_arima_in_encoder)

        in_dim = num_nodes * 2 if self.use_arima_in_encoder else num_nodes
        self.in_proj = nn.Linear(in_dim, hidden_dim)

        self.times_ctx = TimesContextEncoder(
            hidden_dim=hidden_dim,
            top_k=top_k,
            e_layers=e_layers,
            times_num_layers=times_num_layers,
            dropout=dropout,
        )

        self.gru = TimesGRU(hidden_dim=hidden_dim, dropout=dropout)
        self.drop = nn.Dropout(dropout)

        # 预测 residual（delta）
        self.head_delta = DirectMultiStepHead(hidden_dim, num_nodes, input_len, output_len)

        # residual 强度控制（训练初期更稳）
        self.res_scale_raw = nn.Parameter(torch.tensor(float(init_res_scale)))

    def _format_arima(self, y_arima: torch.Tensor, B: int, N: int, device, dtype):
        """
        统一 y_arima 为 [B,1,N,out_len]
        支持:
          [B,N]
          [B,1,N,1]
          [B,N,out_len]
          [B,1,N,out_len]
        """
        if y_arima is None:
            # 不提供 ARIMA baseline 时，baseline=0
            return torch.zeros(B, 1, N, self.output_len, device=device, dtype=dtype)

        ya = y_arima.to(device=device, dtype=dtype)

        if ya.ndim == 2:
            # [B,N] -> [B,1,N,1] -> repeat if needed
            ya = ya.unsqueeze(1).unsqueeze(-1)  # [B,1,N,1]
            if self.output_len > 1:
                ya = ya.repeat(1, 1, 1, self.output_len)
            return ya

        if ya.ndim == 3:
            # [B,N,out_len] -> [B,1,N,out_len]
            if ya.shape[0] != B or ya.shape[1] != N:
                raise RuntimeError(f"y_arima mismatch: got {ya.shape}, expect [B,N,out_len]")
            if ya.shape[2] != self.output_len:
                raise RuntimeError(f"y_arima out_len mismatch: got {ya.shape[2]} expect {self.output_len}")
            return ya.unsqueeze(1)

        if ya.ndim == 4:
            # [B,1,N,1/out_len]
            if ya.shape[0] != B or ya.shape[2] != N:
                raise RuntimeError(f"y_arima mismatch: got {ya.shape}, expect [B,1,N,*]")
            if ya.shape[3] == 1 and self.output_len > 1:
                ya = ya.repeat(1, 1, 1, self.output_len)
            if ya.shape[3] != self.output_len:
                raise RuntimeError(f"y_arima out_len mismatch: got {ya.shape[3]} expect {self.output_len}")
            return ya

        raise RuntimeError(f"Unsupported y_arima ndim={ya.ndim}, shape={ya.shape}")

    def forward(self, x: torch.Tensor, y_arima: torch.Tensor = None, **kwargs):
        B, L, N, Fin = x.shape
        if Fin != 1:
            raise RuntimeError(f"Expect last dim=1, but got {Fin}")
        if N != self.num_nodes:
            raise RuntimeError(f"N={N} but model.num_nodes={self.num_nodes}")
        if L != self.input_len:
            raise RuntimeError(f"Input length L={L} but model.input_len={self.input_len}")

        # baseline
        y_arima_4d = self._format_arima(y_arima, B, N, x.device, x.dtype)  # [B,1,N,out_len]

        x0 = x.squeeze(-1)  # [B,L,N]



        # encoder input: concat baseline (repeat along time) if enabled
        if self.use_arima_in_encoder:
            # 取 baseline 的第 1 个 horizon（对 out_len=1 就是唯一 horizon）
            ya_step0 = y_arima_4d[:, 0, :, 0]                 # [B,N]
            ya_rep = ya_step0.unsqueeze(1).repeat(1, L, 1)    # [B,L,N]
            x_in = torch.cat([x0, ya_rep], dim=-1)            # [B,L,2N]
        else:
            x_in = x0                                         # [B,L,N]

        x_h = self.in_proj(x_in)     # [B,L,H]
        c = self.times_ctx(x_h)      # [B,L,H]
        h_seq = self.gru(x_h, c)     # [B,L,H]
        h_seq = self.drop(h_seq)

        delta = self.head_delta(h_seq)  # [B,1,N,out_len]

        res_scale = torch.sigmoid(self.res_scale_raw)
        y_hat = y_arima_4d + res_scale * delta

        return y_hat
