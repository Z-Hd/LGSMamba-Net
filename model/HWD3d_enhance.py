import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

"""
3D Haar 小波下采样 (简化版)
- 固定 3D Haar 分解得到 8 子带: LLL (低频) + 7 个高频
- 始终对 7 个高频子带执行可学习软阈值去噪 (Soft Shrink)
- 不再包含双分支/锐化/动态开关接口
- 子带拼接后用 1×1×1 + IN3d + ReLU 压缩到 out_ch
"""

def _haar_filters_1d(dtype=torch.float32, device=None):
    s = sqrt(2.0)
    lo = torch.tensor([1.0 / s, 1.0 / s], dtype=dtype, device=device)
    hi = torch.tensor([-1.0 / s, 1.0 / s], dtype=dtype, device=device)
    return lo, hi

def _outer3(a, b, c):
    return torch.einsum('i,j,k->ijk', a, b, c)

def create_haar_filter_3d(in_ch: int, dtype=torch.float32, device=None):
    lo, hi = _haar_filters_1d(dtype=dtype, device=device)
    kernels = [
        _outer3(lo, lo, lo), _outer3(lo, lo, hi),
        _outer3(lo, hi, lo), _outer3(lo, hi, hi),
        _outer3(hi, lo, lo), _outer3(hi, lo, hi),
        _outer3(hi, hi, lo), _outer3(hi, hi, hi),
    ]
    dec = torch.stack(kernels, dim=0)[:, None]          # (8,1,2,2,2)
    dec = dec.repeat(in_ch, 1, 1, 1, 1).contiguous()    # (8*in_ch,1,2,2,2)
    return dec

class HWD3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, hf_k: int = 4):
        super().__init__()
        assert 1 <= hf_k <= 7, "hf_k must be in [1,7]"
        w_dec = create_haar_filter_3d(in_ch)
        self.register_buffer("w_dec", w_dec, persistent=False)
        self.hf_k = hf_k

        # 高频软阈值参数 (7 子带 × 1 标量) 可扩展为 (7,C,1,1,1)
        self.tau_hf = nn.Parameter(torch.full((7, 1, 1, 1), 0.05))

        # 高频子带优先压缩: 7C -> hf_k*C（每通道独立）
        self.hf_proj = nn.Conv3d(in_ch * 7, in_ch * hf_k, 1, groups=in_ch, bias=False)

        # 通道融合: (1 + hf_k)*C -> out_ch
        self.ch_proj = nn.Sequential(
            nn.Conv3d(in_ch * (1 + hf_k), out_ch, 1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _soft_shrink(x, tau):
        tau_pos = F.softplus(tau)
        return torch.sign(x) * F.relu(torch.abs(x) - tau_pos)

    def forward(self, x):
        B, C, D, H, W = x.shape
        if D % 2 or H % 2 or W % 2:
            x = F.pad(x, (0, W % 2, 0, H % 2, 0, D % 2), mode="replicate")

        y = F.conv3d(x, self.w_dec.to(x.dtype), stride=2, groups=C)  # (B,8C,...)
        Dh, Hh, Wh = y.shape[-3:]
        yv = y.view(B, C, 8, Dh, Hh, Wh)

        lll = yv[:, :, 0]                   # (B,C, ...)
        hfs = [yv[:, :, i] for i in range(1, 8)]  # 7 高频

        # 高频软阈值
        for i in range(7):
            hfs[i] = self._soft_shrink(hfs[i], self.tau_hf[i])

        # 拼接所有高频后做 7→hf_k 投影
        hf_cat = torch.cat(hfs, dim=1)          # (B,7C,...)
        hf_red = self.hf_proj(hf_cat)           # (B,hf_k*C,...)

        # 与低频拼接 → 通道融合
        feat = torch.cat([lll, hf_red], dim=1)  # (B,(1+hf_k)*C,...)
        return self.ch_proj(feat)

if __name__ == '__main__':
    blk = HWD3D(3, 6)
    inp = torch.randn(1, 3, 33, 65, 17)
    out = blk(inp)
    print(inp.shape, '->', out.shape)