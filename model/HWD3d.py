import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

"""
论文地址：https://www.sciencedirect.com/science/article/pii/S0031320323005174
论文题目：Haar wavelet downsampling: A simple but effective downsampling module for semantic segmentation
中文题目：Haar小波下采样：一个简单但有效的语义分割下采样模块

本文件：完全仿照 2D HWD 的写法，改成 3D 版本（真 3D-DWT）
- 3D Haar 小波分解 -> 得到 8 个子带 (LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH)
- 按通道拼接为 8*C
- 1×1×1 卷积 + BN3d + ReLU
"""

def _haar_filters_1d(dtype=torch.float32, device=None):
    s = sqrt(2.0)
    lo = torch.tensor([1.0 / s, 1.0 / s], dtype=dtype, device=device)   # 低通
    hi = torch.tensor([-1.0 / s, 1.0 / s], dtype=dtype, device=device)  # 高通
    return lo, hi

def _outer3(a, b, c):
    # 1D -> 3D 外积核，得到 (2,2,2)
    return torch.einsum('i,j,k->ijk', a, b, c)

def create_haar_filter_3d(in_ch: int, dtype=torch.float32, device=None):
    """
    返回 3D-DWT 分解滤波器:
    形状 (8*in_ch, 1, 2, 2, 2)，用于 F.conv3d(x, w_dec, stride=2, groups=in_ch)
    """
    lo, hi = _haar_filters_1d(dtype=dtype, device=device)
    kernels = [
        _outer3(lo, lo, lo), _outer3(lo, lo, hi),
        _outer3(lo, hi, lo), _outer3(lo, hi, hi),
        _outer3(hi, lo, lo), _outer3(hi, lo, hi),
        _outer3(hi, hi, lo), _outer3(hi, hi, hi),
    ]  # 8 个 3D 核 (2,2,2)
    dec = torch.stack(kernels, dim=0)[:, None]               # (8,1,2,2,2)
    dec = dec.repeat(in_ch, 1, 1, 1, 1).contiguous()         # (8*in_ch,1,2,2,2)
    return dec

class HWD3D(nn.Module):
    # 初始化函数（与 2D HWD 对齐：DWT + ConvBNReLU）
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        # 3D Haar 分解滤波器（替代 2D 的 DWTForward）
        w_dec = create_haar_filter_3d(in_ch)
        self.register_buffer("w_dec", w_dec, persistent=False)  # (8*C,1,2,2,2)

        # 1×1×1 Conv + IN3d + ReLU，与 2D 版本一致
        self.conv_bn_relu = nn.Sequential(
            nn.Conv3d(in_ch * 8, out_ch, kernel_size=1, stride=1, padding=0),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.ReLU(inplace=True),
        )

    # 前向传播函数
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入:  x ∈ R^{B,C,D,H,W}
        输出:  y ∈ R^{B,out_ch, D/2, H/2, W/2}
        """
        B, C, D, H, W = x.shape
        # 模拟 2D DWTForward(mode='zero') 的边界策略：右侧零填充到偶数尺寸
        pad_d = D % 2
        pad_h = H % 2
        pad_w = W % 2
        if pad_d or pad_h or pad_w:
            # 复制边界，避免引入0值边界伪影
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d), mode="replicate")

        # 3D-DWT 分解：得到 8 个子带（按通道堆叠）
        y = F.conv3d(x, self.w_dec.to(x.dtype), stride=2, groups=C)  # 匹配AMP下dtype

        # 与 2D 版本一致：将各子带沿通道拼接（这里已是通道堆叠，以下仅显式重排，便于理解）
        Dh, Hh, Wh = y.shape[-3:]
        yv = y.view(B, C, 8, Dh, Hh, Wh)  # (B,C,8,Dh,Hh,Wh)
        # 子带按顺序取出（8 个）
        y_LLL = yv[:, :, 0, ...]
        y_LLH = yv[:, :, 1, ...]
        y_LHL = yv[:, :, 2, ...]
        y_LHH = yv[:, :, 3, ...]
        y_HLL = yv[:, :, 4, ...]
        y_HLH = yv[:, :, 5, ...]
        y_HHL = yv[:, :, 6, ...]
        y_HHH = yv[:, :, 7, ...]
        # 沿通道拼接 -> (B, 8*C, Dh, Hh, Wh)
        y_cat = torch.cat([y_LLL, y_LLH, y_LHL, y_LHH, y_HLL, y_HLH, y_HHL, y_HHH], dim=1)

        # 1×1×1 卷积 + BN + ReLU
        out = self.conv_bn_relu(y_cat)
        return out

# import torch
# import torch.nn as nn
# from .DWT_IDWT_layer import DWT_3D

# class HWD3D(nn.Module):
#     def __init__(self, in_ch: int, out_ch: int, wave: str = 'haar'):
#         super().__init__()
#         self.dwt3d = DWT_3D(wave)  # 直接复用矩阵式 DWT_3D
#         self.conv_bn_relu = nn.Sequential(
#             nn.Conv3d(in_ch * 8, out_ch, kernel_size=1, stride=1, padding=0),
#             nn.BatchNorm3d(out_ch),
#             nn.ReLU(inplace=True),
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # DWT_3D 返回 8 个子带: 每个 (B,C,D/2,H/2,W/2)
#         LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH = self.dwt3d(x)
#         y = torch.cat([LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH], dim=1)  # (B,8C,D/2,H/2,W/2)
#         return self.conv_bn_relu(y)


# 主程序入口（简单自测）
if __name__ == '__main__':
    block = HWD3D(in_ch=3, out_ch=3)
    x = torch.rand(1, 3, 33, 65, 17)  # 支持奇数尺寸，右侧补零
    y = block(x)
    print('input :', x.size())
    print('output:', y.size())  # (1,3,17,33,9) 或按偶数补齐的整半