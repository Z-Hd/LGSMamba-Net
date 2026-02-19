# Copyright (c) 2023, Tri Dao, Albert Gu.

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange, repeat

try:
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
except ImportError:
    causal_conv1d_fn, causal_conv1d_update = None

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, mamba_inner_fn, bimamba_inner_fn, mamba_inner_fn_no_out_proj
except ImportError:
    selective_scan_fn, mamba_inner_fn, bimamba_inner_fn, mamba_inner_fn_no_out_proj = None, None, None, None, None

try:
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update
except ImportError:
    selective_state_update = None

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


def pairwise_cos_sim(x1: torch.Tensor, x2: torch.Tensor):
    """Cosine similarity between centers and tokens."""
    x1 = F.normalize(x1, dim=-1)
    x2 = F.normalize(x2, dim=-1)
    return torch.matmul(x1, x2.transpose(-2, -1))


class LocalCluster2D(nn.Module):
    """2D LocalCluster from CCViM (for slice-wise processing)."""

    def __init__(self, dim, w_size=7, clusters=2):
        super().__init__()
        self.dim = dim
        self.w_size = w_size
        self.clusters = clusters

        self.centers_proposal = nn.AdaptiveAvgPool2d((clusters, clusters))
        self.sim_alpha = nn.Parameter(torch.ones(1))
        self.sim_beta = nn.Parameter(torch.zeros(1))

        # Feature/value branches (split channels)
        self.f = nn.Conv2d(dim // 2, dim // 16, kernel_size=1)
        self.v = nn.Conv2d(dim // 2, dim // 16, kernel_size=1)
        self.p = nn.Conv2d(dim // 16, dim, kernel_size=1)

    def cluster(self, f, v, Wg, Hg):
        """Core clustering logic."""
        bb, cc, ww, hh = f.shape

        # Generate centers via adaptive pooling
        centers = self.centers_proposal(f)  # (bb, cc, K, K)
        value_centers = rearrange(self.centers_proposal(v), 'b c w h -> b (w h) c')

        # Compute similarity: centers vs all tokens
        sim = torch.sigmoid(
            self.sim_beta + self.sim_alpha * pairwise_cos_sim(
                centers.reshape(bb, cc, -1).permute(0, 2, 1),  # (bb, K*K, cc)
                f.reshape(bb, cc, -1).permute(0, 2, 1)         # (bb, M, cc)
            )
        )  # (bb, K*K, M)

        # Winner-take-all assignment
        sim_max, sim_max_idx = sim.max(dim=1, keepdim=True)
        mask = torch.zeros_like(sim)
        mask.scatter_(1, sim_max_idx, 1.0)
        sim = sim * mask

        # Aggregate tokens to centers
        v2 = rearrange(v, 'b c w h -> b (w h) c')
        out = ((v2.unsqueeze(dim=1) * sim.unsqueeze(dim=-1)).sum(dim=2) + value_centers) / (
            sim.sum(dim=-1, keepdim=True) + 1.0
        )

        # Dispatch centers back to tokens
        out = (out.unsqueeze(dim=2) * sim.unsqueeze(dim=-1)).sum(dim=1)
        out = rearrange(out, "b (w h) c -> b c w h", w=ww)
        out = rearrange(out, "(b Wg Hg) e w h -> b e (Wg w) (Hg h)", Wg=Wg, Hg=Hg)
        return out

    def forward(self, x_in):
        """
        Args:
            x_in: (B, C, H, W) - single 2D slice
        Returns:
            out: (B, C, L) where L = H*W
        """
        x = rearrange(x_in, "b e (Wg w) (Hg h) -> (b Wg Hg) e w h",
                      Wg=self.w_size, Hg=self.w_size)

        x1, x2 = x.chunk(2, dim=1)
        f = self.f(x1)
        v = self.v(x2)
        out = self.cluster(f, v, self.w_size, self.w_size)
        out = self.p(out)
        return out.flatten(2)  # (B, C, L)


class LocalCluster3DSliceWise(nn.Module):
    """Apply 2D clustering per slice, with automatic padding."""

    def __init__(self, dim, w_size=7, clusters=2):
        super().__init__()
        self.w_size = w_size
        self.cluster_2d = LocalCluster2D(dim, w_size, clusters)

    def _pad_to_window(self, x):
        """Pad H,W to be divisible by w_size."""
        B, C, D, H, W = x.shape
        pad_h = (self.w_size - H % self.w_size) % self.w_size
        pad_w = (self.w_size - W % self.w_size) % self.w_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))  # (left,right,top,bottom)
        return x, (H, W)  # 返回原始H,W用于后续裁剪

    def forward(self, x):
        """
        Args:
            x: (B, C, D, H, W)
        Returns:
            (B, C, L) where L = D*H*W (original size)
        """
        B, C, D, H, W = x.shape
        x_pad, (orig_h, orig_w) = self._pad_to_window(x)
        _, _, _, H_pad, W_pad = x_pad.shape

        # Process each depth slice
        x_slices = rearrange(x_pad, 'b c d h w -> (b d) c h w')
        out_slices = self.cluster_2d(x_slices)  # (B*D, C, H_pad*W_pad)
        
        # Crop back to original spatial size
        out_slices = rearrange(out_slices, '(b d) c l -> b c d l', b=B, d=D)
        # 假设out_slices的l维度对应H_pad×W_pad的flatten,需要reshape后裁剪
        out_slices = rearrange(out_slices, 'b c d (h w) -> b c d h w', h=H_pad, w=W_pad)
        out_slices = out_slices[:, :, :, :orig_h, :orig_w]  # 裁剪到原始尺寸
        
        return out_slices.flatten(2)  # (B, C, D*H*W)


class LocalCluster3D(nn.Module):
    """Full 3D clustering with volumetric windows."""
    
    def __init__(self, dim, w_size=2, clusters=2):
        """
        Args:
            dim: 特征维度
            w_size: 3D 窗口大小（如 2 表示 2×2×2 窗口）
            clusters: 每个轴的聚类中心数（总中心数 = K³）
        """
        super().__init__()
        self.dim = dim
        self.w_size = w_size
        self.clusters = clusters
        
        # 3D 自适应池化生成 K³ 个中心
        self.centers_proposal = nn.AdaptiveAvgPool3d((clusters, clusters, clusters))
        self.sim_alpha = nn.Parameter(torch.ones(1))
        self.sim_beta = nn.Parameter(torch.zeros(1))
        
        # 3D 卷积投影
        self.f = nn.Conv3d(dim // 2, dim // 16, kernel_size=1)
        self.v = nn.Conv3d(dim // 2, dim // 16, kernel_size=1)
        self.p = nn.Conv3d(dim // 16, dim, kernel_size=1)
    
    def cluster(self, f, v, Dg, Wg, Hg):
        """3D clustering logic (与 2D 完全相同的逻辑，只是维度从 2D → 3D)."""
        bb, cc, dd, ww, hh = f.shape
        
        # 生成 K³ 个聚类中心
        centers = self.centers_proposal(f)  # (bb, cc, K, K, K)
        value_centers = rearrange(self.centers_proposal(v), 'b c d w h -> b (d w h) c')
        
        # 计算相似度：centers vs 所有 3D tokens
        sim = torch.sigmoid(
            self.sim_beta + self.sim_alpha * pairwise_cos_sim(
                centers.reshape(bb, cc, -1).permute(0, 2, 1),  # (bb, K³, cc)
                f.reshape(bb, cc, -1).permute(0, 2, 1)         # (bb, D*W*H, cc)
            )
        )  # (bb, K³, D*W*H)
        
        # Winner-take-all
        sim_max, sim_max_idx = sim.max(dim=1, keepdim=True)
        mask = torch.zeros_like(sim)
        mask.scatter_(1, sim_max_idx, 1.0)
        sim = sim * mask
        
        # 聚合 tokens → centers
        v2 = rearrange(v, 'b c d w h -> b (d w h) c')
        out = ((v2.unsqueeze(dim=1) * sim.unsqueeze(dim=-1)).sum(dim=2) + value_centers) / (
            sim.sum(dim=-1, keepdim=True) + 1.0
        )
        
        # Dispatch centers → tokens
        out = (out.unsqueeze(dim=2) * sim.unsqueeze(dim=-1)).sum(dim=1)
        out = rearrange(out, "b (d w h) c -> b c d w h", d=dd, w=ww, h=hh)
        out = rearrange(out, "(b Dg Wg Hg) e d w h -> b e (Dg d) (Wg w) (Hg h)", 
                        Dg=Dg, Wg=Wg, Hg=Hg)
        return out
    
    def forward(self, x_in):
        """
        Args:
            x_in: (B, C, D, H, W)
        Returns:
            out: (B, C, D*H*W)
        """
        # 窗口分割（3D）
        x = rearrange(x_in, "b e (Dg d) (Wg w) (Hg h) -> (b Dg Wg Hg) e d w h",
                      Dg=self.w_size, Wg=self.w_size, Hg=self.w_size)
        
        x1, x2 = x.chunk(2, dim=1)
        f = self.f(x1)
        v = self.v(x2)
        out = self.cluster(f, v, self.w_size, self.w_size, self.w_size)
        out = self.p(out)
        return out.flatten(2)  # (B, C, D*H*W)


class Mamba(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        use_fast_path=True,  # Fused kernel options
        layer_idx=None,
        device=None,
        dtype=None,
        bimamba_type="none",
        nslices=5
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx
        self.bimamba_type = bimamba_type
        self.nslices = nslices

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)

        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
        )

        self.activation = "silu"
        self.act = nn.SiLU()

        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(self.d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        self.dt_proj.bias._no_reinit = True

        # S4D real initialization
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))  # Keep in fp32
        self.D._no_weight_decay = True

        # bidirectional
        # assert bimamba_type == "v3cc"

        A_b = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_b_log = torch.log(A_b)  # Keep A_b_log in fp32
        self.A_b_log = nn.Parameter(A_b_log)
        self.A_b_log._no_weight_decay = True 

        self.conv1d_b = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
        )

        self.x_proj_b = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj_b = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        self.D_b = nn.Parameter(torch.ones(self.d_inner, device=device))  # Keep in fp32
        self.D_b._no_weight_decay = True

        # assert bimamba_type == "v3"
        # spatial
        A_s = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_s_log = torch.log(A_s)  # Keep A_b_log in fp32
        self.A_s_log = nn.Parameter(A_s_log)
        self.A_s_log._no_weight_decay = True 

        self.conv1d_s = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
        )

        self.x_proj_s = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj_s = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        self.D_s = nn.Parameter(torch.ones(self.d_inner, device=device))  # Keep in fp32
        self.D_s._no_weight_decay = True




        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

        # ------------------ Context Clustering params ------------------
        self.cc_K = 0
        self.token_shape = None
        self.patch_size = None
        self.cc_prototypes = None
        
        # Independent SSM params for clustering (like v3's three sets)
        self.conv1d_cc = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                   groups=self.d_inner, padding=d_conv - 1, 
                                   bias=conv_bias, **factory_kwargs)
        self.x_proj_cc = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, 
                                   bias=False, **factory_kwargs)
        self.dt_proj_cc = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
        
        A_cc = repeat(torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                      "n -> d n", d=self.d_inner).contiguous()
        self.A_cc_log = nn.Parameter(torch.log(A_cc))
        self.A_cc_log._no_weight_decay = True
        self.D_cc = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.D_cc._no_weight_decay = True
        # ---------------------------------------------------------------

    def forward(self, hidden_states, inference_params=None):
        """
        hidden_states: (B, L, D)
        Returns: same shape as hidden_states
        """
        batch, seqlen, dim = hidden_states.shape

        conv_state, ssm_state = None, None
        if inference_params is not None:
            conv_state, ssm_state = self._get_states_from_cache(inference_params, batch)
            if inference_params.seqlen_offset > 0:
                # The states are updated inplace
                out, _, _ = self.step(hidden_states, conv_state, ssm_state)
                return out

        # We do matmul and transpose BLH -> HBL at the same time
        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)
        # In the backward pass we write dx and dz next to each other to avoid torch.cat
        if self.use_fast_path and inference_params is None:  # Doesn't support outputting the states
            if self.bimamba_type == "v3":
                A_b = -torch.exp(self.A_b_log.float())
                out = mamba_inner_fn_no_out_proj(
                    xz,
                    self.conv1d.weight,
                    self.conv1d.bias,
                    self.x_proj.weight,
                    self.dt_proj.weight,
                    A,
                    None,  # input-dependent B
                    None,  # input-dependent C
                    self.D.float(),
                    delta_bias=self.dt_proj.bias.float(),
                    delta_softplus=True,
                )
                out_b = mamba_inner_fn_no_out_proj(
                    xz.flip([-1]),
                    self.conv1d_b.weight,
                    self.conv1d_b.bias,
                    self.x_proj_b.weight,
                    self.dt_proj_b.weight,
                    A_b,
                    None,
                    None,
                    self.D_b.float(),
                    delta_bias=self.dt_proj_b.bias.float(),
                    delta_softplus=True,
                )
                A_s = -torch.exp(self.A_s_log.float())

                xz_s = xz.chunk(self.nslices, dim=-1)
                xz_s = torch.stack(xz_s,dim=-1)
                xz_s = xz_s.flatten(-2)
                out_s = mamba_inner_fn_no_out_proj(
                    xz_s,
                    self.conv1d_s.weight,
                    self.conv1d_s.bias,
                    self.x_proj_s.weight,
                    self.dt_proj_s.weight,
                    A_s,
                    None,
                    None,
                    self.D_s.float(),
                    delta_bias=self.dt_proj_s.bias.float(),
                    delta_softplus=True,
                )
                out_s = out_s.reshape(batch,self.d_inner,seqlen//self.nslices,self.nslices).permute(0,1,3,2).flatten(-2)

                # F.linear(rearrange(out_z, "b d l -> b l d"), out_proj_weight, out_proj_bias)
                out = F.linear(rearrange(out + out_b.flip([-1]) + out_s, "b d l -> b l d"), self.out_proj.weight, self.out_proj.bias)
            elif self.bimamba_type == "v3cc":
                # Same three-way as v3
                A_b = -torch.exp(self.A_b_log.float())
                out = mamba_inner_fn_no_out_proj(
                    xz,
                    self.conv1d.weight,
                    self.conv1d.bias,
                    self.x_proj.weight,
                    self.dt_proj.weight,
                    A,
                    None,  # input-dependent B
                    None,  # input-dependent C
                    self.D.float(),
                    delta_bias=self.dt_proj.bias.float(),
                    delta_softplus=True,
                )
                out_b = mamba_inner_fn_no_out_proj(
                    xz.flip([-1]),
                    self.conv1d_b.weight,
                    self.conv1d_b.bias,
                    self.x_proj_b.weight,
                    self.dt_proj_b.weight,
                    A_b,
                    None,
                    None,
                    self.D_b.float(),
                    delta_bias=self.dt_proj_b.bias.float(),
                    delta_softplus=True,
                )
                # spatial / inter-slice
                A_s = -torch.exp(self.A_s_log.float())
                xz_s = xz.chunk(self.nslices, dim=-1)
                xz_s = torch.stack(xz_s, dim=-1).flatten(-2)
                out_s = mamba_inner_fn_no_out_proj(
                    xz_s,
                    self.conv1d_s.weight,
                    self.conv1d_s.bias,
                    self.x_proj_s.weight,
                    self.dt_proj_s.weight,
                    A_s,
                    None,
                    None,
                    self.D_s.float(),
                    delta_bias=self.dt_proj_s.bias.float(),
                    delta_softplus=True,
                )
                out_s = out_s.reshape(batch, self.d_inner, seqlen//self.nslices, self.nslices).permute(0,1,3,2).flatten(-2)

                # --- Clustering branch (using LocalCluster) ---
                out_cc_z = None
                if getattr(self, "cc_K", 0) and self.cc_K > 0:
                    
                    # Lazy init cluster module
                    if not hasattr(self, 'local_cluster'):
                        self.local_cluster = LocalCluster3DWithPadding(  # ← 完整 3D
                            dim=self.d_model, 
                            w_size=getattr(self, 'cc_win_size', 2),  # 建议用 2（8³ / 4 = 2）
                            clusters=self.cc_K
                        ).to(hidden_states.device)
                    
                    # 后续代码完全不变
                    B, L, Dm = hidden_states.shape
                    D, H, W = self.token_shape
                    x_grid = hidden_states.view(B, D, H, W, Dm).permute(0, 4, 1, 2, 3)
                    cluster_out = self.local_cluster(x_grid)  # (B, C, L)
                    
                    # Project via in_proj (需要先 reshape 成 2D)
                    # cluster_out: (B, Dm, L) -> reshape 为 (Dm, B*L) 以匹配 in_proj 的输入格式
                    cluster_out_2d = rearrange(cluster_out, "b d l -> d (b l)")  # (Dm, B*L)
                    xz_cc = self.in_proj.weight @ cluster_out_2d  # (d_inner*2, B*L)
                    xz_cc = rearrange(xz_cc, "d (b l) -> b d l", l=L, b=B)  # (B, d_inner*2, L)
                    if self.in_proj.bias is not None:
                        xz_cc = xz_cc + rearrange(self.in_proj.bias.to(dtype=xz_cc.dtype), "d -> d 1")
                    
                    A_cc = -torch.exp(self.A_cc_log.float())
                    out_cc_z = mamba_inner_fn_no_out_proj(xz_cc, self.conv1d_cc.weight, self.conv1d_cc.bias,
                                                           self.x_proj_cc.weight, self.dt_proj_cc.weight, A_cc,
                                                           None, None, self.D_cc.float(),
                                                           delta_bias=self.dt_proj_cc.bias.float(), delta_softplus=True)
                
                # Fuse
                total_z = out + out_b.flip([-1]) + out_s + (out_cc_z if isinstance(out_cc_z, torch.Tensor) else 0)
                out = F.linear(rearrange(total_z, "b d l -> b l d"), self.out_proj.weight, self.out_proj.bias)
            elif self.bimamba_type == "v2":
                A_b = -torch.exp(self.A_b_log.float())
                out = mamba_inner_fn_no_out_proj(
                    xz,
                    self.conv1d.weight,
                    self.conv1d.bias,
                    self.x_proj.weight,
                    self.dt_proj.weight,
                    A,
                    None,  # input-dependent B
                    None,  # input-dependent C
                    self.D.float(),
                    delta_bias=self.dt_proj.bias.float(),
                    delta_softplus=True,
                )
                out_b = mamba_inner_fn_no_out_proj(
                    xz.flip([-1]),
                    self.conv1d_b.weight,
                    self.conv1d_b.bias,
                    self.x_proj_b.weight,
                    self.dt_proj_b.weight,
                    A_b,
                    None,
                    None,
                    self.D_b.float(),
                    delta_bias=self.dt_proj_b.bias.float(),
                    delta_softplus=True,
                )
                # F.linear(rearrange(out_z, "b d l -> b l d"), out_proj_weight, out_proj_bias)
                out = F.linear(rearrange(out + out_b.flip([-1]), "b d l -> b l d"), self.out_proj.weight, self.out_proj.bias)
            else:
                out = mamba_inner_fn(
                    xz,
                    self.conv1d.weight,
                    self.conv1d.bias,
                    self.x_proj.weight,
                    self.dt_proj.weight,
                    self.out_proj.weight,
                    self.out_proj.bias,
                    A,
                    None,  # input-dependent B
                    None,  # input-dependent C
                    self.D.float(),
                    delta_bias=self.dt_proj.bias.float(),
                    delta_softplus=True,
                )
        else:
            x, z = xz.chunk(2, dim=1)
            # Compute short convolution
            if conv_state is not None:
                conv_state.copy_(x[:, :, -self.d_conv :])  # Update state (B D W)
            if causal_conv1d_fn is None:
                x = self.act(self.conv1d(x)[..., :seqlen])
            else:
                assert self.activation in ["silu", "swish"]
                x = causal_conv1d_fn(
                    x,
                    rearrange(self.conv1d.weight, "d 1 w -> d w"),
                    self.conv1d.bias,
                    self.activation,
                )

            # We're careful here about the layout, to avoid extra transposes.
            # We want dt to have d as the slowest moving dimension
            # and L as the fastest moving dimension, since those are what the ssm_scan kernel expects.
            x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))  # (bl d)
            dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt = self.dt_proj.weight @ dt.t()
            dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
            B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
            C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
            assert self.activation in ["silu", "swish"]
            y = selective_scan_fn(
                x,
                dt,
                A,
                B,
                C,
                self.D.float(),
                z=z,
                delta_bias=self.dt_proj.bias.float(),
                delta_softplus=True,
                return_last_state=ssm_state is not None,
            )
            if ssm_state is not None:
                y, last_state = y
                ssm_state.copy_(last_state)
            y = rearrange(y, "b d l -> b l d")
            out = self.out_proj(y)
        return out

    def step(self, hidden_states, conv_state, ssm_state):
        dtype = hidden_states.dtype
        assert hidden_states.shape[1] == 1, "Only support decoding with 1 token at a time for now"
        xz = self.in_proj(hidden_states.squeeze(1))  # (B 2D)
        x, z = xz.chunk(2, dim=-1)  # (B D)

        # Conv step
        if causal_conv1d_update is None:
            conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))  # Update state (B D W)
            conv_state[:, :, -1] = x
            x = torch.sum(conv_state * rearrange(self.conv1d.weight, "d 1 w -> d w"), dim=-1)  # (B D)
            if self.conv1d.bias is not None:
                x = x + self.conv1d.bias
            x = self.act(x).to(dtype=dtype)
        else:
            x = causal_conv1d_update(
                x,
                conv_state,
                rearrange(self.conv1d.weight, "d 1 w -> d w"),
                self.conv1d.bias,
                self.activation,
            )

        x_db = self.x_proj(x)  # (B dt_rank+2*d_state)
        dt, B, C = torch.split(x_db, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        # Don't add dt_bias here
        dt = F.linear(dt, self.dt_proj.weight)  # (B d_inner)
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

        # SSM step
        if selective_state_update is None:
            # Discretize A and B
            dt = F.softplus(dt + self.dt_proj.bias.to(dtype=dt.dtype))
            dA = torch.exp(torch.einsum("bd,dn->bdn", dt, A))
            dB = torch.einsum("bd,bn->bdn", dt, B)
            ssm_state.copy_(ssm_state * dA + rearrange(x, "b d -> b d 1") * dB)
            y = torch.einsum("bdn,bn->bd", ssm_state.to(dtype), C)
            y = y + self.D.to(dtype) * x
            y = y * self.act(z)  # (B D)
        else:
            y = selective_state_update(
                ssm_state, x, dt, A, B, C, self.D, z=z, dt_bias=self.dt_proj.bias, dt_softplus=True
            )

        out = self.out_proj(y)
        return out.unsqueeze(1), conv_state, ssm_state

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.out_proj.weight.device
        conv_dtype = self.conv1d.weight.dtype if dtype is None else dtype
        conv_state = torch.zeros(
            batch_size, self.d_model * self.expand, self.d_conv, device=device, dtype=conv_dtype
        )
        ssm_dtype = self.dt_proj.weight.dtype if dtype is None else dtype
        # ssm_dtype = torch.float32
        ssm_state = torch.zeros(
            batch_size, self.d_model * self.expand, self.d_state, device=device, dtype=ssm_dtype
        )
        return conv_state, ssm_state

    def _get_states_from_cache(self, inference_params, batch_size, initialize_states=False):
        assert self.layer_idx is not None
        if self.layer_idx not in inference_params.key_value_memory_dict:
            batch_shape = (batch_size,)
            conv_state = torch.zeros(
                batch_size,
                self.d_model * self.expand,
                self.d_conv,
                device=self.conv1d.weight.device,
                dtype=self.conv1d.weight.dtype,
            )
            ssm_state = torch.zeros(
                batch_size,
                self.d_model * self.expand,
                self.d_state,
                device=self.dt_proj.weight.device,
                dtype=self.dt_proj.weight.dtype,
                # dtype=torch.float32,
            )
            inference_params.key_value_memory_dict[self.layer_idx] = (conv_state, ssm_state)
        else:
            conv_state, ssm_state = inference_params.key_value_memory_dict[self.layer_idx]
            # TODO: What if batch size changes between generation, and we reuse the same states?
            if initialize_states:
                conv_state.zero_()
                ssm_state.zero_()
        return conv_state, ssm_state


class Block(nn.Module):
    def __init__(
        self, dim, mixer_cls, norm_cls=nn.LayerNorm, fused_add_norm=False, residual_in_fp32=False
    ):
        """
        Simple block wrapping a mixer class with LayerNorm/RMSNorm and residual connection"

        This Block has a slightly different structure compared to a regular
        prenorm Transformer block.
        The standard block is: LN -> MHA/MLP -> Add.
        [Ref: https://arxiv.org/abs/2002.04745]
        Here we have: Add -> LN -> Mixer, returning both
        the hidden_states (output of the mixer) and the residual.
        This is purely for performance reasons, as we can fuse add and LayerNorm.
        The residual needs to be provided (except for the very first block).
        """
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(
                self.norm, (nn.LayerNorm, RMSNorm)
            ), "Only LayerNorm and RMSNorm are supported for fused_add_norm"

    def forward(
        self, hidden_states: Tensor, residual: Optional[Tensor] = None, inference_params=None
    ):
        r"""Pass the input through the encoder layer.

        Args:
            hidden_states: the sequence to the encoder layer (required).
            residual: hidden_states = Mixer(LN(residual))
        """
        if not self.fused_add_norm:
            residual = (hidden_states + residual) if residual is not None else hidden_states
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) else layer_norm_fn
            hidden_states, residual = fused_add_norm_fn(
                hidden_states,
                self.norm.weight,
                self.norm.bias,
                residual=residual,
                prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
                eps=self.norm.eps,
            )
        hidden_states = self.mixer(hidden_states, inference_params=inference_params)
        return hidden_states, residual

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)


class LocalCluster3DWithPadding(nn.Module):
    """3D clustering with auto-padding for any spatial size."""
    
    def __init__(self, dim, w_size=2, clusters=2):
        super().__init__()
        self.w_size = w_size
        self.cluster_3d = LocalCluster3D(dim, w_size, clusters)
    
    def _pad_to_window(self, x):
        """Pad D,H,W to be divisible by w_size."""
        B, C, D, H, W = x.shape
        pad_d = (self.w_size - D % self.w_size) % self.w_size
        pad_h = (self.w_size - H % self.w_size) % self.w_size
        pad_w = (self.w_size - W % self.w_size) % self.w_size
        if pad_d or pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))  # (front,back,top,bottom,left,right)
        return x, (D, H, W)
    
    def forward(self, x):
        """
        Args:
            x: (B, C, D, H, W)
        Returns:
            (B, C, D*H*W) - original size
        """
        B, C, D, H, W = x.shape
        x_pad, (orig_d, orig_h, orig_w) = self._pad_to_window(x)
        _, _, D_pad, H_pad, W_pad = x_pad.shape
        
        # 3D 聚类
        out = self.cluster_3d(x_pad)  # (B, C, D_pad*H_pad*W_pad)
        
        # Crop 回原始尺寸
        out = rearrange(out, 'b c (d h w) -> b c d h w', d=D_pad, h=H_pad, w=W_pad)
        out = out[:, :, :orig_d, :orig_h, :orig_w]
        return out.flatten(2)
