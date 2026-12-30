# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations
import torch.nn as nn
import torch 
from functools import partial

from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock
from mamba_ssm.modules.mamba_simple import Mamba, LocalCluster3DWithPadding
import torch.nn.functional as F 
from model.HWD3d_enhance import HWD3D

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None, None] * x + self.bias[:, None, None, None]

            return x

class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, num_slices=None,
                 use_cc=False, cc_K=2, cc_win_size=7):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            bimamba_type="v3cc" if use_cc else "v3",
            nslices=num_slices,
        )
        if use_cc:
            self.mamba.cc_K = cc_K
            self.mamba.cc_win_size = cc_win_size
            # Register trainable clustering weights before SGD and checkpoint loading.
            if cc_K > 0:
                self.mamba.local_cluster = LocalCluster3DWithPadding(
                    dim=dim, w_size=cc_win_size, clusters=cc_K
                )
        
    def forward(self, x):
        B, C = x.shape[:2]
        x_skip = x
        assert C == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        
        # Provide spatial layout for clustering
        if hasattr(self.mamba, 'cc_K') and self.mamba.cc_K > 0:
            self.mamba.token_shape = img_dims  # (D, H, W)
        
        x_mamba = self.mamba(x_norm)

        out = x_mamba.transpose(-1, -2).reshape(B, C, *img_dims)
        out = out + x_skip
        
        return out
    
class MlpChannel(nn.Module):
    def __init__(self,hidden_size, mlp_dim, ):
        super().__init__()
        self.fc1 = nn.Conv3d(hidden_size, mlp_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(mlp_dim, hidden_size, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x

class GSC(nn.Module):
    def __init__(self, in_channles) -> None:
        super().__init__()
        c = in_channles
        bc = max(1, c // 4)

        self.branch1 = nn.Sequential(
            nn.InstanceNorm3d(c),
            nn.Conv3d(c, bc, 1, 1, 0),
            nn.GELU(),
        )
        self.branch3 = nn.Sequential(
            nn.InstanceNorm3d(c),
            nn.Conv3d(c, bc, 3, 1, 1),
            nn.GELU(),
        )
        self.branch5 = nn.Sequential(
            nn.InstanceNorm3d(c),
            nn.Conv3d(c, bc, 3, 1, 2, dilation=2),
            nn.GELU(),
        )
        self.branch7 = nn.Sequential(
            nn.InstanceNorm3d(c),
            nn.Conv3d(c, bc, 3, 1, 3, dilation=3),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(bc * 4, c, 1, 1, 0),
            nn.InstanceNorm3d(c),
            nn.GELU(),
        )

        self.gate = nn.Sequential(
            nn.InstanceNorm3d(c),
            nn.Conv3d(c, c, 1, 1, 0),
            nn.Sigmoid(),
        )

        self.proj = nn.Sequential(
            nn.Conv3d(c, c, 1, 1, 0),
            nn.InstanceNorm3d(c),
            nn.GELU(),
        )

    def forward(self, x):
        x_res = x
        x_ms = torch.cat([
            self.branch1(x),
            self.branch3(x),
            self.branch5(x),
            self.branch7(x),
        ], dim=1)
        x_ms = self.fuse(x_ms)

        gate = self.gate(x)
        x = x_ms * gate

        x = self.proj(x)
        
        return x + x_res

class MambaEncoder(nn.Module):
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[48, 96, 192, 384],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3],
                 use_cc_stages=[False, False, False, True], 
                 cc_K=2, 
                 cc_win_sizes=[8, 4, 2, 2]):  # 每阶段窗口尺寸
        """
        Args:
            use_cc_stages: list of 4 bools, whether to enable clustering in each stage.
            cc_K: number of cluster centers per axis (2 for c2, 5 for c5).
            cc_win_size: window size for LocalCluster (must divide H/W at each stage).
        """
        super().__init__()

        # ----- Downsample layers (Hybrid stem + HWD3D for all later downsamples) -----        
        self.downsample_layers = nn.ModuleList()
        # Hybrid stem: conv7x7x7 s=1 -> IN -> ReLU -> HWD3D(dims[0] -> dims[0], /2)
        stem = nn.Sequential(
            nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=1, padding=3),
            HWD3D(dims[0], dims[0]),
        )
        self.downsample_layers.append(stem)
        # Stages 1..3: use HWD3D for downsampling dims[i] -> dims[i+1]
        for i in range(3):
            downsample_layer = HWD3D(dims[i], dims[i + 1])
            self.downsample_layers.append(downsample_layer)

        # ----- Original GSCs (unchanged) -----
        self.gscs = nn.ModuleList()
        for i in range(4):
            gsc = GSC(dims[i])
            self.gscs.append(gsc)

        # ----- Mamba stages (add clustering conditionally) -----
        self.stages = nn.ModuleList()
        num_slices_list = [64, 32, 16, 8]
        cur = 0
        
        print("=" * 60)
        print("[MambaEncoder] Clustering Configuration:")
        print(f"  use_cc_stages: {use_cc_stages}")
        print("=" * 60)
        
        # 构建阶段时传入对应窗口大小
        for i in range(4):
            use_cc = use_cc_stages[i]
            win_size = cc_win_sizes[i] if use_cc else 7
            stage = nn.Sequential(
                *[MambaLayer(dim=dims[i], num_slices=num_slices_list[i],
                             use_cc=use_cc, cc_K=cc_K, cc_win_size=win_size) 
                  for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.out_indices = out_indices

        # ----- Original MLPs and norms (unchanged) -----
        self.mlps = nn.ModuleList()
        for i_layer in range(4):
            layer = nn.InstanceNorm3d(dims[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)
            self.mlps.append(MlpChannel(dims[i_layer], 2 * dims[i_layer]))
    
    def forward_features(self, x):
        outs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.gscs[i](x)
            x = self.stages[i](x)

            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                x_out = norm_layer(x)
                x_out = self.mlps[i](x_out)
                outs.append(x_out)

        return tuple(outs)

    def forward(self, x):
        x = self.forward_features(x)
        return x

class LGSMambaNet(nn.Module):
    def __init__(
        self,
        in_chans=1,
        out_chans=13,
        depths=[2, 2, 2, 2],
        feat_size=[48, 96, 192, 384],
        drop_path_rate=0,
        layer_scale_init_value=1e-6,
        hidden_size: int = 768,
        norm_name = "instance",
        conv_block: bool = True,
        res_block: bool = True,
        spatial_dims=3,
        use_cc_stages=[True, True, True, True],  # NEW: clustering config
        cc_K=2,
        cc_win_sizes=[8, 4, 2, 2],
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.depths = depths
        self.drop_path_rate = drop_path_rate
        self.feat_size = feat_size
        self.layer_scale_init_value = layer_scale_init_value
        self.spatial_dims = spatial_dims

        # ----- Pass clustering config to encoder -----
        self.vit = MambaEncoder(in_chans, 
                                depths=depths,
                                dims=feat_size,
                                drop_path_rate=drop_path_rate,
                                layer_scale_init_value=layer_scale_init_value,
                                use_cc_stages=use_cc_stages,
                                cc_K=cc_K,
                                cc_win_sizes=cc_win_sizes,
                              )

        # ----- All original encoder/decoder blocks (unchanged) -----
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.in_chans,
            out_channels=self.feat_size[0],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[0],
            out_channels=self.feat_size[1],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder3 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[1],
            out_channels=self.feat_size[2],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder4 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[2],
            out_channels=self.feat_size[3],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )

        self.encoder5 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[3],
            out_channels=self.hidden_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )

        self.decoder5 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.hidden_size,
            out_channels=self.feat_size[3],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[3],
            out_channels=self.feat_size[2],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[2],
            out_channels=self.feat_size[1],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[1],
            out_channels=self.feat_size[0],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[0],
            out_channels=self.feat_size[0],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.out = UnetOutBlock(spatial_dims=spatial_dims, in_channels=48, out_channels=self.out_chans)

    def proj_feat(self, x):
        new_view = [x.size(0)] + self.proj_view_shape
        x = x.view(new_view)
        x = x.permute(self.proj_axes).contiguous()
        return x

    def forward(self, x_in):
        outs = self.vit(x_in)
        enc1 = self.encoder1(x_in)
        x2 = outs[0]
        enc2 = self.encoder2(x2)
        x3 = outs[1]
        enc3 = self.encoder3(x3)
        x4 = outs[2]
        enc4 = self.encoder4(x4)
        enc_hidden = self.encoder5(outs[3])
        dec3 = self.decoder5(enc_hidden, enc4)
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        out = self.decoder1(dec0)
                
        return self.out(out)

