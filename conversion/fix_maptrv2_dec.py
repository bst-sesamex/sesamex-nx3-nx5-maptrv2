import os, sys
sys.path.insert(0, './work/bev_ws/MapTR-maptrv2')
import torch
import torch.nn as nn
import projects.mmdet3d_plugin
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d.models import build_model
from bst_api import (
    feed_weight, export_to_onnx,
    BST_CustomMSDeformableAttention, BST_FFN, BST_LayerNorm,
)

cfg = Config.fromfile('./work/bev_ws/MapTR-maptrv2/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
ori_m = build_model(cfg.model)
load_checkpoint(ori_m, './work/pretrained/78_maptrv2/maptrv2_nusc_r50_24e.pth', map_location='cpu')
ori_m.eval()

class Batch1MHA4D(nn.Module):
    '''4D batch=1 grouped multi-head attention using 1x1 Conv2d.'''
    def __init__(self, ori_mha, group_dim, seq_len, transpose_hw=False):
        super().__init__()
        self.dim = ori_mha.embed_dims
        self.num_heads = ori_mha.num_heads
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.G = group_dim
        self.L = seq_len
        self.transpose_hw = transpose_hw
        # PyTorch nn.MultiheadAttention packed in_proj_weight (3*dim, dim) + in_proj_bias (3*dim)
        mha = ori_mha.attn
        self.qkv = nn.Conv2d(self.dim, 3 * self.dim, 1, bias=True)
        self.qkv.weight.data.copy_(mha.in_proj_weight.data.view(3 * self.dim, self.dim, 1, 1))
        self.qkv.bias.data.copy_(mha.in_proj_bias.data)
        self.out_proj = nn.Conv2d(self.dim, self.dim, 1, bias=True)
        self.out_proj.weight.data.copy_(mha.out_proj.weight.data.view(self.dim, self.dim, 1, 1))
        self.out_proj.bias.data.copy_(mha.out_proj.bias.data)

    def forward(self, query, query_pos, identity):
        # query, query_pos: [1, 256, 50, 20]
        x = query + query_pos
        qkv = self.qkv(x)  # [1, 768, 50, 20]
        q, k, v = torch.split(qkv, self.dim, dim=1)
        if not self.transpose_hw:
            # Pure 4D: [1, 256, 50, 20] -> [1, 20, 256, 50] -> [1, 160, 32, 50]
            q = q.permute(0, 3, 1, 2).reshape(1, self.G * self.num_heads, self.head_dim, self.L).permute(0, 1, 3, 2)
            k = k.permute(0, 3, 1, 2).reshape(1, self.G * self.num_heads, self.head_dim, self.L)
            v = v.permute(0, 3, 1, 2).reshape(1, self.G * self.num_heads, self.head_dim, self.L).permute(0, 1, 3, 2)
            attn = torch.softmax(torch.matmul(q, k) * self.scale, dim=-1)
            out = torch.matmul(attn, v)  # [1, 160, 50, 32]
            out = out.permute(0, 1, 3, 2).reshape(1, self.G, self.dim, self.L).permute(0, 2, 3, 1)
        else:
            # Pure 4D: [1, 256, 50, 20] -> [1, 50, 256, 20] -> [1, 400, 32, 20]
            q = q.permute(0, 2, 1, 3).reshape(1, self.G * self.num_heads, self.head_dim, self.L).permute(0, 1, 3, 2)
            k = k.permute(0, 2, 1, 3).reshape(1, self.G * self.num_heads, self.head_dim, self.L)
            v = v.permute(0, 2, 1, 3).reshape(1, self.G * self.num_heads, self.head_dim, self.L).permute(0, 1, 3, 2)
            attn = torch.softmax(torch.matmul(q, k) * self.scale, dim=-1)
            out = torch.matmul(attn, v)  # [1, 400, 20, 32]
            out = out.permute(0, 1, 3, 2).reshape(1, self.G, self.dim, self.L).permute(0, 2, 1, 3)
        return identity + self.out_proj(out)

class BST_MapTRDecoderLayerB1(nn.Module):
    def __init__(self, ori_layer):
        super().__init__()
        self.attn0 = Batch1MHA4D(ori_layer.attentions[0], group_dim=20, seq_len=50, transpose_hw=False)
        self.attn1 = Batch1MHA4D(ori_layer.attentions[1], group_dim=50, seq_len=20, transpose_hw=True)
        self.cross_attn = BST_CustomMSDeformableAttention(embed_dims=256, num_heads=8, num_levels=1, num_points=4, align_opensource=False, batch_first=False)
        feed_weight(ori_layer.attentions[2], self.cross_attn, verbose=False)
        self.ffn = BST_FFN(embed_dims=256, feedforward_channels=512, num_fcs=2, align_opensource=False)
        feed_weight(ori_layer.ffns[0], self.ffn, verbose=False)
        self.norms = nn.ModuleList([BST_LayerNorm(normalized_shape=256, layout='nchw') for _ in range(4)])
        for i in range(4):
            feed_weight(ori_layer.norms[i], self.norms[i], verbose=False)

    def forward(self, query, query_pos, value, reference_points, spatial_shapes, level_start_index):
        # query, query_pos: [1, 256, 1, 1000]
        q4 = query.reshape(1, 256, 50, 20)
        qp4 = query_pos.reshape(1, 256, 50, 20)
        q4 = self.norms[0](self.attn0(q4, qp4, q4))
        q4 = self.norms[1](self.attn1(q4, qp4, q4))
        query = q4.reshape(1, 256, 1, 1000)
        query = self.norms[2](self.cross_attn(query, value=value, identity=query, query_pos=query_pos, reference_points=reference_points, spatial_shapes=spatial_shapes, level_start_index=level_start_index))
        query = self.norms[3](self.ffn(query, identity=query))
        return query

class BST_MapTRDecoderNetB1(nn.Module):
    def __init__(self, ori_decoder):
        super().__init__()
        self.layers = nn.ModuleList([BST_MapTRDecoderLayerB1(l) for l in ori_decoder.layers])
        self.register_buffer('spatial_shapes', torch.tensor([[200, 100]], dtype=torch.long))
        self.register_buffer('level_start_index', torch.tensor([0], dtype=torch.long))

    def forward(self, query, query_pos, bev_embed, reference_points):
        out = query
        for layer in self.layers:
            out = layer(out, query_pos, bev_embed, reference_points, self.spatial_shapes, self.level_start_index)
        return out

dec_net = BST_MapTRDecoderNetB1(ori_m.pts_bbox_head.transformer.decoder).eval()
q_in = torch.randn(1, 256, 1, 1000)
qp_in = torch.randn(1, 256, 1, 1000)
bev_in = torch.randn(1, 256, 200, 100)
ref_in = torch.rand(1, 2, 1, 1000).repeat(1, 32, 1, 1)
export_to_onnx(dec_net, (q_in, qp_in, bev_in, ref_in), './work/model/MAPTRV2/onnx/maptrv2_decoder_4d.onnx', opset_version=17)
print('EXPORTED batch=1 maptrv2_decoder_4d.onnx OK', flush=True)
