import os, sys, copy
sys.path.insert(0, './work/bev_ws/MapTR-maptrv2')
import torch
import torch.nn as nn
import projects.mmdet3d_plugin
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d.models import build_model
from bst_api import (
    feed_weight, export_to_onnx, 
    BST_MultiheadAttention, BST_CustomMSDeformableAttention,
    BST_FFN, BST_LayerNorm, BST_Linear,
)

os.makedirs('./work/model/MAPTRV2/onnx', exist_ok=True)
cfg = Config.fromfile('./work/bev_ws/MapTR-maptrv2/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
ori_m = build_model(cfg.model)
load_checkpoint(ori_m, './work/pretrained/78_maptrv2/maptrv2_nusc_r50_24e.pth', map_location='cpu')
ori_m.eval()

# 1. Export backbone + neck
class BackboneNeck(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.img_backbone = m.img_backbone
        self.img_neck = m.img_neck
    def forward(self, img):
        x = self.img_backbone(img)
        if isinstance(x, dict): x = list(x.values())
        return self.img_neck(x)[0]

bn = BackboneNeck(ori_m).eval()
export_to_onnx(bn, (torch.randn(1, 3, 480, 800),), './work/model/MAPTRV2/onnx/maptrv2_backbone.onnx', opset_version=17)
print('EXPORTED maptrv2_backbone.onnx OK', flush=True)

# 2. Build 4D BST MapTRDecoder (6 layers) with exact feed_weight
class BST_MapTRDecoderLayer(nn.Module):
    def __init__(self, num_vec=50, num_pts=20, dim=256, num_heads=8, ffn_dim=512, device_engine='C1200'):
        super().__init__()
        self.num_vec = num_vec
        self.num_pts = num_pts
        self.attentions = nn.ModuleList([
            BST_MultiheadAttention(embed_dims=dim, num_heads=num_heads, align_opensource=False, batch_first=False, device_engine=device_engine),
            BST_MultiheadAttention(embed_dims=dim, num_heads=num_heads, align_opensource=False, batch_first=False, device_engine=device_engine),
            BST_CustomMSDeformableAttention(embed_dims=dim, num_heads=num_heads, num_levels=1, num_points=4, align_opensource=False, batch_first=False),
        ])
        self.ffns = nn.ModuleList([BST_FFN(embed_dims=dim, feedforward_channels=ffn_dim, num_fcs=2, align_opensource=False)])
        self.norms = nn.ModuleList([
            BST_LayerNorm(normalized_shape=dim, layout='nchw'),
            BST_LayerNorm(normalized_shape=dim, layout='nchw'),
            BST_LayerNorm(normalized_shape=dim, layout='nchw'),
            BST_LayerNorm(normalized_shape=dim, layout='nchw'),
        ])

    def forward(self, query, query_pos, value, reference_points, spatial_shapes, level_start_index):
        # query, query_pos: [1, 256, 1, 1000]
        # self_attn 0 (inter-instance): reshape to [20, 256, 1, 50]
        q0 = query.reshape(1, 256, self.num_vec, self.num_pts).permute(3, 1, 0, 2).reshape(self.num_pts, 256, 1, self.num_vec)
        qp0 = query_pos.reshape(1, 256, self.num_vec, self.num_pts).permute(3, 1, 0, 2).reshape(self.num_pts, 256, 1, self.num_vec)
        q0 = self.attentions[0](q0, q0, q0, identity=q0, query_pos=qp0, key_pos=qp0)
        query = q0.reshape(self.num_pts, 256, 1, self.num_vec).permute(2, 1, 3, 0).reshape(1, 256, 1, self.num_vec * self.num_pts)
        query = self.norms[0](query)

        # self_attn 1 (intra-instance): reshape to [50, 256, 1, 20]
        q1 = query.reshape(1, 256, self.num_vec, self.num_pts).permute(2, 1, 0, 3).reshape(self.num_vec, 256, 1, self.num_pts)
        qp1 = query_pos.reshape(1, 256, self.num_vec, self.num_pts).permute(2, 1, 0, 3).reshape(self.num_vec, 256, 1, self.num_pts)
        q1 = self.attentions[1](q1, q1, q1, identity=q1, query_pos=qp1, key_pos=qp1)
        query = q1.reshape(self.num_vec, 256, 1, self.num_pts).permute(2, 1, 0, 3).reshape(1, 256, 1, self.num_vec * self.num_pts)
        query = self.norms[1](query)

        # cross_attn (deformable): query [1, 256, 1, 1000], value [1, 256, 200, 100], ref [1, 8, 1, 1000] or [1, 2, 1, 1000]
        query = self.attentions[2](query, value=value, identity=query, query_pos=query_pos, reference_points=reference_points, spatial_shapes=spatial_shapes, level_start_index=level_start_index)
        query = self.norms[2](query)

        # ffn
        query = self.ffns[0](query, identity=query)
        query = self.norms[3](query)
        return query

class BST_MapTRDecoderNet(nn.Module):
    def __init__(self, ori_decoder, device_engine='C1200'):
        super().__init__()
        self.layers = nn.ModuleList([BST_MapTRDecoderLayer(device_engine=device_engine) for _ in range(len(ori_decoder.layers))])
        for lid, ori_layer in enumerate(ori_decoder.layers):
            for i in range(3):
                feed_weight(ori_layer.attentions[i], self.layers[lid].attentions[i], verbose=False)
            feed_weight(ori_layer.ffns[0], self.layers[lid].ffns[0], verbose=False)
            for i in range(4):
                feed_weight(ori_layer.norms[i], self.layers[lid].norms[i], verbose=False)
        self.register_buffer('spatial_shapes', torch.tensor([[200, 100]], dtype=torch.long))
        self.register_buffer('level_start_index', torch.tensor([0], dtype=torch.long))

    def forward(self, query, query_pos, bev_embed, reference_points):
        # query: [1, 256, 1, 1000], query_pos: [1, 256, 1, 1000]
        # bev_embed: [1, 256, 200, 100] -> flatten to [1, 256, 1, 20000] or keep 200x100
        # reference_points: [1, 64, 1, 1000] (2*num_heads*num_points = 64)
        out = query
        for layer in self.layers:
            out = layer(out, query_pos, bev_embed, reference_points, self.spatial_shapes, self.level_start_index)
        return out

dec_net = BST_MapTRDecoderNet(ori_m.pts_bbox_head.transformer.decoder).eval()
q_in = torch.randn(1, 256, 1, 1000)
qp_in = torch.randn(1, 256, 1, 1000)
bev_in = torch.randn(1, 256, 200, 100)
ref_in = torch.rand(1, 2, 1, 1000).repeat(1, 32, 1, 1)
export_to_onnx(dec_net, (q_in, qp_in, bev_in, ref_in), './work/model/MAPTRV2/onnx/maptrv2_decoder_4d.onnx', opset_version=17)
print('EXPORTED maptrv2_decoder_4d.onnx OK', flush=True)
