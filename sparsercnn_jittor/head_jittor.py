import math
import copy
from typing import List, Tuple

import jittor as jt
from jittor import nn


_DEFAULT_SCALE_CLAMP = math.log(100000.0 / 16)


class MultiheadAttentionJittor(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scaling = self.head_dim ** -0.5

    def execute(self, query, key, value):
        # query, key, value shape: (L, N, E)
        L, N, E = query.shape
        S, _, _ = key.shape
        
        q = self.q_proj(query).view(L, N, self.num_heads, self.head_dim).transpose(1, 2, 0, 3) # (N, H, L, D)
        k = self.k_proj(key).view(S, N, self.num_heads, self.head_dim).transpose(1, 2, 0, 3)   # (N, H, S, D)
        v = self.v_proj(value).view(S, N, self.num_heads, self.head_dim).transpose(1, 2, 0, 3) # (N, H, S, D)
        
        # q: (N, H, L, D), k: (N, H, S, D) -> attn: (N, H, L, S)
        attn = (jt.matmul(q, k.transpose(-2, -1))) * self.scaling
        attn = jt.nn.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # attn: (N, H, L, S), v: (N, H, S, D) -> x: (N, H, L, D)
        x = jt.matmul(attn, v)
        x = x.transpose(2, 0, 1, 3).reshape(L, N, E)
        x = self.out_proj(x)
        
        return x, attn


class DynamicHeadJittor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d_model = cfg.hidden_dim
        num_classes = (cfg.num_classes - 1) if cfg.use_focal else cfg.num_classes

        dim_feedforward = cfg.dim_feedforward
        nhead = cfg.nheads
        dropout = cfg.dropout
        activation = cfg.activation
        num_heads = cfg.num_heads

        self.head_series = nn.ModuleList([
            RCNNHeadJittor(cfg, d_model, num_classes, dim_feedforward, nhead, dropout, activation)
            for _ in range(num_heads)
        ])
        self.return_intermediate = cfg.deep_supervision

        self.use_focal = cfg.use_focal
        self.num_classes = cfg.num_classes
        if self.use_focal:
            prior_prob = cfg.prior_prob
            self.bias_value = -math.log((1 - prior_prob) / prior_prob)
        
        self.pooler_resolution = cfg.pooler_resolution
        self.feature_stride = cfg.feature_stride
        self._reset_parameters(num_classes)

    def _reset_parameters(self, num_classes: int):
        # Jittor initialization is usually done via jt.init
        for name, p in self.named_parameters():
            if p.ndim > 1:
                jt.init.xavier_uniform_(p)
        
        if self.use_focal:
            for head in self.head_series:
                if hasattr(head, "class_logits") and head.class_logits.bias is not None:
                    jt.init.constant_(head.class_logits.bias, self.bias_value)

    def _roi_pool(self, feat: jt.Var, boxes: jt.Var) -> jt.Var:
        """
        Boxes: (N, nr_boxes, 4) absolute xyxy
        """
        N, nr_boxes, _ = boxes.shape
        batch_idx = jt.arange(N).view(N, 1, 1).repeat(1, nr_boxes, 1).float32()
        rois = jt.concat([batch_idx, boxes], dim=2).reshape(-1, 5)
        
        try:
             pooled = jt.roi_align(feat, rois, output_size=(self.pooler_resolution, self.pooler_resolution), 
                                 spatial_scale=1.0 / self.feature_stride, sampling_ratio=-1)
        except:
             try:
                 from jittor import nn
                 pooled = nn.roi_align(feat, rois, output_size=(self.pooler_resolution, self.pooler_resolution), 
                                 spatial_scale=1.0 / self.feature_stride, sampling_ratio=-1)
             except:
                 
                 pass
        
        pooler_resolution = self.pooler_resolution
        spatial_scale = 1.0 / self.feature_stride
        
        use_native_align = hasattr(jt.nn, 'roi_align')
        use_native_pool = hasattr(jt.nn, 'roi_pool')
        
        Ntotal = 0
        rois_flat = None
        
        if rois.ndim == 3:
            bs, Q, _ = rois.shape
            Ntotal = bs * Q
            r = rois.view(-1, 4)
            b_ids = jt.broadcast(jt.arange(bs).unsqueeze(1), [bs, Q]).view(-1, 1).float()
            rois_flat = jt.concat([b_ids, r], dim=1)
        else:
            Ntotal = rois.shape[0]
            rois_flat = rois

        if use_native_align:
             pooled = jt.nn.roi_align(feat, rois_flat, output_size=(pooler_resolution, pooler_resolution), 
                                 spatial_scale=spatial_scale, sampling_ratio=-1)
        elif use_native_pool:
             pooled = jt.nn.roi_pool(feat, rois_flat, output_size=(pooler_resolution, pooler_resolution), 
                                 spatial_scale=spatial_scale)
        else:
             outputs = []
             rois_np = rois.numpy() # Sync
             H_feat, W_feat = feat.shape[2], feat.shape[3]
             
             if rois.ndim == 3:
                 bs, Q, _ = rois.shape
                 for b in range(bs):
                     feat_b = feat[b:b+1]
                     for q in range(Q):
                         roi = rois_np[b, q] # x1,y1,x2,y2
                         x1 = int(round(roi[0] * spatial_scale))
                         y1 = int(round(roi[1] * spatial_scale))
                         x2 = int(round(roi[2] * spatial_scale))
                         y2 = int(round(roi[3] * spatial_scale))
                         
                         x1 = max(0, min(x1, W_feat - 1))
                         y1 = max(0, min(y1, H_feat - 1))
                         x2 = max(x1 + 1, min(x2, W_feat))
                         y2 = max(y1 + 1, min(y2, H_feat))
                         
                         if x2 <= x1: x2 = x1 + 1
                         if y2 <= y1: y2 = y1 + 1
                         
                         crop = feat_b[:, :, y1:y2, x1:x2]
                         out_crop = jt.nn.interpolate(crop, size=(pooler_resolution, pooler_resolution), mode='bilinear')
                         outputs.append(out_crop)
             else:
                 # (Total, 5)
                 for i in range(Ntotal):
                     roi = rois_np[i]
                     bid = int(roi[0])
                     x1 = int(round(roi[1] * spatial_scale))
                     y1 = int(round(roi[2] * spatial_scale))
                     x2 = int(round(roi[3] * spatial_scale))
                     y2 = int(round(roi[4] * spatial_scale))
                     
                     x1 = max(0, min(x1, W_feat - 1))
                     y1 = max(0, min(y1, H_feat - 1))
                     x2 = max(x1 + 1, min(x2, W_feat))
                     y2 = max(y1 + 1, min(y2, H_feat))
                     
                     if x2 <= x1: x2 = x1 + 1
                     if y2 <= y1: y2 = y1 + 1
                     
                     crop = feat[bid:bid+1, :, y1:y2, x1:x2]
                     out_crop = jt.nn.interpolate(crop, size=(pooler_resolution, pooler_resolution), mode='bilinear')
                     outputs.append(out_crop)
            
             if len(outputs) > 0:
                 pooled = jt.concat(outputs, dim=0)
             else:
                 pooled = jt.zeros((0, feat.shape[1], pooler_resolution, pooler_resolution))

        pooled = pooled.view(Ntotal, feat.shape[1], -1).transpose(2, 0, 1)
        return pooled

    def execute(self, feature: jt.Var, init_bboxes: jt.Var, init_features: jt.Var):
        inter_class_logits = []
        inter_pred_bboxes = []

        bs = feature.shape[0]
        bboxes = init_bboxes
        proposal_features = init_features.unsqueeze(0).repeat(bs, 1, 1).transpose(1, 0, 2) # (Q, N, C)

        for rcnn_head in self.head_series:
            class_logits, pred_bboxes, proposal_features = rcnn_head(feature, bboxes, proposal_features, self._roi_pool)
            if self.return_intermediate:
                inter_class_logits.append(class_logits)
                inter_pred_bboxes.append(pred_bboxes)
            bboxes = pred_bboxes.detach()

        if self.return_intermediate:
            return jt.stack(inter_class_logits), jt.stack(inter_pred_bboxes)
        return class_logits.unsqueeze(0), pred_bboxes.unsqueeze(0)


class RCNNHeadJittor(nn.Module):
    def __init__(self, cfg, d_model, num_classes, dim_feedforward=1024, nhead=8, dropout=0.1, activation="relu",
        scale_clamp: float = _DEFAULT_SCALE_CLAMP, bbox_weights=(2.0, 2.0, 1.0, 1.0)):
        super().__init__()
        self.cfg = cfg
        self.d_model = d_model

        self.self_attn = MultiheadAttentionJittor(d_model, nhead, dropout=dropout)
        self.inst_interact = DynamicConvJittor(cfg)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation_fn = _get_activation_fn(activation)

        num_cls = cfg.num_cls
        cls_module = []
        for _ in range(num_cls):
            cls_module += [nn.Linear(d_model, d_model, bias=False), nn.LayerNorm(d_model), nn.ReLU()]
        self.cls_module = nn.Sequential(*cls_module)

        num_reg = cfg.num_reg
        reg_module = []
        for _ in range(num_reg):
            reg_module += [nn.Linear(d_model, d_model, bias=False), nn.LayerNorm(d_model), nn.ReLU()]
        self.reg_module = nn.Sequential(*reg_module)

        self.class_logits = nn.Linear(d_model, num_classes)
        self.bboxes_delta = nn.Linear(d_model, 4)
        self.scale_clamp = scale_clamp
        self.bbox_weights = bbox_weights

    def execute(self, feature, bboxes, pro_features, pooler):
        N, nr_boxes = bboxes.shape[:2]
        # pro_features: (Q, N, C)
        
        # ROI Pooling
        roi_features = pooler(feature, bboxes)  # (H*W, N*nr_boxes, C)

        pro_features2 = self.self_attn(pro_features, pro_features, pro_features)[0]
        pro_features = pro_features + self.dropout1(pro_features2)
        pro_features = self.norm1(pro_features)

        pro_features_flat = pro_features.transpose(1, 0, 2).reshape(1, N * nr_boxes, self.d_model)
        pro_features2 = self.inst_interact(pro_features_flat, roi_features)
        
        pro_features_flat = pro_features_flat + self.dropout2(pro_features2)
        obj_features = self.norm2(pro_features_flat)

        # FFN
        obj_features2 = self.linear2(self.dropout(self.activation_fn(self.linear1(obj_features))))
        obj_features = obj_features + self.dropout3(obj_features2)
        obj_features = self.norm3(obj_features)

        # obj_features: (1, N*Q, C) -> (N*Q, C)
        fc_feature = obj_features.squeeze(0)
        cls_feature = self.cls_module(fc_feature)
        reg_feature = self.reg_module(fc_feature)
        
        class_logits = self.class_logits(cls_feature)
        bboxes_deltas = self.bboxes_delta(reg_feature)
        
        pred_bboxes = self.apply_deltas(bboxes_deltas, bboxes.reshape(-1, 4))

        # Return to (Q, N, C) for next layer
        next_pro_features = obj_features.reshape(N, nr_boxes, self.d_model).transpose(1, 0, 2)
        
        return class_logits.view(N, nr_boxes, -1), pred_bboxes.view(N, nr_boxes, -1), next_pro_features

    def apply_deltas(self, deltas, boxes):
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        ctr_x = boxes[:, 0] + 0.5 * widths
        ctr_y = boxes[:, 1] + 0.5 * heights

        wx, wy, ww, wh = self.bbox_weights
        dx = deltas[:, 0::4] / wx
        dy = deltas[:, 1::4] / wy
        dw = deltas[:, 2::4] / ww
        dh = deltas[:, 3::4] / wh

        dw = jt.clamp(dw, max_v=self.scale_clamp)
        dh = jt.clamp(dh, max_v=self.scale_clamp)

        pred_ctr_x = dx * widths.unsqueeze(1) + ctr_x.unsqueeze(1)
        pred_ctr_y = dy * heights.unsqueeze(1) + ctr_y.unsqueeze(1)
        pred_w = jt.exp(dw) * widths.unsqueeze(1)
        pred_h = jt.exp(dh) * heights.unsqueeze(1)

        b1 = pred_ctr_x - 0.5 * pred_w
        b2 = pred_ctr_y - 0.5 * pred_h
        b3 = pred_ctr_x + 0.5 * pred_w
        b4 = pred_ctr_y + 0.5 * pred_h
        
        # Jittor stack/concat
        return jt.concat([b1, b2, b3, b4], dim=1)


class DynamicConvJittor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.hidden_dim = cfg.hidden_dim
        self.dim_dynamic = 64
        self.num_dynamic = 2
        self.num_params = self.hidden_dim * self.dim_dynamic
        self.dynamic_layer = nn.Linear(self.hidden_dim, self.num_dynamic * self.num_params)
        self.norm1 = nn.LayerNorm(self.dim_dynamic)
        self.norm2 = nn.LayerNorm(self.hidden_dim)
        self.activation = nn.ReLU()
        num_output = self.hidden_dim * (cfg.pooler_resolution ** 2)
        self.out_layer = nn.Linear(num_output, self.hidden_dim)
        self.norm3 = nn.LayerNorm(self.hidden_dim)

    def execute(self, pro_features, roi_features):
        # roi_features: (H*W, N*Q, C) -> (N*Q, H*W, C)
        features = roi_features.transpose(1, 0, 2)
        # pro_features: (1, N*Q, C) -> (N*Q, 1, C) -> params (N*Q, 1, 2*params)
        parameters = self.dynamic_layer(pro_features).transpose(1, 0, 2)
        
        param1 = parameters[:, :, :self.num_params].view(-1, self.hidden_dim, self.dim_dynamic)
        param2 = parameters[:, :, self.num_params:].view(-1, self.dim_dynamic, self.hidden_dim)
        
        features = jt.matmul(features, param1)
        features = self.norm1(features)
        features = self.activation(features)
        
        features = jt.matmul(features, param2)
        features = self.norm2(features)
        features = self.activation(features)
        
        features = features.reshape(features.shape[0], -1)
        features = self.out_layer(features)
        features = self.norm3(features)
        features = self.activation(features)
        return features.unsqueeze(0)


def _get_activation_fn(activation):
    if activation == "relu":
        return jt.nn.relu
    if activation == "gelu":
        return jt.nn.gelu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")
