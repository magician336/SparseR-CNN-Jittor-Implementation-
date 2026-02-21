import math
from typing import List, Dict, Any

import jittor as jt
from jittor import nn
import jittor.nn as F
from jittor import models

from .config import SparseRCNNLiteCfg
from .head_jittor import DynamicHeadJittor
from .loss_jittor import SetCriterionJittor, HungarianMatcherJittor
from .util.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh


def default_sparsercnn_cfg() -> SparseRCNNLiteCfg:
    return SparseRCNNLiteCfg()


class BackboneFPNLiteJittor(nn.Module):
    def __init__(self, out_channels=256):
        super().__init__()
        backbone = models.resnet50(pretrained=True)
        
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        
        self.out_conv = nn.Conv2d(1024, out_channels, kernel_size=1)
        self.stride = 16

    def execute(self, x):
        if x.ndim == 4 and x.shape[1] != 3 and x.shape[3] == 3:
             x = x.permute(0, 3, 1, 2)
             
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        y = self.out_conv(x)
        return y


class SparseRCNNLiteJittor(nn.Module):
    def __init__(self, cfg: SparseRCNNLiteCfg = None):
        super().__init__()
        self.cfg = cfg or default_sparsercnn_cfg()
        
        self.backbone = BackboneFPNLiteJittor(out_channels=self.cfg.hidden_dim)
        self.size_divisibility = self.cfg.size_divisibility

        self.num_classes = self.cfg.num_classes
        self.num_proposals = self.cfg.num_proposals
        self.hidden_dim = self.cfg.hidden_dim

        self.init_proposal_features = nn.Embedding(self.num_proposals, self.hidden_dim)
        self.init_proposal_boxes = nn.Embedding(self.num_proposals, 4)
        
        nn.init.constant_(self.init_proposal_boxes.weight, 0.5)
        jt.init.uniform_(self.init_proposal_boxes.weight[:, 2:], 0.1, 0.9)

        self.head = DynamicHeadJittor(self.cfg)
        
        matcher = HungarianMatcherJittor(self.cfg)
        weight_dict = {
            "loss_ce": self.cfg.class_weight,
            "loss_bbox": self.cfg.l1_weight,
            "loss_giou": self.cfg.giou_weight
        }
        if self.cfg.deep_supervision:
            aux_weight_dict = {}
            for i in range(self.cfg.num_heads - 1):
                aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
            weight_dict.update(aux_weight_dict)
            
        self.criterion = SetCriterionJittor(
            self.cfg, matcher, weight_dict, 
            eos_coef=self.cfg.no_object_weight, 
            use_focal=self.cfg.use_focal
        )

    def execute(self, images, targets=None):
        # images: list of [C,H,W] in [0,1]
        bs = len(images)
        sizes = [img.shape[-2:] for img in images]
        
        # Batch padding
        max_h = max(s[0] for s in sizes)
        max_w = max(s[1] for s in sizes)
        stride = self.size_divisibility
        max_h = (max_h + stride - 1) // stride * stride
        max_w = (max_w + stride - 1) // stride * stride
        
        pixel_mean = jt.array(self.cfg.pixel_mean).view(1, 3, 1, 1)
        pixel_std = jt.array(self.cfg.pixel_std).view(1, 3, 1, 1)
        
        padded_imgs = []
        for img in images:
            
            if img.ndim == 3 and img.shape[0] != 3 and img.shape[2] == 3:
                 img = img.transpose(2, 0, 1)

            img = (img * 255.0 - pixel_mean.squeeze(0)) / pixel_std.squeeze(0)
            pad_h = max_h - img.shape[1]
            pad_w = max_w - img.shape[2]
            
            p = jt.zeros((1, 3, max_h, max_w))
            p[:, :, :img.shape[1], :img.shape[2]] = img
            padded_imgs.append(p)
            
        x = jt.concat(padded_imgs, dim=0)
        if x.shape[1] != 3:
             if x.shape[3] == 3:
                 x = x.permute(0, 3, 1, 2)
                 
        feat = self.backbone(x)

        images_whwh = jt.stack([jt.array([w, h, w, h]) for h, w in sizes], dim=0).float32()
        
        proposal_boxes = self.init_proposal_boxes.weight.clone()
        proposal_boxes = box_cxcywh_to_xyxy(proposal_boxes)
        # (N, Q, 4)
        proposal_boxes = proposal_boxes.unsqueeze(0) * images_whwh.unsqueeze(1)

        outputs_class, outputs_coord = self.head(feat, proposal_boxes, self.init_proposal_features.weight)
        output = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}
        
        if self.cfg.deep_supervision:
            output['aux_outputs'] = [{'pred_logits': a, 'pred_boxes': b} 
                                     for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]

        if self.is_training() and targets is not None:
            new_targets = []
            for i, t in enumerate(targets):
                h, w = sizes[i]
                image_size_xyxy = jt.array([w, h, w, h]).float32()
                gt_boxes = t['boxes'] # xyxy
                target = {
                    'labels': t['labels'],
                    'boxes': box_xyxy_to_cxcywh(gt_boxes / image_size_xyxy),
                    'boxes_xyxy': gt_boxes,
                    'image_size_xyxy': image_size_xyxy,
                    'image_size_xyxy_tgt': image_size_xyxy.unsqueeze(0).repeat(len(gt_boxes), 1)
                }
                new_targets.append(target)
                
            loss_dict = self.criterion(output, new_targets)
            for k in list(loss_dict.keys()):
                if k in self.criterion.weight_dict:
                    loss_dict[k] = loss_dict[k] * self.criterion.weight_dict[k]
            return loss_dict
        else:
            results = []
            box_cls = output['pred_logits']
            box_pred = output['pred_boxes']
            
            if self.cfg.use_focal:
                scores = box_cls.sigmoid()
                for i in range(bs):
                    s = scores[i].flatten()
                    topk_scores, topk_idx = s.topk(self.num_proposals)
                    labels_i = topk_idx % self.num_classes
                    box_idx = topk_idx // self.num_classes
                    box_i = box_pred[i][box_idx]
                    results.append({'boxes': box_i, 'scores': topk_scores, 'labels': labels_i})
            else:
                probs = box_cls.softmax(-1)
                scores, labels = probs.topk(1, dim=-1)
                scores = scores.squeeze(-1)
                labels = labels.squeeze(-1)
                for i in range(bs):
                    results.append({'boxes': box_pred[i], 'scores': scores[i], 'labels': labels[i]})
            return results
