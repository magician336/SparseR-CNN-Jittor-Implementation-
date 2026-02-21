import jittor as jt
from jittor import nn
import jittor.nn as F
from scipy.optimize import linear_sum_assignment

from .util import box_ops
from .util.box_ops import generalized_box_iou


def accuracy(output, target, topk=(1,)):
    if target.numel() == 0:
        return [jt.zeros([]) for _ in topk]
    maxk = max(topk)
    batch_size = target.shape[0]

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.equal(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.multiply(100.0 / batch_size))
    return res


class SetCriterionJittor(nn.Module):
    def __init__(self, cfg, matcher, weight_dict, eos_coef, use_focal):
        super().__init__()
        self.cfg = cfg
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.use_focal = use_focal
        if self.use_focal:
            self.focal_loss_alpha = cfg.alpha
            self.focal_loss_gamma = cfg.gamma
        else:
            empty_weight = jt.ones(cfg.num_classes)
            empty_weight[-1] = self.eos_coef
            self.empty_weight = empty_weight

    def loss_labels(self, outputs, targets, indices, num_boxes):
        src_logits = outputs['pred_logits']
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = jt.concat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = jt.full(src_logits.shape[:2], self.cfg.num_classes - 1,
                                    dtype='int64')
        target_classes[idx] = target_classes_o
        
        if self.use_focal:
            src = src_logits.flatten(0, 1)
            target_classes = target_classes.flatten(0, 1)
            pos_inds = (target_classes != (self.cfg.num_classes - 1)).nonzero().flatten()
            labels = jt.zeros_like(src)
            labels[pos_inds, target_classes[pos_inds]] = 1
            prob = src.sigmoid()
            alpha = self.focal_loss_alpha
            gamma = self.focal_loss_gamma
            
            # Clamp probabilities for stability
            prob = jt.clamp(prob, min_v=1e-8, max_v=1-1e-8)
            
            loss = - (alpha * (1 - prob) ** gamma * labels * prob.log() +
                      (1 - alpha) * prob ** gamma * (1 - labels) * (1 - prob).log()).sum() / num_boxes
            return {'loss_ce': loss}
        else:
            N, Q, C = src_logits.shape
            logits_flat = src_logits.view(N * Q, C)
            target_flat = target_classes.view(N * Q)

            log_probs = jt.nn.log_softmax(logits_flat, dim=-1)
            
            target_log_probs = log_probs.gather(1, target_flat.unsqueeze(1)).squeeze(1)
            
            weights = self.empty_weight[target_flat]
            loss_ce = -(target_log_probs * weights).sum() / num_boxes
            
            loss_ce = jt.nn.relu(loss_ce)
            
            return {'loss_ce': loss_ce}

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = jt.concat([t['boxes_xyxy'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        
        loss_giou = 1 - jt.diag(generalized_box_iou(src_boxes, target_boxes))
        
        loss_giou = jt.nn.relu(loss_giou)
        
        image_size = jt.concat([v["image_size_xyxy_tgt"] for v in targets])
        src_boxes_norm = src_boxes / image_size
        target_boxes_norm = target_boxes / image_size
        loss_bbox = jt.abs(src_boxes_norm - target_boxes_norm)
        
        return {
            'loss_giou': loss_giou.sum() / num_boxes,
            'loss_bbox': loss_bbox.sum() / num_boxes
        }

    def _get_src_permutation_idx(self, indices):
        batch_idx = jt.concat([jt.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = jt.concat([src for (src, _) in indices])
        return batch_idx, src_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes):
        if loss == 'labels':
            return self.loss_labels(outputs, targets, indices, num_boxes)
        if loss == 'boxes':
            return self.loss_boxes(outputs, targets, indices, num_boxes)
        raise ValueError(loss)

    def execute(self, outputs, targets):
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}
        indices = self.matcher(outputs_without_aux, targets)
        
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = max(num_boxes, 1) # Simple clamp for 1-gpu
        
        losses = {}
        for loss in ['labels', 'boxes']:
            losses.update(self.get_loss(loss, outputs_without_aux, targets, indices, num_boxes))
            
        if 'aux_outputs' in outputs:
            for i, aux in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux, targets)
                for loss in ['labels', 'boxes']:
                    l_dict = self.get_loss(loss, aux, targets, indices, num_boxes)
                    l_dict = {f"{k}_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)
        return losses


class HungarianMatcherJittor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cost_class = cfg.class_weight
        self.cost_bbox = cfg.l1_weight
        self.cost_giou = cfg.giou_weight
        self.use_focal = cfg.use_focal
        if self.use_focal:
            self.focal_loss_alpha = cfg.alpha
            self.focal_loss_gamma = cfg.gamma

    @jt.no_grad()
    def execute(self, outputs, targets):
        bs, num_queries = outputs["pred_logits"].shape[:2]
        
        indices = []
        
        for i in range(bs):
            out_prob = outputs["pred_logits"][i].softmax(-1) if not self.use_focal else outputs["pred_logits"][i].sigmoid()
            out_bbox = outputs["pred_boxes"][i] # (Q, 4)
            
            tgt_ids = targets[i]["labels"] # (num_tgt,)
            tgt_bbox = targets[i]["boxes_xyxy"] # (num_tgt, 4)
            
            if len(tgt_ids) == 0:
                 indices.append((jt.array([], dtype='int64'), jt.array([], dtype='int64')))
                 continue

            if self.use_focal:
                alpha = self.focal_loss_alpha
                gamma = self.focal_loss_gamma
                neg_cost = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
                pos_cost = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
                c_class = pos_cost[:, tgt_ids] - neg_cost[:, tgt_ids]
            else:
                c_class = -out_prob[:, tgt_ids]

            scale_factor = targets[i]["image_size_xyxy"]
            
            out_bbox_norm = out_bbox / scale_factor
            tgt_bbox_norm = tgt_bbox / scale_factor
            
            c_bbox = (out_bbox_norm.unsqueeze(1) - tgt_bbox_norm.unsqueeze(0)).abs().sum(-1)
            
            c_giou = -generalized_box_iou(out_bbox, tgt_bbox)
            
            C = self.cost_bbox * c_bbox + self.cost_class * c_class + self.cost_giou * c_giou

            C_np = C.numpy() 
            row_ind, col_ind = linear_sum_assignment(C_np)
            indices.append((jt.array(row_ind, dtype='int64'), jt.array(col_ind, dtype='int64')))
            
        return indices
