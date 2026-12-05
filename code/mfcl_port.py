"""MFCL (Chen et al. 2026, MSSP 242:113667) ported to 4-channel 2048-sample windows for cmp-cs-v1.

Source of every piece: official repository github.com/ChnGuiping/MFCL, commit e94a39240b5794d4756b72e7451953eea5419c83
(identical to the sandbox copy .work/code for MFCL.py, alignment/osbp.py, alignment/loss.py, datasets/sequence_aug.py,
models/digits.py, modules/grl.py). The data augmentation file datasets/sequence_aug.py is used UNCHANGED (copied as
mfcl_sequence_aug.py). The network, the losses and the training step below are copied from MFCL.py, alignment/osbp.py,
alignment/loss.py, models/digits.py, modules/classifier.py, modules/domain_discriminator.py, modules/grl.py; changes are
marked "cmp-cs-v1:" and listed in register_cmp_v1.md section 3.3:
  1. LeNet first convolution takes 4 input channels instead of 1 (the only architecture change).
  2. .cuda() -> .to(DEVICE); the unused source strong views are not computed; no DataLoader workers (an equivalent
     in-process shuffled, drop_last batch iterator replaces DataLoader + ForeverDataIterator).
  3. No per-epoch validation on the target test set and no best-epoch checkpoint (that would select the model with T_eval
     labels); the model after the last iteration is used.
  4. Source stream = labelled source windows (lab_src) only; target stream = T_adapt windows (labels never used).
  5. Seeds: random, np.random and torch are seeded with the run seed (the official script ignores --seed).
  6. cudnn: deterministic, benchmark off (gpu_runtime.py) instead of cudnn.benchmark = True.
Default hyper-parameters (MFCL.py argparse): batch 32, SGD lr 0.001 momentum 0.9 nesterov wd 5e-4, lr-gamma 0.0003,
lr-decay 0.75, 50 epochs x 500 iterations, pretrain-epoch 5, bottleneck 256, SupCon temperature 0.3, discriminator
hidden 1024, loss = sce + esl + csl + 0.5 * (prt + adv + ctl).
Unknown windows = arg-max on the (C+1)-th output. cmp-cs-v1 unknown clustering (register section 4): k-means k = 3 on
the L2-normalised 256-d bottleneck features of the rejected T_adapt windows, T_eval rejected -> nearest centre.
"""
import random
import time
from dataclasses import dataclass, asdict
from typing import Optional, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from gpu_runtime import DEVICE
import mfcl_sequence_aug as SA            # official datasets/sequence_aug.py, unchanged
import da_common as DC

N_UNKNOWN_CLUSTERS = 3


@dataclass
class MfclConfig:
    batch_size: int = 32
    lr: float = 0.001
    lr_gamma: float = 0.0003
    lr_decay: float = 0.75
    momentum: float = 0.9
    wd: float = 0.0005
    epochs: int = 50
    pretrain_epoch: int = 5
    iters_per_epoch: int = 500
    bottleneck_dim: int = 256
    supcon_temperature: float = 0.3
    disc_hidden: int = 1024
    print_freq: int = 500

    @property
    def steps(self):
        return self.epochs * self.iters_per_epoch

    @staticmethod
    def smoke(n):
        """n iterations in 4 epochs, main phase from epoch 2 (both phases are exercised). Results meaningless."""
        n = max(8, int(n))
        return MfclConfig(epochs=4, iters_per_epoch=n // 4, pretrain_epoch=1, print_freq=max(1, n // 4))


# ----------------------------------------------------------------------------- models/digits.py LeNet
class LeNet(nn.Sequential):
    def __init__(self, num_classes=9, in_ch=1):
        super(LeNet, self).__init__(
            nn.Conv1d(in_ch, 32, kernel_size=64),          # cmp-cs-v1: in_ch = 4 (official: 1)
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=16),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(4),
            nn.Flatten(start_dim=1),
        )
        self.num_classes = num_classes
        self.out_features = 256


# ----------------------------------------------------------------------------- modules/grl.py
class GradientReverseFunction(Function):
    @staticmethod
    def forward(ctx: Any, input: torch.Tensor, coeff: Optional[float] = 1.) -> torch.Tensor:
        ctx.coeff = coeff
        output = input * 1.0
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, Any]:
        return grad_output.neg() * ctx.coeff, None


class GradientReverseLayer(nn.Module):
    def forward(self, *input):
        return GradientReverseFunction.apply(*input)


class WarmStartGradientReverseLayer(nn.Module):
    def __init__(self, alpha=1.0, lo=0.0, hi=1., max_iters=1000., auto_step=False):
        super().__init__()
        self.alpha, self.lo, self.hi, self.iter_num, self.max_iters, self.auto_step = alpha, lo, hi, 0, max_iters, auto_step

    def forward(self, input):
        coeff = np.float64(2.0 * (self.hi - self.lo) / (1.0 + np.exp(-self.alpha * self.iter_num / self.max_iters))
                           - (self.hi - self.lo) + self.lo)
        if self.auto_step:
            self.step()
        return GradientReverseFunction.apply(input, coeff)

    def step(self):
        self.iter_num += 1


# ----------------------------------------------------------------------------- modules/classifier.py + alignment/osbp.py ImageClassifier
class ImageClassifier(nn.Module):
    """tllib Classifier(backbone, num_classes, bottleneck, bottleneck_dim) with the forward of osbp.ImageClassifier."""

    def __init__(self, backbone, num_classes, bottleneck_dim=256, finetune=True):
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.bottleneck = nn.Sequential(nn.Linear(backbone.out_features, bottleneck_dim), nn.BatchNorm1d(bottleneck_dim), nn.ReLU())
        self._features_dim = bottleneck_dim
        self.head = nn.Linear(self._features_dim, num_classes)
        self.finetune = finetune
        self.grl = GradientReverseLayer()

    @property
    def features_dim(self):
        return self._features_dim

    def forward(self, x, grad_reverse=False, need_fp=False):
        features = self.backbone(x)
        features = self.bottleneck(features)
        outputs = self.head(features)
        if grad_reverse:
            features = self.grl(features)
            outputs = self.head(features)
            return outputs, features
        if need_fp:
            outs = self.head(torch.cat((features, nn.Dropout(0.1)(features))))
            out, out_fp = outs.chunk(2)
            return out, out_fp
        if self.training:
            return outputs, features
        else:
            return outputs

    def get_parameters(self, base_lr=1.0):
        return [
            {"params": self.backbone.parameters(), "lr": 0.1 * base_lr if self.finetune else 1.0 * base_lr},
            {"params": self.bottleneck.parameters(), "lr": 1.0 * base_lr},
            {"params": self.head.parameters(), "lr": 1.0 * base_lr},
        ]


# ----------------------------------------------------------------------------- modules/domain_discriminator.py
class DomainDiscriminator(nn.Sequential):
    def __init__(self, in_feature, hidden_size):
        super().__init__(
            nn.Linear(in_feature, hidden_size), nn.BatchNorm1d(hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.BatchNorm1d(hidden_size), nn.ReLU(),
            nn.Sequential(nn.Linear(hidden_size, 1), nn.Sigmoid()))

    def get_parameters(self):
        return [{"params": self.parameters(), "lr": 1.}]


# ----------------------------------------------------------------------------- alignment/osbp.py losses
class DomainAdversarialLoss(nn.Module):
    """sigmoid branch of osbp.DomainAdversarialLoss (the discriminator-accuracy diagnostic is omitted)."""

    def __init__(self, domain_discriminator, reduction='mean'):
        super().__init__()
        self.grl = WarmStartGradientReverseLayer(alpha=1., lo=0., hi=1., max_iters=1000, auto_step=True)
        self.domain_discriminator = domain_discriminator
        self.reduction = reduction

    def forward(self, f_s, f_t):
        f = self.grl(torch.cat((f_s, f_t), dim=0))
        d = self.domain_discriminator(f)
        d_s, d_t = d.chunk(2, dim=0)
        d_label_s = torch.ones((f_s.size(0), 1)).to(f_s.device)
        d_label_t = torch.zeros((f_t.size(0), 1)).to(f_t.device)
        w_s = torch.ones_like(d_label_s)
        w_t = torch.ones_like(d_label_t)
        return 0.5 * (F.binary_cross_entropy(d_s, d_label_s, weight=w_s.view_as(d_s), reduction=self.reduction) +
                      F.binary_cross_entropy(d_t, d_label_t, weight=w_t.view_as(d_t), reduction=self.reduction))


def bce_loss(output, target):
    output_neg = 1 - output
    target_neg = 1 - target
    result = torch.mean(target * torch.log(output + 1e-6))
    result += torch.mean(target_neg * torch.log(output_neg + 1e-6))
    return -torch.mean(result)


def Entropy(input_):                                     # alignment/loss.py
    epsilon = 1e-5
    entropy = -input_ * torch.log(input_ + epsilon)
    entropy = torch.sum(entropy, dim=1)
    return entropy


def get_prototype_weight(center_feat, feat, num_classes):
    N, C = feat.shape
    class_numbers = num_classes
    feat_proto_distance = -torch.ones((N, class_numbers)).to(feat.device)
    for i in range(class_numbers):
        proto = center_feat[i].expand(N, -1)
        feat_proto_distance[:, i] = torch.norm(proto - feat, 2, dim=1, )
    feat_nearest_proto_distance, feat_nearest_proto = feat_proto_distance.min(dim=1, keepdim=True)
    feat_proto_distance = feat_proto_distance - feat_nearest_proto_distance
    weight = F.softmax(-feat_proto_distance, dim=1)
    entropy2 = Entropy(weight)
    prt_loss = torch.mean(entropy2)
    return weight, prt_loss


class Unknown_class_detection(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, logits_s1, logits_s2, pred_u_w_fp, mask_u_1, mask_u_2):
        bsz = logits_s1.size()[0]
        device = logits_s1.device
        unknown_class_ind = self.num_classes - 1
        mask_1 = (mask_u_1 >= unknown_class_ind).float()
        mask_2 = (mask_u_2 >= unknown_class_ind).float()
        unkonwn_nums_1 = mask_1.sum().item()
        unkonwn_nums_2 = mask_2.sum().item()
        label_np = [unknown_class_ind for i in range(bsz)]
        label = torch.Tensor(label_np).type(torch.int64).to(device)
        loss_u_s1 = F.cross_entropy(logits_s1, label, reduction='none').to(device)
        loss_u_s2 = F.cross_entropy(logits_s2, label, reduction='none').to(device)
        loss_u_w_fp = F.cross_entropy(pred_u_w_fp, label, reduction='none').to(device)
        loss_u = (loss_u_s1 * 0.25 + loss_u_s2 * 0.25 + loss_u_w_fp * 0.5)
        loss = 0
        if unkonwn_nums_1 != 0.0:
            loss += (loss_u * mask_1).sum() / unkonwn_nums_1
        if unkonwn_nums_2 != 0.0:
            loss += (loss_u * mask_2).sum() / unkonwn_nums_2
        if unkonwn_nums_1 == 0.0 and unkonwn_nums_2 == 0.0:
            loss = torch.tensor([0])
        return loss


class Known_class_detection(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, logits_s1, logits_s2, pred_u_w_fp, mask_u_1, mask_u_2, pred_u_w):
        device = logits_s1.device
        unknown_class_ind = self.num_classes - 1
        max_prob, label_m = torch.max(pred_u_w, dim=1)
        mask_1 = (mask_u_1 < unknown_class_ind).float()
        mask_2 = (mask_u_2 < unknown_class_ind).float()
        konwn_nums_1 = mask_1.sum().item()
        konwn_nums_2 = mask_2.sum().item()
        loss_u_s1 = F.cross_entropy(logits_s1, label_m, reduction='none').to(device)
        loss_u_s2 = F.cross_entropy(logits_s2, label_m, reduction='none').to(device)
        loss_u_w_fp = F.cross_entropy(pred_u_w_fp, label_m, reduction='none').to(device)
        loss_u = (loss_u_s1 * 0.25 + loss_u_s2 * 0.25 + loss_u_w_fp * 0.5)
        loss = 0
        if konwn_nums_1 != 0.0:
            loss += (loss_u * mask_1).sum() / konwn_nums_1
        if konwn_nums_2 != 0.0:
            loss += (loss_u * mask_2).sum() / konwn_nums_2
        if konwn_nums_1 == 0.0 and konwn_nums_2 == 0.0:
            loss = torch.tensor([0])
        return loss


class SupConLoss(nn.Module):
    """osbp.SupConLoss, used without labels (SimCLR) on [f(x_t_w); f(x_t_s1)]."""

    def __init__(self, temperature=0.07, contrast_mode='all', base_temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        device = features.device
        batch_size = features.shape[0] // 2
        features = F.normalize(features, dim=1)
        f_t1, f_t2 = torch.split(features, [batch_size, batch_size], dim=0)
        features = torch.cat([f_t1.unsqueeze(1), f_t2.unsqueeze(1)], dim=1)
        mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor_feature = contrast_feature
        anchor_count = contrast_count
        anchor_dot_contrast = torch.div(torch.matmul(anchor_feature, contrast_feature.T), self.temperature)
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(torch.ones_like(mask), 1, torch.arange(batch_size * anchor_count).view(-1, 1).to(device), 0)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()
        return loss


# ----------------------------------------------------------------------------- data stream (datasets/SequenceDatasets + DataLoader)
class _Stream:
    """In-process replacement of DataLoader(shuffle=True, drop_last=True, num_workers=0) + ForeverDataIterator.
    X: (N, C, L) raw windows; every sample goes through the official transforms as an (L, C) array (Reshape() of
    sequence_aug transposes it to (C, L), as for the official (L, 1) samples)."""

    def __init__(self, X, bs, views):
        if len(X) < bs:
            raise ValueError(f'need at least {bs} windows, got {len(X)}')
        self.X, self.bs, self.views = X, bs, views
        self.order, self.pos = None, None
        self._new_epoch()

    def _new_epoch(self):
        self.order = np.random.permutation(len(self.X))
        self.pos = 0

    def next(self):
        if self.pos + self.bs > len(self.order):
            self._new_epoch()
        idx = self.order[self.pos:self.pos + self.bs]
        self.pos += self.bs
        out = []
        for v in self.views:
            out.append(torch.as_tensor(np.stack([v(self.X[i].T) for i in idx])))
        return idx, out


def _original_tf():
    return SA.Compose([SA.Reshape(), SA.Normalize("0-1"), SA.Retype()])       # TwoStrongTransform.original


def _strong_tf():
    return SA.Compose([SA.Reshape(), SA.AddGaussianSNR(), SA.TimeMask(), SA.Gain(), SA.Shift(), SA.Flip(), SA.Fade(),
                       SA.Normalize("0-1"), SA.Retype()])                       # TwoStrongTransform.strong1 / strong2


def _finite(t, what):
    if not bool(torch.isfinite(t).all()):
        raise FloatingPointError(f'non-finite {what}')


# ----------------------------------------------------------------------------- one run
def run_mfcl(cs, seed, cfg=None, log=print):
    """cs: cs_adapter.CsSplit. Returns (final T_eval labels, n_unknown_cat, clu_status, extra dict)."""
    cfg = cfg or MfclConfig()
    t0 = time.time()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    known = list(cs.known)
    num_classes = len(known) + 1
    Xs = cs.X_src[cs.lab_idx]
    ys = torch.tensor([known.index(int(c)) for c in cs.y_src[cs.lab_idx]], dtype=torch.long)
    src = _Stream(Xs, cfg.batch_size, [_original_tf()])
    tgt = _Stream(cs.X_adapt, cfg.batch_size, [_original_tf(), _strong_tf(), _strong_tf()])

    backbone = LeNet(num_classes=num_classes, in_ch=Xs.shape[1])
    model = ImageClassifier(backbone, num_classes, bottleneck_dim=cfg.bottleneck_dim).to(DEVICE)
    domain_discri = DomainDiscriminator(in_feature=model.features_dim, hidden_size=cfg.disc_hidden).to(DEVICE)
    ctl_fn = SupConLoss(temperature=cfg.supcon_temperature).to(DEVICE)
    unknown_csl_fn = Unknown_class_detection(num_classes).to(DEVICE)
    known_csl_fn = Known_class_detection(num_classes).to(DEVICE)
    domain_adv = DomainAdversarialLoss(domain_discri).to(DEVICE)
    parameter_list = model.get_parameters() + domain_discri.get_parameters()
    optimizer = torch.optim.SGD(parameter_list, cfg.lr, momentum=cfg.momentum, weight_decay=cfg.wd, nesterov=True)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda x: cfg.lr * (1. + cfg.lr_gamma * float(x)) ** (-cfg.lr_decay))
    log(f'[mfcl] {cs.name} seed={seed} n_src_lab={len(Xs)} n_adapt={len(cs.X_adapt)} epochs={cfg.epochs} '
        f'iters/epoch={cfg.iters_per_epoch} pretrain_epoch={cfg.pretrain_epoch} batch={cfg.batch_size} device={DEVICE}')
    trace = []
    step = 0
    for epoch in range(cfg.epochs):
        model.train(); domain_adv.train()
        for i in range(cfg.iters_per_epoch):
            bi, (x_s,) = src.next()
            _, (x_t_w, x_t_s1, x_t_s2) = tgt.next()
            labels_s = ys[bi]
            bsz = labels_s.shape[0]
            x_s = x_s.to(DEVICE); labels_s = labels_s.to(DEVICE)
            x_t = torch.cat([x_t_w, x_t_s1], dim=0).to(DEVICE)
            x_t_w = x_t_w.to(DEVICE); x_t_s1 = x_t_s1.to(DEVICE); x_t_s2 = x_t_s2.to(DEVICE)

            y_s, f_s = model(x_s)
            y_t, f_t = model(x_t)
            y_t_w, y_t_s1 = torch.split(y_t, [bsz, bsz], dim=0)
            f_t_w, f_t_s1 = torch.split(f_t, [bsz, bsz], dim=0)
            softmax_s = nn.Softmax(dim=1)(y_s)
            softmax_t1 = nn.Softmax(dim=1)(y_t_w)
            softmax_t2 = nn.Softmax(dim=1)(y_t_s1)
            gt_list = np.unique(labels_s.tolist())
            if i == 0:
                center_feat = torch.randn(softmax_s.shape[1], f_s.shape[1]).to(DEVICE).detach()
                target_center_feat1 = torch.randn(softmax_t1.shape[1], f_t_w.shape[1]).to(DEVICE).detach()
                target_center_feat2 = torch.randn(softmax_t2.shape[1], f_t_w.shape[1]).to(DEVICE).detach()
            else:
                for c in range(len(gt_list)):
                    c_idx = (labels_s == gt_list[c]).nonzero().squeeze()
                    c_feat = torch.index_select(f_s, 0, c_idx)
                    c_ctr = torch.mean(c_feat, dim=0)
                    center_feat[gt_list[c], :] = 0.5 * center_feat[gt_list[c], :].detach() + (1 - 0.5) * c_ctr.squeeze().detach()
                out_t_t1 = F.softmax(y_t_w, dim=1)
                pseudo_mask = out_t_t1.argmax(dim=1)
                gl = np.unique(pseudo_mask.tolist())
                for c in range(len(gl)):
                    c_idx = (pseudo_mask == gl[c]).nonzero().squeeze()
                    c_feat = torch.index_select(f_t_w, 0, c_idx)
                    c_ctr = torch.mean(c_feat, dim=0)
                    target_center_feat1[gl[c], :] = 0.5 * target_center_feat1[gl[c], :].detach() + (1 - 0.5) * c_ctr.squeeze().detach()
                out_t_t2 = F.softmax(y_t_s1, dim=1)
                pseudo_mask = out_t_t2.argmax(dim=1)
                gl = np.unique(pseudo_mask.tolist())
                for c in range(len(gl)):
                    c_idx = (pseudo_mask == gl[c]).nonzero().squeeze()
                    c_feat = torch.index_select(f_t_s1, 0, c_idx)
                    c_ctr = torch.mean(c_feat, dim=0)
                    target_center_feat2[gl[c], :] = 0.5 * target_center_feat2[gl[c], :].detach() + (1 - 0.5) * c_ctr.squeeze().detach()
            target_center1 = target_center_feat1.detach()
            target_center2 = target_center_feat2.detach()
            weight_1, _ = get_prototype_weight(target_center1, f_t_w, num_classes)
            weight_2, _ = get_prototype_weight(target_center2, f_t_w, num_classes)
            pred_weight_1 = y_t_w * weight_1
            mask_u_w_1 = pred_weight_1.argmax(dim=1)
            pred_weight_2 = y_t_s1 * weight_2
            mask_u_w_2 = pred_weight_2.argmax(dim=1)

            zero = torch.tensor([0]).to(DEVICE)
            if epoch > cfg.pretrain_epoch:
                y_t_t, _ = model(x_t_w, grad_reverse=True)
                out_t_t = F.softmax(y_t_t, dim=1)
                prob1_t = torch.sum(out_t_t[:, :num_classes - 1], 1).view(-1, 1)
                prob2_t = out_t_t[:, num_classes - 1].contiguous().view(-1, 1)
                esl_loss = bce_loss(prob1_t, prob2_t)
                num_lb, num_ulb = x_s.shape[0], x_t_w.shape[0]
                preds, preds_fp = model(torch.cat((x_s, x_t_w)), need_fp=True)
                pred_s, pred_u_w = preds.split([num_lb, num_ulb])
                pred_u_w = pred_u_w.detach()
                pred_u_w = F.softmax(pred_u_w, dim=1)
                pred_u_w_fp = preds_fp[num_lb:]
                pred_u_w_fp = F.softmax(pred_u_w_fp, dim=1)
                pred_u_s, _ = model(torch.cat((x_t_s1, x_t_s2)))
                pred_u_s1, pred_u_s2 = pred_u_s.chunk(2)
                pred_u_s1 = F.softmax(pred_u_s1, dim=1)
                pred_u_s2 = F.softmax(pred_u_s2, dim=1)
                unknown_csl = unknown_csl_fn(logits_s1=pred_u_s1, logits_s2=pred_u_s2, pred_u_w_fp=pred_u_w_fp,
                                             mask_u_1=mask_u_w_1, mask_u_2=mask_u_w_2).to(DEVICE)
                known_csl = known_csl_fn(logits_s1=pred_u_s1, logits_s2=pred_u_s2, pred_u_w_fp=pred_u_w_fp,
                                         mask_u_1=mask_u_w_1, mask_u_2=mask_u_w_2, pred_u_w=pred_u_w).to(DEVICE)
                _, prt_loss = get_prototype_weight(center_feat, f_t_w, num_classes)
                adv_loss = domain_adv(f_s, f_t_w)
            else:
                unknown_csl = known_csl = prt_loss = esl_loss = adv_loss = zero
            sce_loss = F.cross_entropy(y_s, labels_s)
            ctl_loss = ctl_fn(f_t)
            csl_loss = unknown_csl + known_csl
            loss = sce_loss + esl_loss + csl_loss + 0.5 * (prt_loss + adv_loss + ctl_loss)
            parts = dict(sce=sce_loss, esl=esl_loss, csl=csl_loss, prt=prt_loss, adv=adv_loss, ctl=ctl_loss)
            if not bool(torch.isfinite(loss).all()):
                raise FloatingPointError(f'non-finite loss at epoch {epoch} iter {i}: ' +
                                         ', '.join(f'{k}={float(v.detach().float().mean()):.4g}' for k, v in parts.items()))
            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()
            lr_scheduler.step()
            step += 1
            if step % cfg.print_freq == 0 or step == cfg.steps:
                lv = float(loss.detach().float().sum())
                trace.append(lv)
                log(f'  epoch {epoch + 1}/{cfg.epochs} step {step}/{cfg.steps} loss={lv:.4f} ' +
                    ' '.join(f'{k}={float(v.detach().float().sum()):.4f}' for k, v in parts.items()) +
                    f' ({time.time() - t0:.0f}s)')

    @torch.no_grad()
    def infer(X):
        model.eval()
        tf = _original_tf()
        P, Fz = [], []
        for a in range(0, len(X), 256):
            xb = torch.as_tensor(np.stack([tf(x.T) for x in X[a:a + 256]])).to(DEVICE)
            f = model.bottleneck(model.backbone(xb))
            P.append(model.head(f).argmax(1).cpu()); Fz.append(f.double().cpu())
        p, f = torch.cat(P).numpy(), torch.cat(Fz).numpy()
        if not np.isfinite(f).all():
            raise FloatingPointError('non-finite MFCL feature')
        return p, f

    p_ad, f_ad = infer(cs.X_adapt)
    p_ev, f_ev = infer(cs.X_eval)
    rej_ad, rej_ev = p_ad == num_classes - 1, p_ev == num_classes - 1
    lab_k, info = DC.kmeans_unknown(f_ad[rej_ad], f_ev[rej_ev], k=N_UNKNOWN_CLUSTERS, seed=seed)
    final = np.where(rej_ev, 0, np.asarray(known)[np.minimum(p_ev, len(known) - 1)]).astype(np.int64)
    final[rej_ev] = 100 + lab_k
    extra = dict(n_adapt_rejected=int(rej_ad.sum()), n_eval_rejected=int(rej_ev.sum()), steps=int(step),
                 wall_seconds=float(time.time() - t0), config=str(asdict(cfg)))
    log(f'[mfcl] done steps={step} n_adapt_rejected={int(rej_ad.sum())} n_eval_rejected={int(rej_ev.sum())} '
        f'clu_status={info["status"]} ({time.time() - t0:.0f}s)')
    return final, N_UNKNOWN_CLUSTERS, info['status'], extra
