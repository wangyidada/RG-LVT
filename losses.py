import torch
import numpy as np

for _name, _value in {
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "str": str,
}.items():
    if not hasattr(np, _name):
        setattr(np, _name, _value)

from monai.losses import FocalLoss
from sklearn.metrics import roc_auc_score


class LossFunction:
    def __init__(self, weights=[0.5, 0.5, 1]):
        self.weights = weights
    
    def run(self, preds_pos, preds_neg, pred, target):
        Loss1 = FocalLoss(to_onehot_y=True)
        Loss2 = FocalLoss(to_onehot_y=True)
        Loss3 = FocalLoss(to_onehot_y=True)

        loss_1 = Loss1(preds_pos, target)
        loss_2 = Loss2(preds_neg, (1- target))
        loss_3 = Loss3(pred, target)

        total_loss = self.weights[0] * loss_1 + self.weights[1] * loss_2 + self.weights[2] * loss_3
        loss_dict = {'loss_pos':loss_1, 'loss_neg':loss_2, 'loss_pred':loss_3, 'loss_total' : total_loss}
        return loss_dict

def Metrics(preds_pos, preds_neg, preds, targets):
    neg_targets = [(1-x) for x in targets]

    auc_1 = roc_auc_score(targets, preds_pos)
    auc_2 = roc_auc_score(neg_targets, preds_neg)
    auc_3 = roc_auc_score(targets, preds)
        
    auc_dict = {'auc_pos':auc_1, 'auc_neg':auc_2, 'auc_pred':auc_3}
    return auc_dict
