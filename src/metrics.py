import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score

def ks_stat(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))

def roc_metrics(y_true, y_prob):
    auc = float(roc_auc_score(y_true, y_prob))
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    return auc, fpr, tpr, thr

def pr_metrics(y_true, y_prob):
    ap = float(average_precision_score(y_true, y_prob))
    p, r, thr = precision_recall_curve(y_true, y_prob)
    return ap, p, r, thr
