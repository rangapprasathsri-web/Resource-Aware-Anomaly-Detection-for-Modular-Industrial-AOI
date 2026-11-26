"""Verify defective-pixel prevalence p, trivial F1, pixel F1-max, pixel AP, and AUPRO
from saved binary ground-truth masks and anomaly maps.
"""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from scipy.ndimage import label


def audit_pixel_metrics(gt_masks: np.ndarray, anomaly_maps: np.ndarray, paper_pix_f1_pct: float, compute_aupro: bool = True):
    y_true = (gt_masks > 0).astype(np.uint8).ravel()
    y_score = anomaly_maps.astype(np.float64).ravel()

    p = float(y_true.mean())
    trivial_f1 = (2.0 * p) / (1.0 + p) if (1.0 + p) > 0 else 0.0

    pix_auroc = float(roc_auc_score(y_true, y_score))
    pix_ap = float(average_precision_score(y_true, y_score))
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    f1s = (2.0 * prec * rec) / np.maximum(prec + rec, 1e-12)
    best_idx = int(np.argmax(f1s))
    pix_f1_max = float(f1s[best_idx])
    best_thr = float(thr[min(best_idx, len(thr) - 1)])

    out = {
        "defective_pixel_prevalence_p": round(p, 6),
        "trivial_all_anomalous_f1_pct": round(trivial_f1 * 100, 3),
        "pixel_auroc_pct": round(pix_auroc * 100, 2),
        "pixel_ap_pct": round(pix_ap * 100, 2),
        "pixel_f1_max_pct": round(pix_f1_max * 100, 2),
        "paper_pixel_f1_pct": paper_pix_f1_pct,
        "delta_f1max_minus_paper_pp": round(pix_f1_max * 100 - paper_pix_f1_pct, 2),
        "f1_max_threshold": round(best_thr, 6),
    }

    if compute_aupro:
        thresholds = np.quantile(y_score, np.linspace(0.5, 1.0, 200))
        normal_mask = (gt_masks == 0)
        n_normal = int(normal_mask.sum())
        fprs, pros = [], []
        for t in thresholds:
            pred = anomaly_maps >= t
            fpr = float((pred & normal_mask).sum()) / max(n_normal, 1)
            if fpr > 0.30:
                continue
            overlaps = []
            for gt_i, pr_i in zip(gt_masks, pred):
                cc, n_cc = label(gt_i > 0)
                for cid in range(1, n_cc + 1):
                    reg = (cc == cid)
                    overlaps.append(float((pr_i & reg).sum()) / float(reg.sum()))
            if overlaps:
                fprs.append(fpr)
                pros.append(float(np.mean(overlaps)))
        order = np.argsort(fprs)
        aupro = float(np.trapezoid(np.array(pros)[order], np.array(fprs)[order]) / 0.30) if len(fprs) > 1 else np.nan
        out["aupro_0p30_pct"] = round(aupro * 100, 2) if not np.isnan(aupro) else np.nan

    return out
