"""Fixed-class metrics, without sklearn or repeated-measure pseudoreplication."""
import numpy as np


def classification(y_true, y_pred, k):
    y, p = np.asarray(y_true), np.asarray(y_pred)
    if y.ndim != 1 or p.shape != y.shape or not len(y): raise ValueError("Nonempty matching label vectors required")
    if any(a.dtype.kind not in "iu" or (a < 0).any() or (a >= k).any() for a in (y, p)):
        raise ValueError("Labels outside frozen class mapping")
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    tp = cm.diagonal().astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom != 0)
    return {"accuracy": float(tp.sum() / len(y)), "macro_f1": float(f1.mean()),
            "class_f1": f1.tolist(), "support": cm.sum(axis=1).tolist(), "confusion_matrix": cm.tolist()}
