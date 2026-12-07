import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score, log_loss)


def classification_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(labels), 2) or len(labels) == 0:
        raise ValueError("probabilities must be nonempty [N, 2]")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("invalid probabilities")
    if not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError("probabilities do not sum to one")
    if not set(labels).issubset({0, 1}):
        raise ValueError("labels must be 0=REAL, 1=FAKE")
    predictions = probabilities.argmax(1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    two_classes = len(set(labels)) == 2
    return {
        "n": len(labels), "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(np.mean(f1)), "precision_real": float(precision[0]),
        "recall_real": float(recall[0]), "f1_real": float(f1[0]),
        "precision_fake": float(precision[1]), "recall_fake": float(recall[1]),
        "f1_fake": float(f1[1]), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "roc_auc": float(roc_auc_score(labels, probabilities[:, 1])) if two_classes else None,
        "average_precision_fake": float(average_precision_score(labels, probabilities[:, 1])) if two_classes else None,
        "nll": float(log_loss(labels, probabilities, labels=[0, 1])),
    }

