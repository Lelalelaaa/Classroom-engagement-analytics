"""Scoring for the offline evaluation: detection recall, per-label P/R/F1, breakdowns."""
from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Optional

import numpy as np

ATTENTIVE_STATES = {"on_task", "desk_work"}
CORE_LABELS = ("on_task", "desk_work", "off_task")


@dataclass
class Case:
    """One annotated student in one frame, with whatever the pipeline said."""
    truth: str
    predicted: Optional[str]
    size_px: int
    row: Optional[int]
    detected: bool
    probs: Optional[dict[str, float]] = None


@dataclass
class Scorer:
    cases: list[Case] = field(default_factory=list)

    def add(self, truth: str, predicted: Optional[str], size_px: int,
            row: Optional[int], detected: bool,
            probs: Optional[dict[str, float]] = None) -> None:
        self.cases.append(Case(truth, predicted, size_px, row, detected, probs))

    def report(self) -> dict:
        return {
            "n_annotated":      len(self.cases),
            "detection_recall": self._detection_recall(self.cases),
            "overall":          self._classification(self.cases),
            "by_row":           self._grouped(lambda c: c.row, "row"),
            "by_face_px":       self._grouped(lambda c: _size_bucket(c.size_px), "face_px"),
        }

    def _grouped(self, key, label: str) -> dict:
        groups: dict = defaultdict(list)
        for case in self.cases:
            groups[key(case)].append(case)
        return {
            str(k): {
                "n": len(v),
                "detection_recall": self._detection_recall(v),
                **self._classification(v),
            }
            for k, v in sorted(groups.items(), key=lambda kv: (kv[0] is None, kv[0]))
        }

    @staticmethod
    def _detection_recall(cases: list[Case]) -> Optional[float]:
        """
        Share of annotated students the detector found at all.

        Tracked separately from classification because an undetected student is
        a different failure: they vanish from the denominator instead of
        lowering the score, so poor recall inflates engagement rather than
        depressing it.
        """
        if not cases:
            return None
        return round(sum(1 for c in cases if c.detected) / len(cases), 4)

    @staticmethod
    def _classification(cases: list[Case]) -> dict:
        n_total = len(cases)
        n_unknown = sum(1 for c in cases if c.detected and c.predicted == "unknown")
        n_undetected = sum(1 for c in cases if not c.detected)
        scored = [c for c in cases if c.predicted is not None and c.predicted != "unknown"]

        confusion_full = _build_full_confusion(cases)
        per_label = _per_label_metrics(cases, scored)
        macro_f1 = _mean_or_none([per_label[l]["f1"] for l in CORE_LABELS])
        macro_f1_all = _mean_or_none([per_label[l]["f1_all"] for l in CORE_LABELS])
        present_f1s = [per_label[l]["f1_all"] for l in CORE_LABELS if per_label[l]["f1_all"] is not None]
        worst_class_f1 = _round_or_none(min(present_f1s)) if present_f1s else None

        if not scored:
            return {
                "n_total":            n_total,
                "n_scored":           0,
                "n_unknown":          n_unknown,
                "n_undetected":       n_undetected,
                "accuracy":           None,
                "accuracy_all":       0.0 if n_total else None,
                "precision":          None,
                "recall":             None,
                "binary_f1":          None,
                "off_task_precision": None,
                "off_task_recall":    None,
                "balanced_accuracy":  None,
                "mcc":                None,
                "cohen_kappa":        None,
                "macro_f1":           macro_f1,
                "macro_f1_all":       macro_f1_all,
                "worst_class_f1":     worst_class_f1,
                "per_label":          per_label,
                "confusion":          {},
                "confusion_full":     confusion_full,
            }

        confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for c in scored:
            confusion[c.truth][c.predicted] += 1

        correct = sum(1 for c in scored if c.truth == c.predicted)

        # Binary view: attentive (on-task or desk-work) vs off-task.
        tp = float(sum(1 for c in scored if c.truth in ATTENTIVE_STATES and c.predicted in ATTENTIVE_STATES))
        fp = float(sum(1 for c in scored if c.truth not in ATTENTIVE_STATES and c.predicted in ATTENTIVE_STATES))
        fn = float(sum(1 for c in scored if c.truth in ATTENTIVE_STATES and c.predicted not in ATTENTIVE_STATES))
        tn = float(sum(1 for c in scored if c.truth not in ATTENTIVE_STATES and c.predicted not in ATTENTIVE_STATES))

        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        f1 = _f1(precision, recall)

        off_task_precision = tn / (tn + fn) if (tn + fn) else None
        off_task_recall = tn / (tn + fp) if (tn + fp) else None
        balanced_accuracy = (
            (recall + off_task_recall) / 2
            if recall is not None and off_task_recall is not None
            else None
        )
        mcc_denom = math.sqrt(max(0.0, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = (tp * tn - fp * fn) / mcc_denom if mcc_denom else None
        cohen_kappa = _cohen_kappa(scored)

        out = {
            "n_total":            n_total,
            "n_scored":           len(scored),
            "n_unknown":          n_unknown,
            "n_undetected":       n_undetected,
            "accuracy":           round(correct / len(scored), 4),
            "accuracy_all":       round(correct / n_total, 4) if n_total else None,
            "precision":          _round_or_none(precision),
            "recall":             _round_or_none(recall),
            "binary_f1":          _round_or_none(f1),
            "off_task_precision": _round_or_none(off_task_precision),
            "off_task_recall":    _round_or_none(off_task_recall),
            "balanced_accuracy":  _round_or_none(balanced_accuracy),
            "mcc":                _round_or_none(mcc),
            "cohen_kappa":        _round_or_none(cohen_kappa),
            "macro_f1":           macro_f1,
            "macro_f1_all":       macro_f1_all,
            "worst_class_f1":     worst_class_f1,
            "per_label":          per_label,
            "confusion":          {t: dict(p) for t, p in confusion.items()},
            "confusion_full":     confusion_full,
        }
        with_probs = [c for c in scored if c.probs is not None]
        if with_probs:
            out["probabilistic"] = _probabilistic_metrics(with_probs)
        return out


def _per_label_metrics(cases: list[Case], scored: list[Case]) -> dict[str, dict]:
    labels = list(CORE_LABELS)
    for c in cases:
        if c.truth not in labels:
            labels.append(c.truth)

    out: dict[str, dict] = {}
    for label in labels:
        true_cases = [c for c in cases if c.truth == label]
        support = len(true_cases)
        unknown_count = sum(1 for c in true_cases if c.detected and c.predicted == "unknown")
        undetected_count = sum(1 for c in true_cases if not c.detected)
        scored_true = [c for c in true_cases if c.predicted is not None and c.predicted != "unknown"]

        tp = sum(1 for c in scored if c.truth == label and c.predicted == label)
        fp = sum(1 for c in scored if c.truth != label and c.predicted == label)
        fn_scored = sum(1 for c in scored if c.truth == label and c.predicted != label)

        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn_scored) if (tp + fn_scored) else None
        recall_all = tp / support if support else None
        f1 = _f1(precision, recall)
        f1_all = _f1(precision, recall_all)
        dropout_rate = (unknown_count + undetected_count) / support if support else None

        out[label] = {
            "support":          support,
            "scored":           len(scored_true),
            "tp":               tp,
            "fp":               fp,
            "fn_scored":        fn_scored,
            "unknown_count":    unknown_count,
            "undetected_count": undetected_count,
            "dropout_rate":     _round_or_none(dropout_rate),
            "precision":        _round_or_none(precision),
            "recall":           _round_or_none(recall),
            "recall_all":       _round_or_none(recall_all),
            "f1":               _round_or_none(f1),
            "f1_all":           _round_or_none(f1_all),
        }
    return out


def _build_full_confusion(cases: list[Case]) -> dict[str, dict[str, int]]:
    pred_cols = list(CORE_LABELS) + ["unknown", "undetected"]
    truth_rows = list(CORE_LABELS)
    for c in cases:
        if c.truth not in truth_rows:
            truth_rows.append(c.truth)
        col = "undetected" if not c.detected or c.predicted is None else c.predicted
        if col not in pred_cols:
            pred_cols.append(col)

    matrix = {t: {col: 0 for col in pred_cols} for t in truth_rows}
    for c in cases:
        col = "undetected" if not c.detected or c.predicted is None else c.predicted
        matrix[c.truth][col] += 1
    return matrix


def _f1(precision: Optional[float], recall: Optional[float]) -> Optional[float]:
    if precision is None or recall is None or (precision + recall) <= 0.0:
        return None
    return 2.0 * precision * recall / (precision + recall)


def _round_or_none(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 4)


def _mean_or_none(values: list[Optional[float]]) -> Optional[float]:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 4)


def _size_bucket(px: int) -> str:
    for edge in (24, 40, 60, 80, 120):
        if px < edge:
            return f"<{edge}"
    return ">=120"


def _cohen_kappa(scored: list[Case]) -> Optional[float]:
    n = len(scored)
    if n == 0:
        return None
    labels = list(CORE_LABELS)
    for c in scored:
        if c.truth not in labels:
            labels.append(c.truth)
        if c.predicted is not None and c.predicted not in labels:
            labels.append(c.predicted)
    idx = {lbl: i for i, lbl in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k), dtype=np.float64)
    for c in scored:
        if c.predicted is not None:
            cm[idx[c.truth], idx[c.predicted]] += 1.0
    po = float(np.trace(cm)) / n
    pe = float(np.sum(cm.sum(axis=1) * cm.sum(axis=0))) / (n * n)
    if pe >= 1.0 - 1e-12:
        return 0.0
    return (po - pe) / (1.0 - pe)


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty(len(y_score), dtype=np.float64)
    s_sorted = y_score[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    pos_rank_sum = float(ranks[y_true == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _pr_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return None
    # Sort descending by score; break ties conservatively (negatives first? or stable)
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    tp = np.cumsum(yt)
    prec = tp / np.arange(1, len(yt) + 1, dtype=np.float64)
    return float(np.sum(prec * yt) / n_pos)


def _probabilistic_metrics(cases: list[Case]) -> dict:
    classes = list(CORE_LABELS)
    cls_to_i = {c: i for i, c in enumerate(classes)}
    valid = [c for c in cases if c.truth in cls_to_i and c.probs is not None]
    if not valid:
        return {}
    n = len(valid)
    k = len(classes)
    y_idx = np.array([cls_to_i[c.truth] for c in valid], dtype=np.int64)
    P_raw = np.array(
        [[float(c.probs.get(cls, 0.0)) for cls in classes] for c in valid],
        dtype=np.float64,
    )
    row_sums = np.sum(np.maximum(P_raw, 0.0), axis=1, keepdims=True)
    P_norm = np.where(row_sums > 0.0, np.maximum(P_raw, 0.0) / np.maximum(row_sums, 1e-12), 1.0 / k)
    P_clip = np.clip(P_norm, 1e-12, 1.0)
    P_clip = P_clip / P_clip.sum(axis=1, keepdims=True)

    nll_vec = -np.log(P_clip[np.arange(n), y_idx])
    log_loss = float(nll_vec.mean())
    Y = np.zeros((n, k), dtype=np.float64)
    Y[np.arange(n), y_idx] = 1.0
    per_class_brier: dict[str, float] = {
        cls: round(float(np.mean((P_norm[:, i] - Y[:, i]) ** 2)), 4)
        for i, cls in enumerate(classes)
    }
    brier_score = float(np.mean(np.sum((P_norm - Y) ** 2, axis=1)))

    pred_idx = P_norm.argmax(axis=1)
    conf = P_norm.max(axis=1)
    correct = (pred_idx == y_idx).astype(np.float64)
    ece = 0.0
    mce = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        if mask.any():
            gap = abs(float(correct[mask].mean()) - float(conf[mask].mean()))
            ece += (float(mask.sum()) / n) * gap
            if gap > mce:
                mce = gap

    order_desc = np.argsort(-conf, kind="mergesort")
    c_sorted = correct[order_desc]
    covs = np.arange(1, n + 1, dtype=np.float64) / n
    risks = 1.0 - np.cumsum(c_sorted) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(risks[0]) if n == 1 else float(np.trapz(risks, covs))
    idx_95 = max(0, min(n - 1, int(math.ceil(0.95 * n)) - 1))
    idx_90 = max(0, min(n - 1, int(math.ceil(0.90 * n)) - 1))
    acc_at_95_cov = float(1.0 - risks[idx_95])
    acc_at_90_cov = float(1.0 - risks[idx_90])

    nll_correct = float(np.sum(nll_vec[correct >= 0.5])) / n
    nll_error = float(np.sum(nll_vec[correct < 0.5])) / n
    total_nll = float(np.sum(nll_vec))
    top5_sum = float(np.sum(np.sort(nll_vec)[-min(5, n):]))
    top5_nll_share = top5_sum / total_nll if total_nll > 1e-8 else 0.0

    per_class_roc: dict[str, Optional[float]] = {}
    per_class_pr: dict[str, Optional[float]] = {}
    for i, cls in enumerate(classes):
        yt = (y_idx == i).astype(np.int64)
        per_class_roc[cls] = _round_or_none(_roc_auc_binary(yt, P_norm[:, i]))
        per_class_pr[cls] = _round_or_none(_pr_auc_binary(yt, P_norm[:, i]))

    y_att = np.array([1 if c.truth in ATTENTIVE_STATES else 0 for c in valid], dtype=np.int64)
    p_att = np.array(
        [sum(float(P_norm[row_i, cls_to_i[s]]) for s in ATTENTIVE_STATES if s in cls_to_i) for row_i in range(n)],
        dtype=np.float64,
    )
    binary_roc = _roc_auc_binary(y_att, p_att)

    return {
        "n_with_probs":      n,
        "log_loss":          round(log_loss, 4),
        "brier_score":       round(brier_score, 4),
        "ece":               round(ece, 4),
        "mce":               round(mce, 4),
        "aurc":              round(aurc, 5),
        "acc_at_95_cov":     round(acc_at_95_cov, 4),
        "acc_at_90_cov":     round(acc_at_90_cov, 4),
        "nll_correct":       round(nll_correct, 4),
        "nll_error":         round(nll_error, 4),
        "top5_nll_share":    round(top5_nll_share, 4),
        "per_class_brier":   per_class_brier,
        "macro_roc_auc":     _mean_or_none(list(per_class_roc.values())),
        "macro_pr_auc":      _mean_or_none(list(per_class_pr.values())),
        "binary_roc_auc":    _round_or_none(binary_roc),
        "per_class_roc_auc": per_class_roc,
        "per_class_pr_auc":  per_class_pr,
    }


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0
