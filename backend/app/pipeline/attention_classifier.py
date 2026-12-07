"""
Stage-2 tabular ML classifier and feature utilities for ReLi.

Keeps YuNet + MediaPipe (Stage 1) unchanged as fast, privacy-preserving
feature extractors, and replaces the hand-coded if/else thresholds in
AttentionEngine._classify() with a lightweight JSON-serializable classifier
(Logistic Regression, quadratic Poly-2 LogReg, or tiny 1-hidden-layer MLP).

Extensibility for Tier 3:
    Any extra posture/behavior features (e.g. body_nose_ratio, body_rise,
    scb_prob_on_task, scb_prob_desk_work, scb_prob_off_task) can be passed
    through `extra_features` and listed in `feature_names` without changing
    the model format or inference code.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import minimize

DEFAULT_CLASSES: tuple[str, ...] = ("on_task", "desk_work", "off_task")

TIER2_FEATURE_NAMES: tuple[str, ...] = (
    "abs_dev_yaw",
    "dev_yaw",
    "dev_pitch",
    "abs_dev_roll",
    "yaw_std_3s",
    "pitch_std_3s",
    "abs_yaw_max_3s",
    "pitch_mean_3s",
    "delta_yaw",
    "delta_pitch",
    "abs_dev_nose_x",
    "dev_nose_y",
    "mp_failed",
    "yaw_x_pitch",
)

# Seat-invariant symmetric subset that avoids overfitting side-seat angles on small samples.
TIER2_COMPACT_FEATURE_NAMES: tuple[str, ...] = (
    "abs_dev_yaw",
    "dev_pitch",
    "pitch_mean_3s",
    "abs_yaw_max_3s",
    "yaw_std_3s",
    "yaw_x_pitch",
)

TIER2_COMPACT7_GAZE_FEATURE_NAMES: tuple[str, ...] = (
    *TIER2_COMPACT_FEATURE_NAMES,
    "gaze_minus_head_pitch",
)

TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES: tuple[str, ...] = (
    *TIER2_COMPACT7_GAZE_FEATURE_NAMES,
    "vlm_desk_minus_off",
)

TIER2_COMPACT9_GAZE_DUAL_VLM_FEATURE_NAMES: tuple[str, ...] = (
    *TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
    "siglip_desk_minus_off",
)

TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES: tuple[str, ...] = (
    *TIER2_COMPACT7_GAZE_FEATURE_NAMES,
    "vlm_desk_minus_phone",
    "vlm_desk_minus_other",
    "gaze_dev_pitch",
    "gaze_pitch_mean_3s",
)

TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES: tuple[str, ...] = (
    *TIER2_COMPACT7_GAZE_FEATURE_NAMES,
    "siglip_desk_minus_off",
    "gaze_dev_pitch",
    "gaze_pitch_mean_3s",
)

TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES: tuple[str, ...] = (
    *TIER2_COMPACT7_GAZE_FEATURE_NAMES,
    "gaze_dev_pitch",
    "gaze_pitch_mean_3s",
)

TIER2_BENCHMAX_V2_UNION_FEATURE_NAMES: tuple[str, ...] = tuple(
    dict.fromkeys([*TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, *TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES])
)

TIER2_BENCHMAX_V5_HEAVY_FEATURE_NAMES: tuple[str, ...] = (
    *TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
    "abs_gaze_dev_yaw",
    "abs_dev_nose_x",
)

TIER2_BENCHMAX_V5_FAST_FEATURE_NAMES: tuple[str, ...] = (
    *TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
    "abs_gaze_dev_yaw",
    "abs_dev_nose_x",
    "dev_nose_y",
)

TIER2_BENCHMAX_V5_POSE_ONLY_FEATURE_NAMES: tuple[str, ...] = (
    *TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES,
    "abs_gaze_dev_yaw",
    "abs_dev_nose_x",
    "dev_nose_y",
)

TIER2_BENCHMAX_V5_UNION_FEATURE_NAMES: tuple[str, ...] = tuple(
    dict.fromkeys([
        *TIER2_BENCHMAX_V5_HEAVY_FEATURE_NAMES,
        *TIER2_BENCHMAX_V5_FAST_FEATURE_NAMES,
        *TIER2_BENCHMAX_V5_POSE_ONLY_FEATURE_NAMES,
    ])
)


def smooth_class_probs(
    prev: Optional[dict[str, float]], raw: dict[str, float], alpha: float
) -> dict[str, float]:
    """Exponentially smooth per-class probabilities to suppress single-frame flicker."""
    if prev is None or alpha >= 1.0:
        return dict(raw)
    return {
        cls: alpha * float(p) + (1.0 - alpha) * float(prev.get(cls, p))
        for cls, p in raw.items()
    }


def hmm_filter_probs(
    prev: Optional[dict[str, float]],
    raw: dict[str, float],
    dt: float = 0.5,
    stay_1s: float = 0.88,
    gamma: float = 0.40,
) -> dict[str, float]:
    """Time-aware causal HMM forward filter (FPS-independent stickiness + likelihood tempering)."""
    classes = list(raw.keys())
    k = len(classes)
    if k == 0:
        return {}
    p_raw = np.array([max(1e-9, float(raw[c])) for c in classes], dtype=np.float64)
    em = p_raw ** float(gamma)

    if prev is None:
        post = em
    else:
        dt_clamped = max(0.05, min(5.0, float(dt)))
        stay = float(np.clip(float(stay_1s) ** dt_clamped, 1.0 / k, 0.9999))
        off_diag = (1.0 - stay) / max(1, k - 1) if k > 1 else 0.0
        T = np.full((k, k), off_diag, dtype=np.float64)
        np.fill_diagonal(T, stay)
        p_prev = np.array([max(0.0, float(prev.get(c, 1.0 / k))) for c in classes], dtype=np.float64)
        prev_sum = float(p_prev.sum())
        p_prev = p_prev / prev_sum if prev_sum > 1e-12 else np.full(k, 1.0 / k)
        post = (p_prev @ T) * em

    total = float(post.sum())
    if total <= 1e-12 or not np.isfinite(total):
        post = np.full(k, 1.0 / k)
    else:
        post = post / total
    return {c: float(post[i]) for i, c in enumerate(classes)}


def compute_yunet_geometry(landmarks: Optional[np.ndarray]) -> Optional[tuple[float, float]]:
    """
    Extract scale-invariant nose offsets from YuNet's 5 facial landmarks:
        0: right_eye, 1: left_eye, 2: nose, 3: right_mouth, 4: left_mouth

    Returns (nose_eye_offset, nose_vertical_ratio), or None if the landmarks
    are missing/zero-initialized (e.g. unit-test FaceDetection stubs).
    """
    if landmarks is None:
        return None
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.shape != (5, 2) or not np.all(np.isfinite(lm)):
        return None

    right_eye, left_eye, nose, right_mouth, left_mouth = lm
    eye_mid = 0.5 * (right_eye + left_eye)
    mouth_mid = 0.5 * (right_mouth + left_mouth)

    inter_eye = float(np.linalg.norm(left_eye - right_eye))
    eye_to_mouth = abs(float(mouth_mid[1] - eye_mid[1]))
    if inter_eye < 1e-3 or eye_to_mouth < 1e-3:
        return None

    nose_eye_offset = float((nose[0] - eye_mid[0]) / inter_eye)
    nose_vertical_ratio = float((nose[1] - eye_mid[1]) / eye_to_mouth)
    return nose_eye_offset, nose_vertical_ratio


@dataclass
class TabularAttentionClassifier:
    """Lightweight JSON-serializable tabular classifier (<0.1 ms/face on CPU)."""

    model_type: str                     # "logreg" | "mlp" | "binary_logreg" | "hierarchical_logreg" | "blend" | "cascade_logreg"
    classes: list[str]
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray
    weights: dict[str, np.ndarray]
    poly_squared: bool = False
    min_confidence: float = 0.0
    metadata: dict = field(default_factory=dict)
    temporal_filter: str = "ema"        # "ema" | "hmm"
    hmm_stay_1s: float = 0.88
    hmm_gamma: float = 0.40
    blend_weight: float = 0.5
    temperature: float = 1.0
    cascade_feature: str = ""
    cascade_tau: Optional[float] = None
    cascade_max_yaw: Optional[float] = None
    submodels: dict[str, "TabularAttentionClassifier"] = field(default_factory=dict)

    def _should_use_fast(self, features: dict[str, float]) -> bool:
        """Return True when cascade should bypass heavy VLM head and use fast head."""
        if self.cascade_tau is None or "fast" not in self.submodels or not self.cascade_feature:
            return False
        if float(features.get("_force_fast", 0.0)) > 0.5:
            return True
        sig_val = abs(float(features.get(self.cascade_feature, 0.0)))
        if sig_val <= 1e-6 or sig_val >= self.cascade_tau:
            return True
        if self.cascade_max_yaw is not None and float(features.get("abs_dev_yaw", 0.0)) >= self.cascade_max_yaw:
            return True
        return False

    def _vectorize(self, features: dict[str, float]) -> np.ndarray:
        raw = np.array(
            [float(features.get(name, 0.0)) for name in self.feature_names],
            dtype=np.float64,
        )
        std = np.maximum(self.std, 1e-6)
        x_std = np.clip((raw - self.mean) / std, -10.0, 10.0)
        if self.poly_squared and self.model_type == "logreg":
            return np.concatenate([x_std, x_std * x_std])
        return x_std

    def predict_positive_proba(self, features: dict[str, float]) -> float:
        """Predict scalar P(positive) for a `binary_logreg` head."""
        if self.model_type != "binary_logreg":
            raise ValueError(f"predict_positive_proba requires binary_logreg, got {self.model_type!r}")
        x = self._vectorize(features)
        z = float(np.clip(float(x @ self.weights["w"] + self.weights["b"][0]), -30.0, 30.0))
        return float(1.0 / (1.0 + np.exp(-z)))

    def predict_proba(self, features: dict[str, float]) -> dict[str, float]:
        if self.model_type == "logreg":
            x = self._vectorize(features)
            probs = _softmax_1d(x @ self.weights["W"] + self.weights["b"])
            out = {cls: float(p) for cls, p in zip(self.classes, probs)}
        elif self.model_type == "mlp":
            x = self._vectorize(features)
            h = np.tanh(x @ self.weights["W1"] + self.weights["b1"])
            probs = _softmax_1d(h @ self.weights["W2"] + self.weights["b2"])
            out = {cls: float(p) for cls, p in zip(self.classes, probs)}
        elif self.model_type == "binary_logreg":
            p_pos = self.predict_positive_proba(features)
            if len(self.classes) == 2:
                out = {self.classes[0]: 1.0 - p_pos, self.classes[1]: p_pos}
            else:
                out = {self.classes[0]: p_pos}
        elif self.model_type == "hierarchical_logreg":
            p_on = self.submodels["stage1"].predict_positive_proba(features)
            p_d_given_not = self.submodels["stage2"].predict_positive_proba(features)
            out = {
                "on_task":   p_on,
                "desk_work": (1.0 - p_on) * p_d_given_not,
                "off_task":  (1.0 - p_on) * (1.0 - p_d_given_not),
            }
            out = {c: float(out[c]) for c in self.classes}
        elif self.model_type == "blend":
            if "pose_only" in self.submodels and float(features.get("_desk_clipped", 0.0)) > 0.5:
                return self.submodels["pose_only"].predict_proba(features)
            if self._should_use_fast(features):
                return self.submodels["fast"].predict_proba(features)
            p_flat = self.submodels["flat"].predict_proba(features)
            p_hier = self.submodels["hier"].predict_proba(features)
            w = float(self.blend_weight)
            out = {c: (1.0 - w) * p_flat[c] + w * p_hier[c] for c in self.classes}
        elif self.model_type == "cascade_logreg":
            if "pose_only" in self.submodels and float(features.get("_desk_clipped", 0.0)) > 0.5:
                return self.submodels["pose_only"].predict_proba(features)
            if self._should_use_fast(features):
                return self.submodels["fast"].predict_proba(features)
            out = self.submodels["heavy"].predict_proba(features)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type!r}")

        if abs(float(self.temperature) - 1.0) > 1e-4 and len(out) > 1:
            arr = np.array([max(1e-12, out[c]) for c in self.classes], dtype=np.float64)
            scaled = _softmax_1d(np.log(arr) / float(self.temperature))
            out = {c: float(scaled[i]) for i, c in enumerate(self.classes)}
        return out

    def predict(self, features: dict[str, float]):
        from .engagement_engine import AttentionState

        probs = self.predict_proba(features)
        best_cls, best_p = max(probs.items(), key=lambda kv: kv[1])
        if best_p < self.min_confidence:
            return AttentionState.UNKNOWN
        return AttentionState(best_cls)

    def to_dict(self) -> dict:
        payload = {
            "model_type":      self.model_type,
            "classes":         list(self.classes),
            "feature_names":   list(self.feature_names),
            "mean":            self.mean.tolist(),
            "std":             self.std.tolist(),
            "weights":         {k: v.tolist() for k, v in self.weights.items()},
            "poly_squared":    bool(self.poly_squared),
            "min_confidence":  float(self.min_confidence),
            "metadata":        self.metadata,
            "temporal_filter": self.temporal_filter,
            "hmm_stay_1s":     float(self.hmm_stay_1s),
            "hmm_gamma":       float(self.hmm_gamma),
            "blend_weight":    float(self.blend_weight),
            "temperature":     float(self.temperature),
            "cascade_feature": self.cascade_feature,
            "cascade_tau":     self.cascade_tau,
            "cascade_max_yaw": self.cascade_max_yaw,
        }
        if self.submodels:
            payload["submodels"] = {k: v.to_dict() for k, v in self.submodels.items()}
        return payload

    @classmethod
    def from_dict(cls, data: dict) -> "TabularAttentionClassifier":
        subs = {
            k: cls.from_dict(v)
            for k, v in (data.get("submodels") or {}).items()
        }
        tau_raw = data.get("cascade_tau")
        max_yaw_raw = data.get("cascade_max_yaw")
        return cls(
            model_type=data["model_type"],
            classes=list(data["classes"]),
            feature_names=list(data["feature_names"]),
            mean=np.asarray(data["mean"], dtype=np.float64),
            std=np.asarray(data["std"], dtype=np.float64),
            weights={k: np.asarray(v, dtype=np.float64) for k, v in (data.get("weights") or {}).items()},
            poly_squared=bool(data.get("poly_squared", False)),
            min_confidence=float(data.get("min_confidence", 0.0)),
            metadata=dict(data.get("metadata") or {}),
            temporal_filter=str(data.get("temporal_filter", "ema")),
            hmm_stay_1s=float(data.get("hmm_stay_1s", 0.88)),
            hmm_gamma=float(data.get("hmm_gamma", 0.40)),
            blend_weight=float(data.get("blend_weight", 0.5)),
            temperature=float(data.get("temperature", 1.0)),
            cascade_feature=str(data.get("cascade_feature", "")),
            cascade_tau=None if tau_raw is None else float(tau_raw),
            cascade_max_yaw=None if max_yaw_raw is None else float(max_yaw_raw),
            submodels=subs,
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TabularAttentionClassifier":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _softmax_2d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _prepare_training_data(
    X: np.ndarray,
    y: list[str] | np.ndarray,
    classes: tuple[str, ...] | list[str],
    class_weight: Optional[str],
):
    X_arr = np.asarray(X, dtype=np.float64)
    mean = X_arr.mean(axis=0)
    std = np.maximum(X_arr.std(axis=0), 1e-6)
    X_std = np.clip((X_arr - mean) / std, -10.0, 10.0)

    cls_list = list(classes)
    cls_to_idx = {c: i for i, c in enumerate(cls_list)}
    y_idx = np.array([cls_to_idx[str(lbl)] for lbl in y], dtype=np.int64)

    n = len(y_idx)
    k = len(cls_list)
    Y_onehot = np.zeros((n, k), dtype=np.float64)
    Y_onehot[np.arange(n), y_idx] = 1.0

    if class_weight == "balanced":
        counts = np.bincount(y_idx, minlength=k).astype(np.float64)
        inv = np.where(counts > 0, n / (k * np.maximum(counts, 1.0)), 0.0)
        sw = inv[y_idx]
        sw = sw / max(1e-12, float(sw.mean()))
    else:
        sw = np.ones(n, dtype=np.float64)

    return X_std, y_idx, Y_onehot, sw, mean, std, cls_list


def fit_logreg(
    X: np.ndarray,
    y: list[str] | np.ndarray,
    feature_names: list[str] | tuple[str, ...] = TIER2_FEATURE_NAMES,
    classes: list[str] | tuple[str, ...] = DEFAULT_CLASSES,
    l2: float = 1.0,
    poly_squared: bool = False,
    class_weight: Optional[str] = "balanced",
    min_confidence: float = 0.0,
    metadata: Optional[dict] = None,
) -> TabularAttentionClassifier:
    """Fit L2-regularized multinomial logistic regression with L-BFGS-B."""
    X_std, y_idx, Y_onehot, sw, mean, std, cls_list = _prepare_training_data(
        X, y, classes, class_weight
    )
    Xp = np.hstack([X_std, X_std * X_std]) if poly_squared else X_std
    n, d = Xp.shape
    k = len(cls_list)
    w_size = d * k

    def loss_and_grad(theta: np.ndarray):
        W = theta[:w_size].reshape(d, k)
        b = theta[w_size:]
        logits = Xp @ W + b
        probs = _softmax_2d(logits)
        p_true = np.clip(probs[np.arange(n), y_idx], 1e-12, 1.0)
        ce = -np.sum(sw * np.log(p_true)) / n
        reg = 0.5 * (l2 / n) * float(np.sum(W * W))

        diff = (probs - Y_onehot) * (sw[:, None] / n)
        dW = Xp.T @ diff + (l2 / n) * W
        db = diff.sum(axis=0)
        return float(ce + reg), np.concatenate([dW.ravel(), db])

    init = np.zeros(w_size + k, dtype=np.float64)
    res = minimize(loss_and_grad, init, method="L-BFGS-B", jac=True, options={"maxiter": 500})
    W = res.x[:w_size].reshape(d, k)
    b = res.x[w_size:]

    return TabularAttentionClassifier(
        model_type="logreg",
        classes=cls_list,
        feature_names=list(feature_names),
        mean=mean,
        std=std,
        weights={"W": W, "b": b},
        poly_squared=poly_squared,
        min_confidence=min_confidence,
        metadata={**(metadata or {}), "l2": l2, "converged": bool(res.success)},
    )


def fit_mlp(
    X: np.ndarray,
    y: list[str] | np.ndarray,
    feature_names: list[str] | tuple[str, ...] = TIER2_FEATURE_NAMES,
    classes: list[str] | tuple[str, ...] = DEFAULT_CLASSES,
    hidden: int = 12,
    l2: float = 1.0,
    seed: int = 42,
    class_weight: Optional[str] = "balanced",
    min_confidence: float = 0.0,
    metadata: Optional[dict] = None,
) -> TabularAttentionClassifier:
    """Fit a compact 1-hidden-layer tanh MLP with L-BFGS-B."""
    X_std, y_idx, Y_onehot, sw, mean, std, cls_list = _prepare_training_data(
        X, y, classes, class_weight
    )
    n, d = X_std.shape
    k = len(cls_list)

    n_w1 = d * hidden
    n_b1 = hidden
    n_w2 = hidden * k

    def unpack(theta: np.ndarray):
        i1 = n_w1
        i2 = i1 + n_b1
        i3 = i2 + n_w2
        return (
            theta[:i1].reshape(d, hidden),
            theta[i1:i2],
            theta[i2:i3].reshape(hidden, k),
            theta[i3:],
        )

    def loss_and_grad(theta: np.ndarray):
        W1, b1, W2, b2 = unpack(theta)
        Z1 = X_std @ W1 + b1
        A1 = np.tanh(Z1)
        logits = A1 @ W2 + b2
        probs = _softmax_2d(logits)

        p_true = np.clip(probs[np.arange(n), y_idx], 1e-12, 1.0)
        ce = -np.sum(sw * np.log(p_true)) / n
        reg = 0.5 * (l2 / n) * float(np.sum(W1 * W1) + np.sum(W2 * W2))

        diff = (probs - Y_onehot) * (sw[:, None] / n)
        dW2 = A1.T @ diff + (l2 / n) * W2
        db2 = diff.sum(axis=0)
        dA1 = diff @ W2.T
        dZ1 = dA1 * (1.0 - A1 * A1)
        dW1 = X_std.T @ dZ1 + (l2 / n) * W1
        db1 = dZ1.sum(axis=0)

        grad = np.concatenate([dW1.ravel(), db1, dW2.ravel(), db2])
        return float(ce + reg), grad

    rng = np.random.default_rng(seed)
    w1_init = rng.normal(0.0, np.sqrt(1.0 / max(1, d)), size=(d, hidden))
    b1_init = np.zeros(hidden, dtype=np.float64)
    w2_init = rng.normal(0.0, np.sqrt(1.0 / max(1, hidden)), size=(hidden, k))
    b2_init = np.zeros(k, dtype=np.float64)
    init = np.concatenate([w1_init.ravel(), b1_init, w2_init.ravel(), b2_init])

    res = minimize(loss_and_grad, init, method="L-BFGS-B", jac=True, options={"maxiter": 600})
    W1, b1, W2, b2 = unpack(res.x)

    return TabularAttentionClassifier(
        model_type="mlp",
        classes=cls_list,
        feature_names=list(feature_names),
        mean=mean,
        std=std,
        weights={"W1": W1, "b1": b1, "W2": W2, "b2": b2},
        poly_squared=False,
        min_confidence=min_confidence,
        metadata={**(metadata or {}), "hidden": hidden, "l2": l2, "converged": bool(res.success)},
    )


def _matrix_for_subset(rows: list[dict[str, float]], feature_names: list[str] | tuple[str, ...]) -> np.ndarray:
    return np.array(
        [[float(r.get(name, 0.0)) for name in feature_names] for r in rows],
        dtype=np.float64,
    )


def fit_binary_logreg(
    X: np.ndarray,
    y_binary: np.ndarray | list[int],
    feature_names: list[str] | tuple[str, ...],
    positive_label: str = "positive",
    l2: float = 1.0,
    balanced: bool = True,
    metadata: Optional[dict] = None,
) -> TabularAttentionClassifier:
    """Fit an L2-regularized binary logistic regression head (`binary_logreg`)."""
    X_arr = np.asarray(X, dtype=np.float64)
    mean = X_arr.mean(axis=0)
    std = np.maximum(X_arr.std(axis=0), 1e-6)
    X_std = np.clip((X_arr - mean) / std, -10.0, 10.0)
    n, d = X_std.shape
    y_bin = np.asarray(y_binary, dtype=np.float64)

    if balanced:
        p1 = max(1.0, float(y_bin.sum()))
        p0 = max(1.0, float(n - p1))
        sw = np.where(y_bin > 0.5, n / (2.0 * p1), n / (2.0 * p0))
        sw /= max(1e-12, float(sw.mean()))
    else:
        sw = np.ones(n, dtype=np.float64)

    def loss_and_grad(theta: np.ndarray):
        w, b = theta[:d], theta[d]
        z = np.clip(X_std @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -np.mean(
            sw * (y_bin * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y_bin) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        ) + 0.5 * (l2 / n) * float(np.sum(w * w))
        diff = (p - y_bin) * (sw / n)
        return float(loss), np.concatenate([X_std.T @ diff + (l2 / n) * w, [diff.sum()]])

    res = minimize(loss_and_grad, np.zeros(d + 1, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": 400})
    return TabularAttentionClassifier(
        model_type="binary_logreg",
        classes=[positive_label],
        feature_names=list(feature_names),
        mean=mean,
        std=std,
        weights={"w": res.x[:d], "b": np.array([res.x[d]], dtype=np.float64)},
        metadata={**(metadata or {}), "l2": l2, "balanced": balanced, "converged": bool(res.success)},
    )


def fit_hierarchical_logreg(
    feature_dicts: list[dict[str, float]],
    y: list[str],
    stage1_features: list[str] | tuple[str, ...],
    stage2_features: list[str] | tuple[str, ...],
    classes: list[str] | tuple[str, ...] = DEFAULT_CLASSES,
    l2_stage1: float = 3.0,
    l2_stage2: float = 3.0,
    temporal_filter: str = "ema",
    hmm_stay_1s: float = 0.88,
    hmm_gamma: float = 0.40,
    min_confidence: float = 0.0,
    metadata: Optional[dict] = None,
) -> TabularAttentionClassifier:
    """Fit a disentangled 2-stage hierarchical classifier (`on_task` then `desk_work vs off_task`)."""
    X1 = _matrix_for_subset(feature_dicts, stage1_features)
    y1 = np.array([1 if lbl == "on_task" else 0 for lbl in y], dtype=np.float64)
    m1 = fit_binary_logreg(X1, y1, stage1_features, positive_label="on_task", l2=l2_stage1, balanced=False)

    non_on = [(fd, lbl) for fd, lbl in zip(feature_dicts, y) if lbl != "on_task"]
    X2 = _matrix_for_subset([fd for fd, _ in non_on], stage2_features)
    y2 = np.array([1 if lbl == "desk_work" else 0 for _, lbl in non_on], dtype=np.float64)
    m2 = fit_binary_logreg(X2, y2, stage2_features, positive_label="desk_work", l2=l2_stage2, balanced=True)

    union_feats = list(dict.fromkeys([*stage1_features, *stage2_features]))
    return TabularAttentionClassifier(
        model_type="hierarchical_logreg",
        classes=list(classes),
        feature_names=union_feats,
        mean=np.zeros(len(union_feats), dtype=np.float64),
        std=np.ones(len(union_feats), dtype=np.float64),
        weights={},
        min_confidence=min_confidence,
        temporal_filter=temporal_filter,
        hmm_stay_1s=hmm_stay_1s,
        hmm_gamma=hmm_gamma,
        submodels={"stage1": m1, "stage2": m2},
        metadata=dict(metadata or {}),
    )


def fit_blend_classifier(
    feature_dicts: list[dict[str, float]],
    y: list[str],
    flat_features: list[str] | tuple[str, ...],
    stage1_features: list[str] | tuple[str, ...],
    stage2_features: list[str] | tuple[str, ...],
    classes: list[str] | tuple[str, ...] = DEFAULT_CLASSES,
    l2: float = 3.0,
    blend_weight: float = 0.5,
    temporal_filter: str = "hmm",
    hmm_stay_1s: float = 0.88,
    hmm_gamma: float = 0.40,
    cascade_feature: str = "",
    cascade_tau: Optional[float] = None,
    fast_flat_features: Optional[list[str] | tuple[str, ...]] = None,
    fast_stage2_features: Optional[list[str] | tuple[str, ...]] = None,
    min_confidence: float = 0.0,
    metadata: Optional[dict] = None,
) -> TabularAttentionClassifier:
    """Fit a Flat + Hierarchical Blend classifier with optional 2-tier fast cascade head."""
    X_flat = _matrix_for_subset(feature_dicts, flat_features)
    flat_clf = fit_logreg(X_flat, y, feature_names=flat_features, classes=classes, l2=l2, class_weight="balanced")
    hier_clf = fit_hierarchical_logreg(
        feature_dicts, y, stage1_features, stage2_features,
        classes=classes, l2_stage1=l2, l2_stage2=l2,
    )
    submodels: dict[str, TabularAttentionClassifier] = {"flat": flat_clf, "hier": hier_clf}
    union_feats = list(dict.fromkeys([*flat_features, *stage1_features, *stage2_features]))

    if cascade_tau is not None and fast_flat_features and fast_stage2_features:
        fast_flat = fit_logreg(
            _matrix_for_subset(feature_dicts, fast_flat_features), y,
            feature_names=fast_flat_features, classes=classes, l2=l2, class_weight="balanced",
        )
        fast_hier = fit_hierarchical_logreg(
            feature_dicts, y, stage1_features, fast_stage2_features,
            classes=classes, l2_stage1=l2, l2_stage2=l2,
        )
        fast_feats = list(dict.fromkeys([*fast_flat_features, *stage1_features, *fast_stage2_features]))
        submodels["fast"] = TabularAttentionClassifier(
            model_type="blend",
            classes=list(classes),
            feature_names=fast_feats,
            mean=np.zeros(len(fast_feats), dtype=np.float64),
            std=np.ones(len(fast_feats), dtype=np.float64),
            weights={},
            blend_weight=blend_weight,
            submodels={"flat": fast_flat, "hier": fast_hier},
        )
        union_feats = list(dict.fromkeys([*union_feats, *fast_feats]))

    return TabularAttentionClassifier(
        model_type="blend",
        classes=list(classes),
        feature_names=union_feats,
        mean=np.zeros(len(union_feats), dtype=np.float64),
        std=np.ones(len(union_feats), dtype=np.float64),
        weights={},
        min_confidence=min_confidence,
        temporal_filter=temporal_filter,
        hmm_stay_1s=hmm_stay_1s,
        hmm_gamma=hmm_gamma,
        blend_weight=blend_weight,
        cascade_feature=cascade_feature,
        cascade_tau=cascade_tau,
        submodels=submodels,
        metadata=dict(metadata or {}),
    )


def fit_cascade_logreg(
    feature_dicts: list[dict[str, float]],
    y: list[str],
    heavy_features: list[str] | tuple[str, ...],
    fast_features: list[str] | tuple[str, ...],
    classes: list[str] | tuple[str, ...] = DEFAULT_CLASSES,
    l2: float = 10.0,
    temporal_filter: str = "hmm",
    hmm_stay_1s: float = 0.86,
    hmm_gamma: float = 0.40,
    cascade_feature: str = "siglip_desk_minus_off",
    cascade_tau: float = 3.0,
    cascade_max_yaw: Optional[float] = 24.0,
    pose_only_features: Optional[list[str] | tuple[str, ...]] = None,
    min_confidence: float = 0.0,
    metadata: Optional[dict] = None,
) -> TabularAttentionClassifier:
    """Fit a 2-tier cascaded LogReg pairing heavy VLM + fast secondary VLM fallback (+ optional pose_only head)."""
    heavy = fit_logreg(
        _matrix_for_subset(feature_dicts, heavy_features),
        y,
        feature_names=heavy_features,
        classes=classes,
        l2=l2,
        class_weight="balanced",
    )
    fast = fit_logreg(
        _matrix_for_subset(feature_dicts, fast_features),
        y,
        feature_names=fast_features,
        classes=classes,
        l2=l2,
        class_weight="balanced",
    )
    submodels: dict[str, TabularAttentionClassifier] = {"heavy": heavy, "fast": fast}
    union_feats = list(dict.fromkeys([*heavy_features, *fast_features]))
    if pose_only_features:
        pose_only = fit_logreg(
            _matrix_for_subset(feature_dicts, pose_only_features),
            y,
            feature_names=pose_only_features,
            classes=classes,
            l2=l2,
            class_weight="balanced",
        )
        submodels["pose_only"] = pose_only
        union_feats = list(dict.fromkeys([*union_feats, *pose_only_features]))
    return TabularAttentionClassifier(
        model_type="cascade_logreg",
        classes=list(classes),
        feature_names=union_feats,
        mean=np.zeros(len(union_feats), dtype=np.float64),
        std=np.ones(len(union_feats), dtype=np.float64),
        weights={},
        min_confidence=min_confidence,
        temporal_filter=temporal_filter,
        hmm_stay_1s=hmm_stay_1s,
        hmm_gamma=hmm_gamma,
        cascade_feature=cascade_feature,
        cascade_tau=cascade_tau,
        cascade_max_yaw=cascade_max_yaw,
        submodels=submodels,
        metadata=dict(metadata or {}),
    )
