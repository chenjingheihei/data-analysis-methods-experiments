"""Classifier zoo for the transfer-feature setting, with long-tail post-hoc tools."""
import numpy as np


def l2n(F, axis=1):
    return F / (np.linalg.norm(F, axis=axis, keepdims=True) + 1e-9)


# ------------------------------------------------------------------ models
class CosineCentroid:
    """Nearest class mean on L2-normalised features (few-shot NCC)."""

    def __init__(self, shrink=0.0):
        self.shrink = shrink

    def fit(self, F, y, n_classes=10):
        F = l2n(F)
        d = F.shape[1]
        C = np.zeros((n_classes, d), dtype=np.float32)
        gmean = F.mean(0)
        for c in range(n_classes):
            Fc = F[y == c]
            if len(Fc) == 0:
                C[c] = gmean
                continue
            mu = Fc.mean(0)
            if self.shrink > 0 and len(Fc) > 1:
                mu = (1 - self.shrink) * mu + self.shrink * gmean
            C[c] = mu
        self.C = l2n(C)
        self.gmean = gmean
        return self

    def decision_function(self, F):
        return l2n(F) @ self.C.T

    def predict(self, F):
        return self.decision_function(F).argmax(1)


class SkClassifier:
    """Thin wrapper so every model exposes decision_function for stacking."""

    def __init__(self, make):
        self.make = make

    def fit(self, F, y, n_classes=10):
        self.m = self.make()
        self.m.fit(F, y)
        return self

    def decision_function(self, F):
        if hasattr(self.m, "decision_function"):
            d = self.m.decision_function(F)
            if d.ndim == 1:
                d = np.stack([-d, d], 1)
            return d
        return np.log(np.clip(self.m.predict_proba(F), 1e-9, None))

    def predict(self, F):
        return self.decision_function(F).argmax(1)


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def logit_adjust(prob, prior, tau=1.0):
    """Post-hoc logit adjustment (Menon et al., ICLR 2021).

    p'(y|x) ∝ p(y|x) / prior(y)^tau  -- pushes decisions away from head classes,
    which is what macro-F1 (unweighted per-class average) rewards.
    """
    p = np.clip(prob, 1e-12, 1.0)
    z = np.log(p) - tau * np.log(np.clip(prior, 1e-12, None))[None, :]
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def sinkhorn_balance(prob, prior, n_iter=200, eps=1e-9):
    """Transductive prior matching: rescale columns so the predicted class
    marginal equals `prior` (the test set shares the training prior)."""
    P = np.clip(prob, 1e-12, None).astype(np.float64)
    N = P.shape[0]
    target = prior * N
    for _ in range(n_iter):
        # rows sum to 1
        P = P / (P.sum(1, keepdims=True) + eps)
        col = P.sum(0)
        P = P * (target / (col + eps))[None, :]
    P = P / (P.sum(1, keepdims=True) + eps)
    return P


def balanced_assign(prob, counts):
    """Hungarian-style global assignment of exactly `counts[c]` items per class.

    Because the test set is promised to share the training class proportions,
    the capacity-constrained optimum of sum(pred prob) is the best possible
    assignment under that constraint. Implemented with a min-cost flow over a
    sparse reduction (scipy linear_sum_assignment on an expanded matrix).
    """
    from scipy.optimize import linear_sum_assignment

    N, C = prob.shape
    # build cost matrix of size N x sum(counts) with duplicated columns
    cols = np.concatenate([np.full(counts[c], c) for c in range(C)])
    big = np.repeat(prob[:, cols], 1, axis=0)
    cost = -np.log(np.clip(big, 1e-12, None))
    r, cidx = linear_sum_assignment(cost)
    out = np.zeros(N, dtype=int)
    out[r] = cols[cidx]
    return out
