"""All evaluation metrics of the project, each as one short function (numpy only).

y = true class indices, pred = predicted class indices, conf = max softmax probability, correct = (pred == y).
"""
from collections import defaultdict

import numpy as np

N_BOOT = 2000        # bootstrap resamples
BOOT_SEED = 2026     # fixed seed of the bootstrap, so every table is reproducible
ECE_BINS_DEV = 8     # phone dev has only 104 photos: few, wide bins
ECE_BINS_VAL = 15    # web val has 2 293 images: the usual 15 bins


# ------------------------------------------------------------------------------------- classification
def confusion_matrix(y, pred, k):
    """k x k counts, rows = true class, columns = predicted class."""
    return np.bincount(np.asarray(y) * k + np.asarray(pred), minlength=k * k).reshape(k, k)


def macro_f1(y, pred, k):
    """Mean F1 over the classes that occur in y (every class counts equally, however many images it has).
    Returns (macro-F1, recall per class)."""
    cm = confusion_matrix(y, pred, k)
    tp = np.diag(cm)
    recall = tp / np.maximum(cm.sum(1), 1)
    precision = tp / np.maximum(cm.sum(0), 1)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-9), 0)
    present = cm.sum(1) > 0
    return f1[present].mean(), recall


# ---------------------------------------------------------------------------------------- calibration
def ece(conf, correct, n_bins=ECE_BINS_DEV):
    """Expected Calibration Error: share-weighted mean |accuracy - confidence| over equal-width confidence bins."""
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return total


def reliability_points(conf, correct, n_bins):
    """(mean confidence, accuracy, count) per non-empty bin: the points of a reliability diagram."""
    edges = np.linspace(0, 1, n_bins + 1)
    points = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            points.append((conf[in_bin].mean(), correct[in_bin].mean(), in_bin.sum()))
    return points


def log_probs(prob, eps=1e-12):
    """log of stored softmax probabilities. Dividing log p by T gives the same softmax as dividing the logits by T,
    because log p = logits - constant per image, and softmax ignores a constant."""
    return np.log(np.maximum(prob, eps))


def apply_temperature(logp, t):
    """softmax(logits / T), computed from log-probabilities."""
    z = logp / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logp, y):
    """Temperature scaling: the T that minimises the negative log-likelihood of the true classes.
    T > 1 softens over-confident predictions; the predicted class never changes."""
    from scipy.optimize import minimize_scalar

    def nll(t):
        z = logp / t
        z = z - z.max(1, keepdims=True)
        return -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean()

    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


# ------------------------------------------------------------------------------------------------ OOD
def auroc(pos, neg):
    """Area under the ROC curve = probability that a random 'pos' score is higher than a random 'neg' score
    (Mann-Whitney U statistic, computed from ranks)."""
    scores = np.r_[pos, neg]
    ranks = scores.argsort().argsort() + 1
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


# ------------------------------------------------------------------------------- selective prediction
def risk_coverage(conf, correct):
    """Answer only the k most confident images, for k = 1..n.
    Returns coverage k/n, selective accuracy, risk = 1 - accuracy, and the confidence threshold for each k."""
    order = np.argsort(-conf)
    c = correct[order].astype(float)
    k = np.arange(1, len(c) + 1)
    accuracy = np.cumsum(c) / k
    return k / len(c), accuracy, 1 - accuracy, conf[order]


def aurc(conf, correct):
    """Area under the risk-coverage curve = mean selective risk over all coverages (lower is better)."""
    return float(np.mean(risk_coverage(conf, correct)[2]))


def threshold_for_accuracy(conf, correct, target):
    """The lowest threshold whose selective accuracy still reaches `target` (= the largest coverage that does)."""
    _, accuracy, _, thresholds = risk_coverage(conf, correct)
    ok = np.where(accuracy >= target)[0]
    return float(thresholds[ok.max()]) if len(ok) else float("inf")


# ------------------------------------------------------------------------------------ group bootstrap
def groups_by_class(y, groups, mask=None):
    """{class: {group: [indices]}}. A group = one photo series (phone) or one video chunk (web)."""
    out = defaultdict(lambda: defaultdict(list))
    for i in np.where(np.ones(len(y), bool) if mask is None else mask)[0]:
        out[y[i]][groups[i]].append(i)
    return out


def resample_groups(by_class, rng):
    """One bootstrap sample: inside every class, draw as many groups as it has, with replacement.
    Whole groups are drawn because photos of one series are not independent."""
    idx = []
    for groups in by_class.values():
        keys = list(groups)
        for g in rng.choice(len(keys), size=len(keys), replace=True):
            idx += groups[keys[g]]
    return np.array(idx)


def percentile_ci(samples, level=95):
    lo = (100 - level) / 2
    return np.percentile(samples, [lo, 100 - lo])
