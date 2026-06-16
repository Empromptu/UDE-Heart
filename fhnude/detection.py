import numpy as np
import torch

from .data import FS
from .model import DTYPE
from .training import _rk4_solve

EPS = 1e-10


@torch.no_grad()
def evaluate_beats(model, beats, fs=FS, n_segments=5, batch_size=256):
    # Reconstruye cada latido por segmentos (re-anclando v y w al inicio de cada
    # segmento) y devuelve el MSE sobre TODO el latido. Promediar el error por
    # muestra (en vez de promediar las medias de cada segmento) separa mejor los
    # latidos anomalos.
    beats = list(beats)
    if len(beats) == 0:
        return np.array([])

    n = len(beats[0])
    seg_len = n // n_segments
    all_errors = []

    for b0 in range(0, len(beats), batch_size):
        beats_batch = torch.as_tensor(
            np.asarray(beats[b0:b0 + batch_size]), dtype=DTYPE
        )                                                    # (B, n)
        B = beats_batch.shape[0]
        sq_err = torch.zeros(B, n, dtype=DTYPE)              # error por muestra
        w_current = torch.zeros(B, dtype=DTYPE)

        for k in range(n_segments):
            start = k * seg_len
            end = min((k + 1) * seg_len, n - 1) + 1
            t_seg = torch.linspace(0, (end - start - 1) / fs, end - start, dtype=DTYPE)
            target = beats_batch[:, start:end]               # (B, L)
            u0 = torch.stack([beats_batch[:, start], w_current], dim=-1)  # (B, 2)
            sol = _rk4_solve(model, u0, t_seg)               # (L, B, 2)
            v_pred = sol[..., 0].transpose(0, 1)             # (B, L)
            sq_err[:, start:end] = (target - v_pred) ** 2
            w_current = sol[-1, :, 1]

        all_errors.append(sq_err.mean(dim=1).cpu().numpy())

    return np.concatenate(all_errors)


def compute_threshold(errors, n_sigma=3):
    mu = np.mean(errors)
    sigma = np.std(errors)
    return mu + n_sigma * sigma, mu, sigma


def detection_stats(errors, threshold):
    detected = int(np.sum(errors > threshold))
    total = len(errors)
    return detected, total, detected / total * 100


def confusion_matrix(errors_N, errors_V, errors_A, threshold):
    TN = int(np.sum(errors_N < threshold))
    FP = int(np.sum(errors_N >= threshold))
    errors_abnormal = np.concatenate([errors_V, errors_A])
    FN = int(np.sum(errors_abnormal < threshold))
    TP = int(np.sum(errors_abnormal >= threshold))
    total = TN + FP + FN + TP
    acc = (TP + TN) / total
    sens = TP / (TP + FN + EPS)
    spec = TN / (TN + FP + EPS)
    prec = TP / (TP + FP + EPS)
    f1 = 2 * prec * sens / (prec + sens + EPS)
    return {
        "TN": TN, "FP": FP, "FN": FN, "TP": TP,
        "accuracy": acc, "sensitivity": sens, "specificity": spec,
        "precision": prec, "f1": f1,
    }


def roc_curve(errors_N, errors_abnormal):
    all_errors = np.concatenate([errors_N, errors_abnormal])
    thresholds = np.sort(np.unique(np.concatenate([[0.0], all_errors, [np.max(all_errors) * 1.1]])))
    TPRs = []
    FPRs = []
    n_ab = len(errors_abnormal)
    n_N = len(errors_N)
    for th in thresholds:
        tp = int(np.sum(errors_abnormal >= th))
        fp = int(np.sum(errors_N >= th))
        fn = n_ab - tp
        tn = n_N - fp
        TPRs.append(tp / (tp + fn + EPS))
        FPRs.append(fp / (fp + tn + EPS))
    FPRs = np.array(FPRs)
    TPRs = np.array(TPRs)
    order = np.argsort(FPRs)
    FPRs = FPRs[order]
    TPRs = TPRs[order]
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auc = float(_trapz(TPRs, FPRs))
    return FPRs, TPRs, auc
