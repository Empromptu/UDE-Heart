"""Genera las figuras del informe (PDF vectorial) en figs/."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fhnude import (
    FS, load_record, load_annotations, load_and_preprocess, preprocess_ecg,
    categorize_symbol, compute_mean_beat, normalize_beat, build_model,
    evaluate_beats, roc_curve,
)
from fhnude.rhythm import prematurity_index
from fhnude.training import _rk4_solve, load_params
from fhnude.model import DTYPE

OUT = os.path.join(os.path.dirname(__file__), "..", "informe", "figs")
os.makedirs(OUT, exist_ok=True)
COL = {"N": "#228833", "V": "#EE6677", "A": "#CCBB44"}

VAL = ["108", "111", "114", "116", "118", "121", "124"]
TEST = ["103", "106", "119", "200", "208", "210", "214", "219", "223", "233"]
TARGET_SPEC = 0.90


def build(records, mean_beat):
    beats, cats, pis, recs, base = [], [], [], [], []
    for rec in records:
        ecg, fs, _, _ = load_record(rec)
        samples, symbols = load_annotations(rec)
        clean = preprocess_ecg(ecg[:, 0], fs=fs)
        pi, _ = prematurity_index(samples, fs, window=10)
        n = len(clean)
        for i, (r, s) in enumerate(zip(samples, symbols)):
            cat = categorize_symbol(s)
            if cat not in ("N", "V", "A") or r - 120 < 0 or r + 181 > n:
                continue
            nb, _ = normalize_beat(clean[r - 120:r + 181])
            beats.append(nb); cats.append(cat); pis.append(pi[i]); recs.append(rec)
            base.append(float(np.mean((nb - mean_beat) ** 2)))  # baseline sin modelo
    return beats, np.array(cats), np.array(pis), np.array(recs), np.array(base)


def per_record_z(errs, recs):
    z = np.empty_like(errs)
    for rec in np.unique(recs):
        m = recs == rec
        c = np.median(errs[m]); sc = 1.4826 * np.median(np.abs(errs[m] - c)) + 1e-9
        z[m] = (errs[m] - c) / sc
    return z


def main():
    m = build_model(seed=42); load_params("pretrained_params.pt", m); m.eval()

    # ---- Fig 1: reconstruccion del latido promedio ----
    # Dos paneles: (a) disparo unico (simulacion autonoma del ODE desde una sola
    # condicion inicial) y (b) reconstruccion por segmentos re-anclando v al valor
    # real al inicio de cada tramo. El detector (evaluate_beats) opera sobre (b);
    # (a) ilustra el limite generativo puro del ODE.
    clean1, p1 = load_and_preprocess("100"); clean2, p2 = load_and_preprocess("105")
    mean_beat = compute_mean_beat([clean1, clean2], [p1, p2], fs=FS)
    n = len(mean_beat)
    t = np.linspace(0, (n - 1) / FS * 1000, n)
    with torch.no_grad():
        # (a) disparo unico
        sol = _rk4_solve(m, torch.tensor([mean_beat[0], 0.0], dtype=DTYPE),
                         torch.tensor(np.linspace(0, (n - 1) / FS, n), dtype=DTYPE))
        v_single = sol[:, 0].numpy()

        # (b) por segmentos (mismo esquema que evaluate_beats, n_segments=5)
        n_segments = 5
        seg_len = n // n_segments
        v_seg = np.empty(n, dtype=np.float64)
        w_current = 0.0
        for k in range(n_segments):
            start = k * seg_len
            end = min((k + 1) * seg_len, n - 1) + 1
            t_seg = torch.linspace(0, (end - start - 1) / FS, end - start, dtype=DTYPE)
            u0 = torch.tensor([mean_beat[start], w_current], dtype=DTYPE)
            sol_seg = _rk4_solve(m, u0, t_seg)
            v_seg[start:end] = sol_seg[:, 0].numpy()
            w_current = float(sol_seg[-1, 1])

    mse_single = float(np.mean((mean_beat - v_single) ** 2))
    mse_seg = float(np.mean((mean_beat - v_seg) ** 2))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, v_pred, sub, mse in (
        (axes[0], v_single, "(a) Disparo unico", mse_single),
        (axes[1], v_seg, "(b) Por segmentos (detector)", mse_seg),
    ):
        ax.plot(t, mean_beat, color="#1a1a2e", lw=1.6, label="Latido promedio (objetivo)")
        ax.plot(t, v_pred, color="#EE6677", lw=1.6, ls="--", label="Reconstruccion FHN-UDE")
        ax.set_xlabel("Tiempo (ms)")
        ax.set_title(f"{sub}  (MSE={mse:.4f})", fontsize=9)
        ax.grid(alpha=0.3)
    axes[1].axvline(t[seg_len], color="#999", ls=":", lw=0.8)
    for k in range(2, n_segments):
        axes[1].axvline(t[min(k * seg_len, n - 1)], color="#999", ls=":", lw=0.8)
    axes[0].set_ylabel("Amplitud (norm.)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "reconstruccion.pdf")); plt.close(fig)
    print(f"MSE reconstruccion: disparo unico = {mse_single:.5f}   por segmentos = {mse_seg:.5f}")

    # ---- datos val/test ----
    vb, vc, vpi, vr, vbase = build(VAL, mean_beat)
    tb, tc, tpi, tr, tbase = build(TEST, mean_beat)
    verr = evaluate_beats(m, vb); terr = evaluate_beats(m, tb)
    vz = per_record_z(verr, vr); tz = per_record_z(terr, tr)
    tzb = per_record_z(tbase, tr)  # baseline normalizado por paciente
    z_thr = float(np.quantile(vz[vc == "N"], TARGET_SPEC))
    rr_thr = float(np.quantile(vpi[(vc == "N") & ~np.isnan(vpi)], 1 - TARGET_SPEC))

    # ---- Fig 2: distribucion del error-z por clase ----
    fig, ax = plt.subplots(figsize=(5, 3.4))
    data = [tz[tc == "N"], tz[tc == "V"], tz[tc == "A"]]
    bp = ax.boxplot(data, labels=["N", "V", "A"], showfliers=False, patch_artist=True, widths=0.6)
    for patch, c in zip(bp["boxes"], [COL["N"], COL["V"], COL["A"]]):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.axhline(z_thr, color="#AA3377", ls="--", lw=1.5, label=f"Umbral z = {z_thr:.2f}")
    ax.set_ylabel("Error de reconstruccion (z por paciente)")
    ax.set_xlabel("Tipo de latido"); ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "dist_error.pdf")); plt.close(fig)

    # ---- Fig 3: ROC morfologia-z y RR ----
    abn = tc != "N"
    fpr_m, tpr_m, auc_m = roc_curve(tz[tc == "N"], tz[abn])
    fpr_b, tpr_b, auc_b = roc_curve(tzb[tc == "N"], tzb[abn])
    rr_score = np.where(np.isnan(tpi), 1.0, tpi)
    fpr_r, tpr_r, auc_r = roc_curve(-rr_score[tc == "N"], -rr_score[abn])
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    ax.plot(fpr_b, tpr_b, color="#EE6677", lw=2, label=f"Baseline plantilla-z (AUC={auc_b:.2f})")
    ax.plot(fpr_r, tpr_r, color="#228833", lw=2, label=f"Ritmo RR (AUC={auc_r:.2f})")
    ax.plot(fpr_m, tpr_m, color="#4477AA", lw=2, label=f"Morfologia FHN-z (AUC={auc_m:.2f})")
    ax.plot([0, 1], [0, 1], color="#999", ls=":", lw=1)
    ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Sensibilidad")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "roc.pdf")); plt.close(fig)

    # ---- Fig 4: indice de prematuridad por clase ----
    fig, ax = plt.subplots(figsize=(5, 3.4))
    dpi = [tpi[(tc == "N") & ~np.isnan(tpi)], tpi[(tc == "V") & ~np.isnan(tpi)], tpi[(tc == "A") & ~np.isnan(tpi)]]
    bp = ax.boxplot(dpi, labels=["N", "V", "A"], showfliers=False, patch_artist=True, widths=0.6)
    for patch, c in zip(bp["boxes"], [COL["N"], COL["V"], COL["A"]]):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.axhline(rr_thr, color="#AA3377", ls="--", lw=1.5, label=f"Umbral RR = {rr_thr:.2f}")
    ax.set_ylabel("Indice de prematuridad (RR/mediana local)")
    ax.set_xlabel("Tipo de latido"); ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "prematuridad.pdf")); plt.close(fig)

    # ---- Fig 5: matriz de confusion del hibrido ----
    morph_flag = tz >= z_thr
    premature = (~np.isnan(tpi)) & (tpi < rr_thr)
    hyb = morph_flag | premature
    TP = int(np.sum(hyb & abn)); FN = int(np.sum(~hyb & abn))
    FP = int(np.sum(hyb & ~abn)); TN = int(np.sum(~hyb & ~abn))
    cm = np.array([[TN, FP], [FN, TP]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Arritmia"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Arritmia"])
    ax.set_xlabel("Prediccion"); ax.set_ylabel("Real")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "confusion.pdf")); plt.close(fig)

    print(f"AUC morfologia-z = {auc_m:.4f}   AUC RR = {auc_r:.4f}   AUC baseline-z = {auc_b:.4f}")
    print(f"Hibrido: TN={TN} FP={FP} FN={FN} TP={TP}")
    print("Figuras escritas en figs/")


if __name__ == "__main__":
    main()
