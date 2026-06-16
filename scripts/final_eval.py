"""EVALUACION EN-MUESTRA (OPTIMISTA). Calibra umbrales sobre el propio conjunto de
test (Youden, especificidad sobre los N de test), por lo que SOBREESTIMA el
desempeno. Se conserva solo para documentar la magnitud de ese sesgo (ver la
discusion de resultados contraintuitivos). Los numeros que reporta NO deben usarse
como resultado: la evaluacion honesta (umbrales fijados en validacion) esta en
honest_eval.py / honest_eval_norm.py, y la comparacion con baseline en
robustness_eval.py."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fhnude import (
    load_record, load_annotations, preprocess_ecg,
    segment_beats, normalize_beat, build_model,
    evaluate_beats, compute_threshold, confusion_matrix, roc_curve,
)
from fhnude.training import load_params


def build_test_beats():
    test_records = ['103', '106', '119', '200', '208', '210', '214', '219', '223', '233']
    N, V, A = [], [], []
    for rec in test_records:
        ecg, fsr, _, _ = load_record(rec)
        ann, sym = load_annotations(rec)
        clean = preprocess_ecg(ecg[:, 0], fs=fsr)
        for tl, syms in [(N, ('N', '.', 'L', 'R', 'B')), (V, ('V', 'E')), (A, ('A', 'a', 'J', 'S'))]:
            mask = np.array([s in syms for s in sym])
            for b in segment_beats(clean, ann[mask]):
                tl.append(normalize_beat(b)[0])
    return N, V, A


def sens_at_spec(eN, ab, target_spec):
    # umbral tal que especificidad >= target; devuelve (th, sens, spec)
    th = np.quantile(eN, target_spec)
    tp = (ab >= th).sum(); fn = (ab < th).sum()
    fp = (eN >= th).sum(); tn = (eN < th).sum()
    return th, tp / (tp + fn + 1e-9), tn / (tn + fp + 1e-9)


def main():
    m = build_model(seed=42)
    _, _, lf, ep = load_params('pretrained_params.pt', m); m.eval()
    print(f'Checkpoint bueno (con Fase 4): loss={lf:.5f} iters={ep}', flush=True)

    N, V, A = build_test_beats()
    print(f'Test beats: N={len(N)} V={len(V)} A={len(A)}', flush=True)

    t0 = time.time()
    eN = evaluate_beats(m, N); eV = evaluate_beats(m, V); eA = evaluate_beats(m, A)  # default n_segments=5
    print(f'Eval (n_segments=5) en {time.time()-t0:.0f}s', flush=True)

    ab = np.concatenate([eV, eA])
    _, _, auc = roc_curve(eN, ab)
    print(f'\n=== EVALUACION EN-MUESTRA / OPTIMISTA (n_segments=5) ===', flush=True)
    print(f'Error medio: N={eN.mean():.5f}  V={eV.mean():.5f}  A={eA.mean():.5f}', flush=True)
    print(f'AUC = {auc:.4f}', flush=True)

    # Operating points
    th3, mu, sg = compute_threshold(eN, 3)
    print(f'\nUmbrales / puntos de operacion:', flush=True)
    for label, th in [('mu+3sigma', th3)]:
        cm = confusion_matrix(eN, eV, eA, th)
        print(f'  {label:14s} th={th:.4f}  sens={cm["sensitivity"]:.3f} spec={cm["specificity"]:.3f} F1={cm["f1"]:.3f}', flush=True)
    for spec in [0.90, 0.95]:
        th, sens, sp = sens_at_spec(eN, ab, spec)
        print(f'  spec>={spec:.2f}      th={th:.4f}  sens={sens:.3f} spec={sp:.3f}', flush=True)
    # Youden
    ths = np.unique(np.concatenate([eN, ab]))
    best = None
    for t in ths:
        tp = (ab >= t).sum(); fn = (ab < t).sum(); fp = (eN >= t).sum(); tn = (eN < t).sum()
        sens = tp / (tp + fn + 1e-9); sp = tn / (tn + fp + 1e-9); j = sens + sp - 1
        if best is None or j > best[0]:
            best = (j, t, sens, sp)
    print(f'  Youden(max J)  th={best[1]:.4f}  sens={best[2]:.3f} spec={best[3]:.3f} (J={best[0]:.3f})', flush=True)

    np.savez('analysis_errors_ns5.npz', eN=eN, eV=eV, eA=eA)


if __name__ == "__main__":
    main()
