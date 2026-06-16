import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fhnude import (
    load_record, load_annotations, preprocess_ecg, categorize_symbol,
    normalize_beat, build_model, evaluate_beats, roc_curve,
)
from fhnude.rhythm import prematurity_index
from fhnude.training import load_params

# Umbrales se fijan en VALIDACION (normales disjuntos), metricas en TEST.
VAL_RECORDS = ["108", "111", "114", "116", "118", "121", "124"]
TEST_RECORDS = ["103", "106", "119", "200", "208", "210", "214", "219", "223", "233"]
TARGET_SPEC = 0.90


def build(records):
    beats, cats, pis = [], [], []
    for rec in records:
        ecg, fs, _, _ = load_record(rec)
        samples, symbols = load_annotations(rec)
        clean = preprocess_ecg(ecg[:, 0], fs=fs)
        pi, _ = prematurity_index(samples, fs, window=10)
        n = len(clean)
        for i, (r, s) in enumerate(zip(samples, symbols)):
            cat = categorize_symbol(s)
            if cat not in ("N", "V", "A"):
                continue
            if r - 120 < 0 or r + 181 > n:
                continue
            norm, _ = normalize_beat(clean[r - 120:r + 181])
            beats.append(norm); cats.append(cat); pis.append(pi[i])
    return beats, np.array(cats), np.array(pis)


def metrics(flag, cat):
    abn = cat != "N"
    TP = int(np.sum(flag & abn)); FN = int(np.sum(~flag & abn))
    FP = int(np.sum(flag & ~abn)); TN = int(np.sum(~flag & ~abn))
    eps = 1e-10
    return dict(
        sens=TP / (TP + FN + eps), spec=TN / (TN + FP + eps),
        prec=TP / (TP + FP + eps),
        f1=2 * TP / (2 * TP + FP + FN + eps),
        sensV=np.sum(flag & (cat == "V")) / (np.sum(cat == "V") + eps),
        sensA=np.sum(flag & (cat == "A")) / (np.sum(cat == "A") + eps),
    )


def main():
    m = build_model(seed=42); load_params("pretrained_params.pt", m); m.eval()

    print(f"Validacion (umbrales): {VAL_RECORDS}", flush=True)
    vbeats, vcat, vpi = build(VAL_RECORDS)
    t0 = time.time()
    verr = evaluate_beats(m, vbeats)
    vN_err = verr[vcat == "N"]
    vN_pi = vpi[vcat == "N"]; vN_pi = vN_pi[~np.isnan(vN_pi)]
    morph_thr = float(np.quantile(vN_err, TARGET_SPEC))     # 90% de N por debajo
    rr_thr = float(np.quantile(vN_pi, 1 - TARGET_SPEC))     # 10% de N prematuros
    print(f"  N validacion: {len(vN_err)}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"  Umbral morfologico = {morph_thr:.5f}", flush=True)
    print(f"  Umbral RR          = {rr_thr:.4f}", flush=True)

    print(f"\nTest (metricas): {TEST_RECORDS}", flush=True)
    tbeats, tcat, tpi = build(TEST_RECORDS)
    t0 = time.time()
    terr = evaluate_beats(m, tbeats)
    print(f"  Test beats: N={np.sum(tcat=='N')} V={np.sum(tcat=='V')} A={np.sum(tcat=='A')}  ({time.time()-t0:.0f}s)", flush=True)

    morph_flag = terr >= morph_thr
    premature = (~np.isnan(tpi)) & (tpi < rr_thr)
    hybrid_flag = morph_flag | premature

    # AUC (independiente del umbral)
    ab_mask = tcat != "N"
    _, _, auc_morph = roc_curve(terr[tcat == "N"], terr[ab_mask])
    rr_score = np.where(np.isnan(tpi), 1.0, tpi)
    _, _, auc_rr = roc_curve(-rr_score[tcat == "N"], -rr_score[ab_mask])  # menor pi = mas anomalo

    print(f"\nAUC en test (sin umbral):  Morfologia={auc_morph:.4f}   Ritmo(RR)={auc_rr:.4f}", flush=True)
    print(f"\n{'Detector':<20}{'Sens':>7}{'Spec':>7}{'Prec':>7}{'F1':>7}{'SensV':>8}{'SensA':>8}", flush=True)
    for name, flag in [("Morfologia (FHN)", morph_flag),
                       ("Ritmo (RR)", premature),
                       ("Hibrido (morf|RR)", hybrid_flag)]:
        r = metrics(flag, tcat)
        print(f"{name:<20}{r['sens']:7.3f}{r['spec']:7.3f}{r['prec']:7.3f}"
              f"{r['f1']:7.3f}{r['sensV']:8.3f}{r['sensA']:8.3f}", flush=True)


if __name__ == "__main__":
    main()
