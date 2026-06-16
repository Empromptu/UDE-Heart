import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fhnude import (
    load_record, load_annotations, preprocess_ecg, categorize_symbol,
    normalize_beat, build_model, evaluate_beats, roc_curve,
)
from fhnude.rhythm import prematurity_index
from fhnude.training import load_params

VAL_RECORDS = ["108", "111", "114", "116", "118", "121", "124"]
TEST_RECORDS = ["103", "106", "119", "200", "208", "210", "214", "219", "223", "233"]
TARGET_SPEC = 0.90


def build(records):
    beats, cats, pis, recs = [], [], [], []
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
            beats.append(norm); cats.append(cat); pis.append(pi[i]); recs.append(rec)
    return beats, np.array(cats), np.array(pis), np.array(recs)


def per_record_z(errs, recs):
    """z robusto por registro: (err - mediana) / (1.4826*MAD). Label-free."""
    z = np.empty_like(errs)
    for rec in np.unique(recs):
        m = recs == rec
        c = np.median(errs[m])
        s = 1.4826 * np.median(np.abs(errs[m] - c)) + 1e-9
        z[m] = (errs[m] - c) / s
    return z


def metrics(flag, cat):
    abn = cat != "N"
    TP = int(np.sum(flag & abn)); FN = int(np.sum(~flag & abn))
    FP = int(np.sum(flag & ~abn)); TN = int(np.sum(~flag & ~abn))
    eps = 1e-10
    return (TP / (TP + FN + eps), TN / (TN + FP + eps),
            TP / (TP + FP + eps), 2 * TP / (2 * TP + FP + FN + eps),
            np.sum(flag & (cat == "V")) / (np.sum(cat == "V") + eps),
            np.sum(flag & (cat == "A")) / (np.sum(cat == "A") + eps))


def main():
    m = build_model(seed=42); load_params("pretrained_params.pt", m); m.eval()

    vbeats, vcat, vpi, vrec = build(VAL_RECORDS)
    tbeats, tcat, tpi, trec = build(TEST_RECORDS)
    t0 = time.time()
    verr = evaluate_beats(m, vbeats)
    terr = evaluate_beats(m, tbeats)
    print(f"Evaluacion morfologica lista ({time.time()-t0:.0f}s)", flush=True)

    # --- error CRUDO ---
    raw_thr = float(np.quantile(verr[vcat == "N"], TARGET_SPEC))
    # --- error NORMALIZADO por registro ---
    vz = per_record_z(verr, vrec)
    tz = per_record_z(terr, trec)
    z_thr = float(np.quantile(vz[vcat == "N"], TARGET_SPEC))
    print(f"Umbral crudo={raw_thr:.5f}   Umbral z(normalizado)={z_thr:.3f}", flush=True)

    abn = tcat != "N"
    _, _, auc_raw = roc_curve(terr[tcat == "N"], terr[abn])
    _, _, auc_z = roc_curve(tz[tcat == "N"], tz[abn])
    print(f"\nAUC morfologico en test:  CRUDO={auc_raw:.4f}   NORMALIZADO={auc_z:.4f}", flush=True)

    print(f"\n{'Morfologia':<24}{'Sens':>7}{'Spec':>7}{'Prec':>7}{'F1':>7}{'SensV':>8}{'SensA':>8}", flush=True)
    for name, flag in [("  cruda (umbral abs)", terr >= raw_thr),
                       ("  normalizada (z)", tz >= z_thr)]:
        s, sp, p, f1, sv, sa = metrics(flag, tcat)
        print(f"{name:<24}{s:7.3f}{sp:7.3f}{p:7.3f}{f1:7.3f}{sv:8.3f}{sa:8.3f}", flush=True)

    # Hibrido con morfologia normalizada + ritmo
    rr_thr = float(np.quantile(vpi[(vcat == "N") & ~np.isnan(vpi)], 1 - TARGET_SPEC))
    premature = (~np.isnan(tpi)) & (tpi < rr_thr)
    print(f"\n{'Detector':<24}{'Sens':>7}{'Spec':>7}{'Prec':>7}{'F1':>7}{'SensV':>8}{'SensA':>8}", flush=True)
    for name, flag in [("Ritmo (RR)", premature),
                       ("Hibrido (z-morf | RR)", (tz >= z_thr) | premature)]:
        s, sp, p, f1, sv, sa = metrics(flag, tcat)
        print(f"{name:<24}{s:7.3f}{sp:7.3f}{p:7.3f}{f1:7.3f}{sv:8.3f}{sa:8.3f}", flush=True)


if __name__ == "__main__":
    main()
