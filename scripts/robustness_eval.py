"""Robustez: AUC disparo unico vs segmentado vs baseline, e intervalos de
confianza por bootstrap. Reproduce y amplia los numeros del informe."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy.stats import rankdata

from fhnude import (
    FS, load_record, load_annotations, load_and_preprocess, preprocess_ecg,
    categorize_symbol, compute_mean_beat, normalize_beat, build_model,
    evaluate_beats,
)
from fhnude.rhythm import prematurity_index
from fhnude.training import load_params

VAL = ["108", "111", "114", "116", "118", "121", "124"]
TEST = ["103", "106", "119", "200", "208", "210", "214", "219", "223", "233"]
TARGET_SPEC = 0.90
RNG = np.random.default_rng(0)
B = 2000


def fast_auc(neg, pos):
    """AUC via Mann-Whitney (higher score = positive/anomalo). Maneja empates."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    scores = np.concatenate([pos, neg])
    r = rankdata(scores)
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def build(records, mean_beat):
    beats, cats, pis, recs = [], [], [], []
    base = []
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
    z = np.empty_like(errs, dtype=float)
    for rec in np.unique(recs):
        m = recs == rec
        c = np.median(errs[m]); s = 1.4826 * np.median(np.abs(errs[m] - c)) + 1e-9
        z[m] = (errs[m] - c) / s
    return z


def ci(vals):
    v = np.array(vals); v = v[~np.isnan(v)]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def main():
    m = build_model(seed=42); load_params("pretrained_params.pt", m); m.eval()
    c1, p1 = load_and_preprocess("100"); c2, p2 = load_and_preprocess("105")
    mean_beat = compute_mean_beat([c1, c2], [p1, p2], fs=FS)

    # Validacion (umbrales) - barata
    vb, vc, vpi, vr, vbase = build(VAL, mean_beat)
    verr5 = evaluate_beats(m, vb, n_segments=5)

    # Test - usa scores cacheados si existen (evita ~400s de RK4)
    if os.path.exists("robustness_scores.npz"):
        d = np.load("robustness_scores.npz", allow_pickle=True)
        tc, tpi, tr = d["tc"], d["tpi"], d["tr"]
        terr5, terr1, tbase = d["terr5"], d["terr1"], d["tbase"]
        print("Test: scores cargados de cache", flush=True)
    else:
        tb, tc, tpi, tr, tbase = build(TEST, mean_beat)
        t0 = time.time()
        terr5 = evaluate_beats(m, tb, n_segments=5)
        terr1 = evaluate_beats(m, tb, n_segments=1)
        print(f"  eval test listo {time.time()-t0:.0f}s", flush=True)
        np.savez("robustness_scores.npz", tc=tc, tpi=tpi, tr=tr,
                 terr5=terr5, terr1=terr1, tbase=tbase)
    print(f"Test: N={np.sum(tc=='N')} V={np.sum(tc=='V')} A={np.sum(tc=='A')}", flush=True)

    abn = tc != "N"
    # z normalizado por registro
    tz5 = per_record_z(terr5, tr)
    tz1 = per_record_z(terr1, tr)
    tzb = per_record_z(tbase, tr)
    rr_score = np.where(np.isnan(tpi), 1.0, tpi)  # menor = mas anomalo -> negar

    detectors = {
        "UDE segmentado (crudo)":     terr5,
        "UDE segmentado (z)":         tz5,
        "UDE disparo unico (crudo)":  terr1,
        "UDE disparo unico (z)":      tz1,
        "Baseline templ. (crudo)":    tbase,
        "Baseline templ. (z)":        tzb,
        "Ritmo RR":                   -rr_score,
    }

    print(f"\n=== AUC en test con IC95% (bootstrap B={B}) ===", flush=True)
    print(f"{'Detector':<28}{'AUC':>7}   IC95%", flush=True)
    idx_n = np.where(~abn)[0]; idx_a = np.where(abn)[0]
    boot_idx = [(RNG.choice(idx_n, len(idx_n), replace=True),
                 RNG.choice(idx_a, len(idx_a), replace=True)) for _ in range(B)]
    for name, sc in detectors.items():
        point = fast_auc(sc[~abn], sc[abn])
        bs = [fast_auc(sc[bn], sc[ba]) for bn, ba in boot_idx]
        lo, hi = ci(bs)
        print(f"{name:<28}{point:7.3f}   [{lo:.3f}, {hi:.3f}]", flush=True)

    # ---- Hibrido y componentes con IC95% (umbrales fijados en validacion) ----
    vz5 = per_record_z(verr5, vr)
    z_thr = float(np.quantile(vz5[vc == "N"], TARGET_SPEC))
    rr_thr = float(np.quantile(vpi[(vc == "N") & ~np.isnan(vpi)], 1 - TARGET_SPEC))
    morph = tz5 >= z_thr
    prem = (~np.isnan(tpi)) & (tpi < rr_thr)
    hyb = morph | prem

    def metr(flag, idx):
        c = tc[idx]; f = flag[idx]; a = c != "N"
        TP = np.sum(f & a); FN = np.sum(~f & a); FP = np.sum(f & ~a); TN = np.sum(~f & ~a)
        e = 1e-10
        return dict(sens=TP/(TP+FN+e), spec=TN/(TN+FP+e),
                    sensV=np.sum(f & (c=="V"))/(np.sum(c=="V")+e),
                    sensA=np.sum(f & (c=="A"))/(np.sum(c=="A")+e))

    all_idx = np.arange(len(tc))
    boot_all = [RNG.choice(all_idx, len(all_idx), replace=True) for _ in range(B)]
    print("\n=== Metricas hibrido/componentes con IC95% ===", flush=True)
    for name, flag in [("Morfologia-z", morph), ("Ritmo RR", prem), ("Hibrido", hyb)]:
        pt = metr(flag, all_idx)
        bs = {k: [] for k in pt}
        for bi in boot_all:
            mm = metr(flag, bi)
            for k in mm: bs[k].append(mm[k])
        print(f"\n{name}:", flush=True)
        for k in ["sens", "spec", "sensV", "sensA"]:
            lo, hi = ci(bs[k])
            print(f"  {k:6s} = {pt[k]:.3f}  IC95% [{lo:.3f}, {hi:.3f}]", flush=True)


if __name__ == "__main__":
    main()
