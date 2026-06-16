"""Deteccion de latidos prematuros por intervalos RR.

Complementa al detector morfologico FHN-UDE. Los latidos auriculares prematuros
(APB/PAC) tienen morfologia QRS casi normal -> el reconstructor no los ve-, pero
llegan ANTES de tiempo: su intervalo RR previo es notablemente mas corto que el
ritmo local. Este modulo detecta esa prematuridad de forma puramente temporal.
"""
import numpy as np


def compute_rr(samples, fs):
    """Intervalos RR en segundos. rr[i] = tiempo entre el latido i-1 y el i.

    rr[0] queda NaN (no hay latido previo).
    """
    samples = np.asarray(samples, dtype=float)
    rr = np.full(len(samples), np.nan)
    if len(samples) > 1:
        rr[1:] = np.diff(samples) / fs
    return rr


def prematurity_index(samples, fs, window=10):
    """Indice de prematuridad por latido: RR_previo / mediana local de RR.

    Valores < 1 indican un latido que llega antes que el ritmo de su entorno.
    La referencia local es la mediana de los RR en una ventana de +-`window`
    latidos (robusta a unos pocos prematuros aislados).
    """
    rr = compute_rr(samples, fs)
    n = len(rr)
    pi = np.full(n, np.nan)
    for i in range(1, n):
        lo = max(1, i - window)
        hi = min(n, i + window + 1)
        ref = np.nanmedian(rr[lo:hi])
        if ref and ref > 0:
            pi[i] = rr[i] / ref
    return pi, rr


def detect_premature(samples, fs, threshold=0.85, window=10):
    """Marca como prematuro todo latido con indice de prematuridad < threshold.

    Devuelve (premature_bool, prematurity_index).
    """
    pi, _ = prematurity_index(samples, fs, window=window)
    premature = np.where(np.isnan(pi), False, pi < threshold)
    return premature, pi
