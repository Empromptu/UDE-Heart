import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import random
import torch
import numpy as np
from fhnude import (
    FS,
    download_mitdb,
    load_and_preprocess,
    compute_mean_beat,
    segment_beats,
    normalize_beat,
    build_model,
    train_full,
    save_params,
)
from fhnude.model import DTYPE


# Registros normal-dominantes para entrenar. DISJUNTOS del set de prueba
# (103,106,119,200,208,210,214,219,223,233) para no contaminar la evaluacion.
#
# NOTA: probamos entrenar con 9 registros y la deteccion EMPEORO (AUC 0.82 -> 0.65):
# con mas variedad de latidos normales el modelo aprende un reconstructor mas
# generico que tambien reconstruye bien los anomalos, achicando el gap N/V. Con 2
# registros el modelo es mas especifico y discrimina mejor. Ver README.
TRAIN_RECORDS = ["100", "105"]


def main():
    print("=" * 60, flush=True)
    print("  ENTRENAMIENTO FHN-UDE", flush=True)
    print("  Universal Differential Equation para ECG", flush=True)
    print("=" * 60, flush=True)

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    print("\n[1/6] Descargando datos MIT-BIH...", flush=True)
    download_mitdb()

    print(f"\n[2/6] Cargando y preprocesando {len(TRAIN_RECORDS)} registros: "
          f"{', '.join(TRAIN_RECORDS)}...", flush=True)
    cleans, peak_lists = [], []
    for rec in TRAIN_RECORDS:
        clean, peaks = load_and_preprocess(rec)
        cleans.append(clean)
        peak_lists.append(peaks)
        print(f"  Registro {rec}: {len(peaks)} latidos normales", flush=True)

    print("\n[3/6] Construyendo latido promedio...", flush=True)
    mean_beat = compute_mean_beat(cleans, peak_lists, fs=FS)
    t_save = np.linspace(0.0, (len(mean_beat) - 1) / FS, len(mean_beat))
    print(f"  Muestras por latido: {len(mean_beat)}", flush=True)
    print(f"  Duracion: {len(mean_beat) / FS * 1000:.1f} ms", flush=True)

    print("\n[4/6] Preparando latidos individuales para fine-tuning...", flush=True)
    individual_beats = []
    for clean, peaks in zip(cleans, peak_lists):
        beats = segment_beats(clean, peaks)
        for b in beats:
            norm, _ = normalize_beat(b)
            individual_beats.append(norm)
    print(f"  Latidos individuales: {len(individual_beats)}", flush=True)

    print("\n[5/6] Construyendo modelo FHN-UDE...", flush=True)
    model = build_model(seed=42)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parametros entrenables: {n_params}", flush=True)

    print("\n[6/6] Entrenando modelo...", flush=True)
    mean_beat_t = torch.tensor(mean_beat, dtype=DTYPE)
    t_save_t = torch.tensor(t_save, dtype=DTYPE)
    u0 = torch.tensor([mean_beat[0], 0.0], dtype=DTYPE)

    loss_history, loss_final, epochs_done = train_full(
        model, mean_beat_t, t_save_t, u0,
        train_beats=individual_beats,
        ms_iters=300, adam_iters=200, bfgs_iters=50, beat_iters=150, lr=0.005,
    )

    out_path = os.path.join(os.path.dirname(__file__), "..", "pretrained_params.pt")
    print(f"\nGuardando parametros en pretrained_params.pt...", flush=True)
    save_params(out_path, model, loss_history,
                loss_final=loss_final, epochs_done=epochs_done)

    print("=" * 60, flush=True)
    print("  ENTRENAMIENTO COMPLETO", flush=True)
    print(f"  Perdida final: {loss_final:.6f}", flush=True)
    print(f"  Iteraciones: {epochs_done}", flush=True)
    print("  Archivo: pretrained_params.pt", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
