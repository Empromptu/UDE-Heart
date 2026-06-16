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
    segment_beats,
    normalize_beat,
    build_model,
    load_params,
    save_params,
)
from fhnude.training import train_individual_beats


def main():
    print("=" * 60, flush=True)
    print("  FASE 4 — Fine-tuning con latidos individuales", flush=True)
    print("=" * 60, flush=True)

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    model_path = os.path.join(os.path.dirname(__file__), "..", "pretrained_params.pt")
    if not os.path.exists(model_path):
        print("ERROR: pretrained_params.pt no encontrado. Ejecuta train_model.py primero.", flush=True)
        return

    print("\n[1/4] Cargando modelo pre-entrenado...", flush=True)
    model = build_model(seed=42)
    state_dict, old_history, old_loss, old_epochs = load_params(model_path, model)
    print(f"  Loss previa: {old_loss:.6f}, Epochs previas: {old_epochs}", flush=True)

    print("\n[2/4] Cargando datos...", flush=True)
    download_mitdb()
    clean1, peaks1 = load_and_preprocess("100")
    clean2, peaks2 = load_and_preprocess("105")

    print("\n[3/4] Preparando latidos individuales...", flush=True)
    individual_beats = []
    for clean, peaks in [(clean1, peaks1), (clean2, peaks2)]:
        beats = segment_beats(clean, peaks)
        for b in beats:
            norm, _ = normalize_beat(b)
            individual_beats.append(norm)
    print(f"  Latidos individuales: {len(individual_beats)}", flush=True)

    print("\n[4/4] Entrenando con latidos individuales...", flush=True)
    hist_beats = train_individual_beats(
        model, individual_beats, n_segments=10, batch_size=4,
        maxiters=150, lr=0.001
    )

    loss_history = old_history + hist_beats
    loss_final = loss_history[-1]
    epochs_done = len(loss_history)

    print(f"\nGuardando modelo actualizado...", flush=True)
    save_params(model_path, model, loss_history,
                loss_final=loss_final, epochs_done=epochs_done)

    print("=" * 60, flush=True)
    print("  FINE-TUNING COMPLETO", flush=True)
    print(f"  Perdida final: {loss_final:.6f}", flush=True)
    print(f"  Iteraciones totales: {epochs_done}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
