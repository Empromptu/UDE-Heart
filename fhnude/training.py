import numpy as np
import torch

from .model import DTYPE


def loss_fn(model, mean_beat, t_save, u0):
    sol = _rk4_solve(model, u0, t_save)
    v_pred = sol[:, 0]
    return torch.mean((mean_beat - v_pred) ** 2)


def train_multiple_shooting(
    model, mean_beat, t_save, n_segments=10, maxiters=300, lr=0.01, continuity_weight=10.0
):
    n = len(t_save)
    seg_len = n // n_segments

    shooting_params = []
    for k in range(n_segments):
        idx = min(k * seg_len, n - 1)
        u0_k = torch.tensor(
            [float(mean_beat[idx]), 0.0], dtype=DTYPE, requires_grad=True
        )
        shooting_params.append(u0_k)

    all_params = list(model.parameters()) + shooting_params
    optimizer = torch.optim.Adam(all_params, lr=lr)

    loss_history = []
    for i in range(maxiters):
        optimizer.zero_grad()

        data_loss = torch.tensor(0.0, dtype=DTYPE)
        cont_loss = torch.tensor(0.0, dtype=DTYPE)

        seg_ends = []
        for k in range(n_segments):
            start_idx = k * seg_len
            end_idx = min((k + 1) * seg_len, n - 1) + 1

            t_seg = t_save[start_idx:end_idx]
            target_seg = mean_beat[start_idx:end_idx]

            sol = _rk4_solve(model, shooting_params[k], t_seg)
            v_pred = sol[:, 0]
            data_loss = data_loss + torch.mean((target_seg - v_pred) ** 2)
            seg_ends.append(sol[-1])

        for k in range(n_segments - 1):
            cont_loss = cont_loss + torch.sum((seg_ends[k] - shooting_params[k + 1]) ** 2)

        weight = continuity_weight * min(1.0, (i + 1) / (maxiters * 0.3))
        loss = data_loss / n_segments + weight * cont_loss / max(n_segments - 1, 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        optimizer.step()

        dl = data_loss.item() / n_segments
        cl = cont_loss.item() / max(n_segments - 1, 1)
        loss_history.append(dl)
        if (i + 1) % 25 == 0:
            print(f"     Iter {i + 1}: data={dl:.6f}  cont={cl:.6f}", flush=True)

    return loss_history


def train_adam(model, mean_beat, t_save, u0, maxiters=200, lr=0.005):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history = []
    for i in range(maxiters):
        optimizer.zero_grad()
        loss = loss_fn(model, mean_beat, t_save, u0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        loss_history.append(loss.item())
        if (i + 1) % 25 == 0:
            print(f"     Iter {i + 1}: loss = {loss.item():.6f}", flush=True)
    return loss_history


def train_bfgs(model, mean_beat, t_save, u0, maxiters=50):
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=5,
        history_size=10,
        line_search_fn="strong_wolfe",
    )
    loss_history = []
    prev_loss = float("inf")
    for i in range(maxiters):
        loss_val = [0.0]

        def closure():
            optimizer.zero_grad()
            loss = loss_fn(model, mean_beat, t_save, u0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            loss_val[0] = loss.item()
            return loss

        optimizer.step(closure)
        loss_history.append(loss_val[0])
        if (i + 1) % 10 == 0:
            print(f"     Iter {i + 1}: loss = {loss_val[0]:.6f}", flush=True)
        if loss_val[0] > prev_loss:
            break
        prev_loss = loss_val[0]
    return loss_history


def _rk4_solve(model, u0, t, substeps=4):
    dt_data = t[1] - t[0]
    dt = dt_data / substeps
    states = [u0]
    u = u0
    for i in range(len(t) - 1):
        ti = t[i]
        for _ in range(substeps):
            k1 = model(ti, u)
            k2 = model(ti + dt / 2, u + dt / 2 * k1)
            k3 = model(ti + dt / 2, u + dt / 2 * k2)
            k4 = model(ti + dt, u + dt * k3)
            u = u + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
            u = torch.clamp(u, -10.0, 10.0)
            ti = ti + dt
        states.append(u)
    return torch.stack(states)


def _solve_segment_batched(model, beats_batch, start, end, w_curr, fs, scale):
    # beats_batch: (B, n), w_curr: (B,). Resuelve un segmento para TODO el batch a la vez.
    t_seg = torch.linspace(0, (end - start - 1) / fs, end - start, dtype=DTYPE)
    target = beats_batch[:, start:end]                       # (B, L)
    u0_k = torch.stack([beats_batch[:, start], w_curr], dim=-1)  # (B, 2)
    sol = _rk4_solve(model, u0_k, t_seg)                     # (L, B, 2)
    v_pred = sol[..., 0].transpose(0, 1)                     # (B, L)
    seg_loss = torch.mean((target - v_pred) ** 2) * scale
    seg_loss.backward()
    return seg_loss.item(), sol[-1, :, 1].detach()           # nuevo w_curr: (B,)


def train_individual_beats(model, beats, fs=360, n_segments=10, batch_size=16,
                           maxiters=200, lr=0.001):
    import random
    import gc
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history = []

    beats = list(beats)
    n = len(beats[0])
    seg_len = n // n_segments

    for i in range(maxiters):
        batch = random.sample(beats, min(batch_size, len(beats)))
        beats_batch = torch.as_tensor(np.asarray(batch), dtype=DTYPE)  # (B, n)
        optimizer.zero_grad()
        # mean sobre B en cada segmento -> escalamos solo por n_segments
        scale = 1.0 / n_segments

        epoch_loss = 0.0
        w_curr = torch.zeros(beats_batch.shape[0], dtype=DTYPE)
        for k in range(n_segments):
            start = k * seg_len
            end = min((k + 1) * seg_len, n - 1) + 1
            sl, w_curr = _solve_segment_batched(model, beats_batch, start, end, w_curr, fs, scale)
            epoch_loss += sl

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if (i + 1) % 5 == 0:
            gc.collect()

        loss_history.append(epoch_loss)
        if (i + 1) % 25 == 0:
            print(f"     Iter {i + 1}: loss = {epoch_loss:.6f}", flush=True)

    return loss_history


def train_full(model, mean_beat, t_save, u0, train_beats=None,
               ms_iters=300, adam_iters=200, bfgs_iters=50, beat_iters=200, lr=0.005):
    print(f"  Fase 1 — Multiple Shooting ({ms_iters} iter, 10 segmentos)...", flush=True)
    hist_ms = train_multiple_shooting(
        model, mean_beat, t_save, n_segments=10, maxiters=ms_iters, lr=lr * 2
    )

    print(f"  Fase 2 — Adam single-shooting ({adam_iters} iter, lr={lr})...", flush=True)
    hist_adam = train_adam(model, mean_beat, t_save, u0, maxiters=adam_iters, lr=lr)

    print(f"  Fase 3 — L-BFGS ({bfgs_iters} iter)...", flush=True)
    hist_bfgs = train_bfgs(model, mean_beat, t_save, u0, maxiters=bfgs_iters)

    loss_history = hist_ms + hist_adam + hist_bfgs

    if train_beats is not None and beat_iters > 0:
        print(f"  Fase 4 — Individual beats ({beat_iters} iter, {len(train_beats)} beats)...", flush=True)
        hist_beats = train_individual_beats(
            model, train_beats, n_segments=10, batch_size=4,
            maxiters=beat_iters, lr=lr / 5
        )
        loss_history += hist_beats

    loss_final = loss_history[-1]
    epochs_done = len(loss_history)
    return loss_history, loss_final, epochs_done


def save_params(path, model, loss_history, loss_final=0.0, epochs_done=0):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "loss_history": loss_history,
            "loss_final": loss_final,
            "epochs_done": epochs_done,
        },
        path,
    )


def load_params(path, model=None):
    checkpoint = torch.load(path, weights_only=False)
    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    return (
        checkpoint["model_state_dict"],
        checkpoint["loss_history"],
        checkpoint["loss_final"],
        checkpoint["epochs_done"],
    )
