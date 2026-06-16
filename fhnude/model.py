import torch
import torch.nn as nn

# Precision global. float32 es ~2x mas rapido en CPU que float64 y suficiente aqui.
DTYPE = torch.float32


class FHNODE(nn.Module):
    def __init__(self, c=3.0, tau=1.0, a=0.7, b=0.8):
        super().__init__()
        self.nn_model = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.c = nn.Parameter(torch.tensor(c, dtype=DTYPE))
        self.tau = nn.Parameter(torch.tensor(tau, dtype=DTYPE))
        self.a = nn.Parameter(torch.tensor(a, dtype=DTYPE))
        self.b = nn.Parameter(torch.tensor(b, dtype=DTYPE))

    def forward(self, t, u):
        # Soporta u escalar de shape (2,) o batcheado de shape (..., 2).
        v = u[..., 0]
        w = u[..., 1]
        nn_input = torch.stack([v, w], dim=-1)
        nn_out = self.nn_model(nn_input).squeeze(-1)
        dv = self.c * (v - v ** 3 / 3 - w + nn_out)
        dw = (1 / self.tau) * (v + self.a - self.b * w)
        return torch.stack([dv, dw], dim=-1)


def build_model(seed=42, c=3.0, tau=1.0, a=0.7, b=0.8):
    torch.manual_seed(seed)
    model = FHNODE(c=c, tau=tau, a=a, b=b).to(DTYPE)
    for m in model.nn_model:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return model
