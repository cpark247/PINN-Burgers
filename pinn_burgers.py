"""
pinn_burgers.py
================
A minimal, heavily-commented Physics-Informed Neural Network (PINN) that solves
the 1-D viscous Burgers' equation:

    u_t + u * u_x - nu * u_xx = 0,      x in [-1, 1],  t in [0, 1]
    u(x, 0)  = -sin(pi * x)             (initial condition)
    u(-1, t) =  u(1, t) = 0             (boundary conditions)

with nu = 0.01 / pi.

This is the classic benchmark from Raissi, Perdikaris & Karniadakis (2019),
"Physics-Informed Neural Networks". No training *data* is required: the network
learns the solution purely by being penalised for violating
  (1) the PDE in the interior,
  (2) the initial condition at t = 0,
  (3) the boundary conditions at x = +/-1.

It trains on a laptop CPU in a few minutes.

Run:
    python pinn_burgers.py

Outputs (written next to this file):
    solution_heatmap.png   - u(x, t) over the whole domain
    snapshots.png          - u vs x at t = 0.25, 0.50, 0.75
"""

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 0. Configuration
# ----------------------------------------------------------------------
SEED = 0
N_COLLOCATION = 10_000     # interior points where we enforce the PDE
N_IC = 200                 # points used for the initial condition
N_BC = 200                 # points used for the boundary conditions
ADAM_ITERS = 8_000         # first-stage optimiser steps
LBFGS_ITERS = 500          # second-stage refinement (set 0 to skip)
LAYERS = (2, 32, 32, 32, 32, 1)   # network shape: input (x,t) -> output u
NU = 0.01 / np.pi          # viscosity constant in the PDE
HERE = os.path.dirname(os.path.abspath(__file__))

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ----------------------------------------------------------------------
# 1. The neural network: a plain MLP mapping (x, t) -> u
# ----------------------------------------------------------------------
class PINN(nn.Module):
    """Fully-connected network with tanh activations.

    We use tanh (not ReLU) because a PINN must be differentiated w.r.t. its
    *inputs* several times (we need u_x and u_xx). tanh is smooth and
    infinitely differentiable; ReLU's second derivative is zero everywhere,
    which would break the physics loss.
    """

    def __init__(self, layers=LAYERS):
        super().__init__()
        seq = []
        for i in range(len(layers) - 1):
            lin = nn.Linear(layers[i], layers[i + 1])
            nn.init.xavier_normal_(lin.weight)   # keeps signal variance stable
            nn.init.zeros_(lin.bias)
            seq.append(lin)
            if i < len(layers) - 2:              # no activation on output layer
                seq.append(nn.Tanh())
        self.net = nn.Sequential(*seq)

    def forward(self, x, t):
        # Stack the two coordinates into one (N, 2) tensor, then run the MLP.
        return self.net(torch.cat([x, t], dim=1))


# ----------------------------------------------------------------------
# 2. The physics: PDE residual via automatic differentiation
# ----------------------------------------------------------------------
def pde_residual(model, x, t):
    """Compute f = u_t + u*u_x - nu*u_xx at points (x, t).

    Derivatives come from torch.autograd.grad, so they are EXACT (machine
    precision), not finite-difference approximations. `create_graph=True`
    is essential: it lets us (a) take the second derivative u_xx and
    (b) back-propagate the loss through these derivatives during training.
    """
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)

    u = model(x, t)

    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]

    return u_t + u * u_x - NU * u_xx


# ----------------------------------------------------------------------
# 3. Sample the training points
# ----------------------------------------------------------------------
def make_training_points():
    # (a) Interior collocation points (x in [-1,1], t in [0,1]) for the PDE
    x_f = torch.rand(N_COLLOCATION, 1) * 2.0 - 1.0
    t_f = torch.rand(N_COLLOCATION, 1)

    # (b) Initial condition at t = 0:  u = -sin(pi x)
    x_ic = torch.rand(N_IC, 1) * 2.0 - 1.0
    t_ic = torch.zeros(N_IC, 1)
    u_ic = -torch.sin(np.pi * x_ic)

    # (c) Boundary conditions at x = -1 and x = +1:  u = 0
    n_each = N_BC // 2
    x_bc = torch.cat([-torch.ones(n_each, 1), torch.ones(n_each, 1)], dim=0)
    t_bc = torch.cat([torch.rand(n_each, 1), torch.rand(n_each, 1)], dim=0)
    u_bc = torch.zeros(2 * n_each, 1)

    tensors = [x_f, t_f, x_ic, t_ic, u_ic, x_bc, t_bc, u_bc]
    return [tn.to(device) for tn in tensors]


# ----------------------------------------------------------------------
# 4. The composite loss
# ----------------------------------------------------------------------
def compute_loss(model, pts):
    x_f, t_f, x_ic, t_ic, u_ic, x_bc, t_bc, u_bc = pts

    f = pde_residual(model, x_f, t_f)            # should be 0 everywhere
    loss_pde = torch.mean(f ** 2)

    loss_ic = torch.mean((model(x_ic, t_ic) - u_ic) ** 2)
    loss_bc = torch.mean((model(x_bc, t_bc) - u_bc) ** 2)

    total = loss_pde + loss_ic + loss_bc
    return total, (loss_pde.item(), loss_ic.item(), loss_bc.item())


# ----------------------------------------------------------------------
# 5. Train
# ----------------------------------------------------------------------
def train():
    model = PINN().to(device)
    pts = make_training_points()

    # Stage 1: Adam (robust, gets us into a good basin)
    adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    for it in range(ADAM_ITERS):
        adam.zero_grad()
        loss, parts = compute_loss(model, pts)
        loss.backward()
        adam.step()
        if it % 500 == 0:
            print(f"[Adam {it:5d}] total={loss.item():.3e}  "
                  f"pde={parts[0]:.2e} ic={parts[1]:.2e} bc={parts[2]:.2e}")

    # Stage 2: L-BFGS (second-order; sharpens the solution). Optional.
    if LBFGS_ITERS > 0:
        lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0,
                                  max_iter=LBFGS_ITERS, history_size=50,
                                  line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            loss, _ = compute_loss(model, pts)
            loss.backward()
            return loss

        lbfgs.step(closure)
        final, parts = compute_loss(model, pts)
        print(f"[L-BFGS done] total={final.item():.3e}  "
              f"pde={parts[0]:.2e} ic={parts[1]:.2e} bc={parts[2]:.2e}")

    return model


# ----------------------------------------------------------------------
# 6. Plot the learned solution
# ----------------------------------------------------------------------
def plot(model):
    n = 256
    xs = torch.linspace(-1, 1, n)
    ts = torch.linspace(0, 1, n)
    X, T = torch.meshgrid(xs, ts, indexing="ij")
    xf = X.reshape(-1, 1).to(device)
    tf = T.reshape(-1, 1).to(device)

    with torch.no_grad():
        U = model(xf, tf).cpu().reshape(n, n)

    # Heatmap u(x, t)
    plt.figure(figsize=(7, 4))
    pc = plt.pcolormesh(T.numpy(), X.numpy(), U.numpy(), shading="auto", cmap="rainbow")
    plt.colorbar(pc, label="u(x, t)")
    plt.xlabel("t"); plt.ylabel("x"); plt.title("PINN solution of Burgers' equation")
    plt.tight_layout()
    out1 = os.path.join(HERE, "solution_heatmap.png")
    plt.savefig(out1, dpi=150); print(f"Saved {out1}")

    # Snapshots at fixed times
    plt.figure(figsize=(7, 4))
    for tt in (0.25, 0.50, 0.75):
        xq = torch.linspace(-1, 1, 400).reshape(-1, 1).to(device)
        tq = torch.full_like(xq, tt)
        with torch.no_grad():
            uq = model(xq, tq).cpu().numpy()
        plt.plot(xq.cpu().numpy(), uq, label=f"t = {tt}")
    plt.xlabel("x"); plt.ylabel("u"); plt.legend()
    plt.title("Solution snapshots (note the sharp gradient forming near x = 0)")
    plt.tight_layout()
    out2 = os.path.join(HERE, "snapshots.png")
    plt.savefig(out2, dpi=150); print(f"Saved {out2}")


if __name__ == "__main__":
    trained = train()
    plot(trained)
    print("Done. Open solution_heatmap.png and snapshots.png to see the result.")
