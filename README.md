# PINN for the 1-D Burgers' Equation

A small, self-contained **Physics-Informed Neural Network (PINN)** that solves the
viscous Burgers' equation using PyTorch — no training data, just physics.

This is the canonical PINN benchmark from
[Raissi, Perdikaris & Karniadakis (2019)](https://www.sciencedirect.com/science/article/pii/S0021999118307125).
It's a great first project for moving from CFD into scientific machine learning,
because the *physics* (a nonlinear advection–diffusion PDE) is already familiar to you —
only the *learning* part is new.

## The problem

$$u_t + u\,u_x - \nu\,u_{xx} = 0,\qquad x\in[-1,1],\ t\in[0,1],\qquad \nu = \tfrac{0.01}{\pi}$$

- **Initial condition:** $u(x,0) = -\sin(\pi x)$
- **Boundary conditions:** $u(-1,t) = u(1,t) = 0$

The solution develops a steep gradient (a near-shock) close to $x=0$ as time
increases — the same advection-vs-diffusion competition you know from CFD.

## How a PINN works (the one idea)

A neural network $u_\theta(x,t)$ approximates the solution. Instead of fitting
data, we minimise three penalties:

1. **PDE residual** at random interior points: $f = u_t + u\,u_x - \nu u_{xx}$ should be 0.
2. **Initial condition**: $u_\theta(x,0)$ should equal $-\sin(\pi x)$.
3. **Boundary condition**: $u_\theta(\pm1,t)$ should equal 0.

The derivatives $u_t, u_x, u_{xx}$ are computed by **automatic differentiation**
(`torch.autograd.grad`) — exact, not finite differences. Total loss:

$$\mathcal{L} = \text{MSE}(f, 0) + \text{MSE}(u_\theta|_{t=0}, u_{\text{IC}}) + \text{MSE}(u_\theta|_{x=\pm1}, 0)$$

## Run it

```bash
# (recommended) create a virtual environment first
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python pinn_burgers.py
```

Trains in a few minutes on CPU. Produces:
- `solution_heatmap.png` — $u(x,t)$ over the whole domain
- `snapshots.png` — $u$ vs $x$ at $t = 0.25, 0.50, 0.75$ (watch the gradient sharpen)

## How to read the code (start here if you're rusty)

`pinn_burgers.py` is ordered top-to-bottom as you'd think about the problem:
1. **`PINN`** — the network. (Why `tanh` and not `ReLU`? See the comment.)
2. **`pde_residual`** — the heart: autograd to get `u_x`, `u_t`, `u_xx`.
3. **`make_training_points`** — sample interior / IC / BC points.
4. **`compute_loss`** — the three-term loss above.
5. **`train`** — Adam, then optional L-BFGS refinement.
6. **`plot`** — visualise.

## Things to try next (turn understanding into talking points)

- Change `NU` (viscosity) and watch the gradient get sharper/softer.
- Remove the L-BFGS stage — see how much it matters for accuracy.
- Plot the PDE residual field to see *where* the network struggles (near the shock).
- Compare against a reference solution (the analytical/Cole–Hopf or a fine CFD run).
- **Extend to 2-D** (e.g. steady heat conduction or a low-Re lid-driven cavity).

## Why this matters for interviews

After the ML-knowledge gap came up before, the goal isn't just to *have* this repo —
it's to be able to explain, from memory: why tanh, what `create_graph=True` does,
why the loss has three terms, and what PINNs are good at (and bad at — e.g. stiff
gradients, multi-scale problems). Owning those answers is the real deliverable.
