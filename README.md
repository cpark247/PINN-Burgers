# PINN for the 1-D Burgers' Equation

A small, self-contained **Physics-Informed Neural Network (PINN)** that solves the
viscous Burgers' equation using PyTorch — no training data, just physics.

This is the canonical PINN benchmark from
[Raissi, Perdikaris & Karniadakis (2019)](https://www.sciencedirect.com/science/article/pii/S0021999118307125).

## The problem

$$u_t + u\,u_x - \nu\,u_{xx} = 0,\qquad x\in[-1,1],\ t\in[0,1],\qquad \nu = \tfrac{0.01}{\pi}$$

- **Initial condition:** $u(x,0) = -\sin(\pi x)$
- **Boundary conditions:** $u(-1,t) = u(1,t) = 0$

The solution develops a steep gradient (a near-shock) close to $x=0$ as time
increases — a classic competition between nonlinear advection and diffusion.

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
