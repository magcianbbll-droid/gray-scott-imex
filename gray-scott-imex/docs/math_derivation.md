# Mathematical Derivation: IMEX Crank-Nicolson for Gray-Scott

## 1. Model Equations

The Gray-Scott reaction-diffusion system:

$$\frac{\partial u}{\partial t} = D_u \nabla^2 u \underbrace{- uv^2 + f(1-u)}_{\text{reaction } f(u,v)}$$

$$\frac{\partial v}{\partial t} = D_v \nabla^2 v \underbrace{+ uv^2 - (f+k)v}_{\text{reaction } g(u,v)}$$

Parameters: $D_u = 0.16$, $D_v = 0.08$, $f \in [0.02, 0.06]$, $k \in [0.04, 0.08]$

---

## 2. Why IMEX? The Stiffness Problem

Explicit Euler stability requires the CFL condition:

$$\Delta t \leq \frac{h^2}{2D_{\max}}$$

For $N = 256$ grid points ($h = 1/256$) and $D_u = 0.16$:

$$\Delta t_{\max} \approx \frac{(1/256)^2}{2 \times 0.16} \approx 7.6 \times 10^{-6}$$

For $T = 5000$, this requires ~$6.6 \times 10^8$ steps — computationally intractable.

**Solution: Treat diffusion implicitly (unconditionally stable), reaction explicitly (avoid nonlinear solve).**

---

## 3. IMEX Crank-Nicolson Discretization

### Time discretization (Crank-Nicolson for diffusion):

$$\frac{u^{n+1} - u^n}{\Delta t} = D_u \cdot \frac{\mathcal{L}u^{n+1} + \mathcal{L}u^n}{2} + f(u^n, v^n)$$

Rearranging:

$$\left(I - \frac{\Delta t}{2} D_u \mathcal{L}\right) u^{n+1} = \left(I + \frac{\Delta t}{2} D_u \mathcal{L}\right) u^n + \Delta t \cdot f(u^n, v^n)$$

Similarly for $v$:

$$\left(I - \frac{\Delta t}{2} D_v \mathcal{L}\right) v^{n+1} = \left(I + \frac{\Delta t}{2} D_v \mathcal{L}\right) v^n + \Delta t \cdot g(u^n, v^n)$$

### Space discretization (2nd-order central differences):

$$\mathcal{L}u_{i,j} \approx \frac{u_{i-1,j} + u_{i+1,j} + u_{i,j-1} + u_{i,j+1} - 4u_{i,j}}{h^2}$$

### 2D Laplacian via Kronecker product:

Let $A \in \mathbb{R}^{N \times N}$ be the 1D tridiagonal Laplacian with periodic BCs:

$$A = \frac{1}{h^2}\begin{pmatrix} -2 & 1 & & 1 \\ 1 & -2 & 1 & \\ & \ddots & \ddots & \ddots \\ 1 & & 1 & -2 \end{pmatrix}$$

Then the 2D Laplacian is:

$$\mathcal{L}_{2D} = I_N \otimes A + A \otimes I_N \in \mathbb{R}^{N^2 \times N^2}$$

This is sparse with at most 5 nonzeros per row.

---

## 4. Computational Efficiency: LU Pre-factorization

The implicit matrices $A_u = I - \frac{\Delta t}{2} D_u \mathcal{L}$ and $A_v = I - \frac{\Delta t}{2} D_v \mathcal{L}$ are **time-invariant** (constant $\Delta t$). 

Perform LU factorization **once** before the time loop:

```python
lu_u = splu(Au.tocsc())  # O(N^1.5) cost, done once
lu_v = splu(Av.tocsc())

for step in range(n_steps):
    rhs_u = Eu @ u_flat + dt * f(u, v)
    u_new = lu_u.solve(rhs_u)   # O(N) per step via back-substitution
```

Total cost: $O(N^{1.5})$ setup + $O(N \cdot T/\Delta t)$ time-stepping.

---

## 5. Linear Stability Analysis (Turing Instability)

### Uniform steady states

Setting $\partial_t = 0$ and $\nabla^2 = 0$, the trivial steady state is $(u_0, v_0) = (1, 0)$.

### Linearization

Let $u = u_0 + \tilde{u}$, $v = v_0 + \tilde{v}$ with $|\tilde{u}|, |\tilde{v}| \ll 1$. The linearized system is:

$$\partial_t \begin{pmatrix} \tilde{u} \\ \tilde{v} \end{pmatrix} = J \begin{pmatrix} \tilde{u} \\ \tilde{v} \end{pmatrix} + D \nabla^2 \begin{pmatrix} \tilde{u} \\ \tilde{v} \end{pmatrix}$$

where $J$ is the Jacobian of reaction terms and $D = \text{diag}(D_u, D_v)$.

### Fourier ansatz

Assume plane wave perturbations: $(\tilde{u}, \tilde{v})^T = (a, b)^T e^{\sigma t + i\mathbf{k}\cdot\mathbf{x}}$

Substituting ($\nabla^2 \to -k^2$):

$$\sigma \begin{pmatrix} a \\ b \end{pmatrix} = \underbrace{(J - k^2 D)}_{M(k^2)} \begin{pmatrix} a \\ b \end{pmatrix}$$

### Dispersion relation

The growth rate $\sigma$ satisfies:

$$\sigma^2 - \text{tr}(M)\,\sigma + \det(M) = 0$$

with:
$$\text{tr}(M) = \text{tr}(J) - k^2(D_u + D_v)$$
$$\det(M) = \det(J) - k^2(D_v J_{11} + D_u J_{22}) + k^4 D_u D_v$$

### Turing instability criterion

The uniform state is stable without diffusion: $\text{tr}(J) < 0$, $\det(J) > 0$.

Turing instability occurs when diffusion **destabilizes** the system for some wavenumber $k^*$:

$$\det(M(k^{*2})) < 0$$

The critical wavenumber minimizes $\det(M)$:

$$k^{*2} = \sqrt{\frac{\det(J)}{D_u D_v}}$$

**Turing instability condition:**

$$\boxed{D_v J_{11} + D_u J_{22} > 2\sqrt{D_u D_v \det(J)}}$$

This requires $D_v > D_u$ (the activator diffuses slower than the inhibitor) — the **Turing mechanism**.
