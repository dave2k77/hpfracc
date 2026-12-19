# Brain and Observation Models

HPFRACC's `hp.brain` and `hp.observe` namespaces provide **experimental**
domain-level research prototypes built directly on the validated Caputo FDE
solvers and stochastic helpers. Per the
[Domain Model Guardrails](../developer/domain-model-guardrails.md), every
connectome, observation, and phantom-brain result carries an explicit
non-clinical disclaimer and does **not** imply biological, clinical, diagnostic,
or subject-specific validity.

## Synthetic Modular Connectome (`hp.brain.random_modular`)

`hp.brain.random_modular` constructs an `(n_nodes, n_nodes)` synthetic
structural connectivity matrix `W` with balanced block assignments (`n_modules`),
intra-module probability `p_intra` / weight `weight_intra`, inter-module
probability `p_inter` / weight `weight_inter`, zero self-connections, optional
symmetrization, and spectral-radius (`spectral_radius`) or row-sum (`row_sum`)
normalization. Weights follow the row-target, column-source convention so
excitatory network input at node `i` is `(W @ E)_i = sum_j W_{ij} E_j`.

## Fractional Wilson-Cowan Node Dynamics (`hp.brain.FractionalWilsonCowan`)

At each node `i = 1, ..., n_nodes` with excitatory-inhibitory state `(E_i, I_i)`
(array shape `(..., n_nodes, 2)`), `hp.brain.FractionalWilsonCowan` evaluates:

$$
\begin{aligned}
D_C^\alpha E_i &= \frac{1}{\tau_e}\Bigl[-E_i + (1 - r_e E_i)\,S_e\bigl(c_{ee} E_i - c_{ei} I_i + g (W E)_i + p_{\mathrm{ext}} + p_{\mathrm{in}} - \theta_e\bigr)\Bigr], \\
D_C^\alpha I_i &= \frac{1}{\tau_i}\Bigl[-I_i + (1 - r_i I_i)\,S_i\bigl(c_{ie} E_i - c_{ii} I_i + q_{\mathrm{ext}} + q_{\mathrm{in}} - \theta_i\bigr)\Bigr],
\end{aligned}
$$

where $S_k(u) = \frac{1}{1 + \exp(-a_k u)}$ (`jax.nn.sigmoid`). Matrix contractions
use `precision="highest"` and preserve `float32` operands even when
`JAX_ENABLE_X64=1`.

| Parameter | Default | Description |
| --- | ---: | --- |
| `tau_e`, `tau_i` | `1.0`, `2.0` | Excitatory / inhibitory population time constants (`> 0`). |
| `c_ee`, `c_ei` | `12.0`, `4.0` | Local E->E self-excitation and I->E inhibition weights. |
| `c_ie`, `c_ii` | `13.0`, `11.0` | Local E->I excitation and I->I self-inhibition weights. |
| `a_e`, `a_i` | `1.2`, `1.0` | Sigmoid gain slopes (`> 0`). |
| `theta_e`, `theta_i` | `2.8`, `4.0` | Sigmoid firing thresholds. |
| `r_e`, `r_i` | `0.0`, `0.0` | Refractory saturation constants (`>= 0`). |
| `coupling_strength` (`g`) | `1.0` | Global long-range excitatory coupling multiplier. |
| `p_ext`, `q_ext` | `1.25`, `0.0` | Constant external drive to excitatory / inhibitory pools. |

`jacobian(state, params=None)` differentiates the flattened state dynamics via
forward-mode autodiff (`jax.jacfwd`) to expose exact `(2 * n_nodes, 2 * n_nodes)`
linearized Jacobians around operating states for model-relative regime checks.

### Model-Relative Mathematical References

- Wilson, H. R., & Cowan, J. D. (1972). Excitatory and inhibitory interactions
  in localized populations of model neurons. *Biophysical Journal*, 12(1), 1–24.
- Matignon, D. (1996). Stability results for fractional differential equations
  with applications to control processing. *Computational Engineering in Systems
  Applications*, 2, 963–968.

In the decoupled zero-refractory limit ($c_* = 0,\, g = 0,\, r_* = 0$), each node
population obeys $D_C^\alpha u = (-u + u^*) / \tau$ with exact closed-form
Mittag-Leffler relaxation $u(t) = u^* + (u_0 - u^*) E_\alpha(-t^\alpha / \tau)$.

## Linear Sensor Projection (`hp.observe.LinearLeadField`, `hp.observe.run`)

`hp.observe.LinearLeadField` provides a synthetic linear dipole projection proxy
mapping latent node states `(..., n_nodes, state_dim)` via `source_weights`
(defaulting to the excitatory population `E` when `state_dim == 2` and no custom
weights are given) and an `(n_channels, n_nodes)` projection matrix `M`:
`Y = S @ M^T`. `LinearLeadField.synthetic` constructs a smooth unit-circle
Gaussian proximity kernel with optional average-reference subtraction.

`hp.observe.run` applies an observation model to a `SimulationResult` or latent
trajectory in either `"deterministic"` mode (clean projection) or
`"probabilistic"` mode (Gaussian sensor noise with explicit `noise_scale > 0`
and `rng_key`).

## Two-Stage Synaptic Filter & Affine Observation Map (v0.2.0 M1)

> **Release status:** Unreleased `v0.2.0` Milestone 1 additions on `main`
> (`Experimental` tier; not included in tagged `0.1.0.post1`).

`hp.observe.TwoStageSynapticFilter` implements the exact held-input
discretisation of the cascaded second-order alpha-function filter:

$$
\left(1 + \tau_e \frac{d}{dt}\right)^2 y(t) = \text{gain} \cdot x(t).
$$

With $r = \Delta t / \tau_e$ and $e = e^{-r}$, the state recursion is:

$$
a_n = e\,a_{n-1} + (1 - e)\,x_n, \qquad
b_n = e\,b_{n-1} + r e\,a_{n-1} + (1 - e - r e)\,x_n,
$$

using a stabilized Taylor expansion for $1 - e - r e$ when $r \le 10^{-4}$ to
prevent cancellation.

`hp.observe.AffineObservationMap` composes deterministic drift $m(t_n)$,
multiplicative gain $g(t_n)$, optional `TwoStageSynapticFilter`, and optional
Gaussian sensor noise $\varepsilon_n$:

$$
Y_n = m(t_n) + g(t_n)\,(h_\tau * X)_n + \varepsilon_n.
$$

## Assumptions & Guardrails

- Both `FractionalWilsonCowan` and `LinearLeadField` are structural mathematical
  proxies, not anatomically realistic cortical columns or biophysical Maxwell/BEM
  head models.
- Regime transitions (fixed-point relaxation vs. coupled oscillation) and inferred
  criticality signatures depend strictly on model equations, solver grid,
  fractional order, and sensor projection.
- Every `Connectome`, `ObservationResult`, and `PhantomSimulationResult`
  carries `disclaimer = hp.brain.NON_CLINICAL_DISCLAIMER` and `Provenance`.
