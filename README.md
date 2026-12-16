# Nonlinear Vehicle Dynamics & System Identification

2-DOF bicycle model and nonlinear parameter-identification pipeline in Python, comparing linear and Pacejka lateral tire models with a custom RK4 integrator. Estimates front/rear cornering stiffness, yaw inertia, and tire-road friction ($\theta = [C_{\alpha f}, C_{\alpha r}, I_z, \mu]^T$) from noisy multi-maneuver IMU logs using Trust-Region Reflective least squares and SVD-based uncertainty quantification.

Assumptions: constant longitudinal speed (`v_x`), no load transfer, ISO sign conventions (`alpha > 0 -> Fy > 0`).

![Ramp-step steer comparison](figures/step_steer_comparison.png)

7 deg ramp-step steer at 20 m/s (0.5 s to 0.7 s ramp). Pacejka lateral acceleration caps below `mu * g`; the linear model keeps climbing past 15 m/s².

## Model

State vector $x = [v_y,\, r,\, \psi,\, X,\, Y]^T$ at constant $v_x$:

$$\dot{v}_y = \frac{F_{yf}\cos\delta + F_{yr}}{m} - v_x r, \qquad \dot{r} = \frac{l_f F_{yf}\cos\delta - l_r F_{yr}}{I_z}$$

Slip angles (ISO sign convention, $\alpha > 0 \Rightarrow F_y > 0$):

$$\alpha_f = \delta - \mathrm{atan2}(v_y + l_f r,\, v_x), \qquad \alpha_r = -\mathrm{atan2}(v_y - l_r r,\, v_x)$$

Lateral tire forces (linear vs. Pacejka Magic Formula):

$$F_{y,\mathrm{lin}} = C_\alpha \alpha, \qquad F_{y,\mathrm{pac}} = D \sin\left(C \arctan\left(B\alpha - E(B\alpha - \arctan(B\alpha))\right)\right)$$

## Synthetic Sensor Data

Simulated Pacejka runs at $v_x = 25\text{ m/s}$ with zero-mean Gaussian IMU noise ($\sigma_r = 0.005\text{ rad/s}$, $\sigma_{a_y} = 0.1\text{ m/s}^2$) and independent seeds. Exported CSVs exclude ground-truth states and keep five SI channels (`Time[s]`, `Steering_Input[rad]`, `Speed[m/s]`, `Measured_Yawrate[rad/s]`, `Measured_LatAcc[m/s^2]`). The sine sweep uses a smooth raised-cosine fade-out taper to prevent end-of-sweep steering discontinuities.

| Log (`data/`) | Maneuver | Samples | Seed | Peak Measured $\lvert r \rvert$ | Peak Measured $\lvert a_y \rvert$ | Role |
|---|---|---|---|---|---|---|
| `ramp_log.csv` | Ramp-step (2.5°, 2.0 s ramp) | 401 | 42 | 0.296 rad/s | 7.03 m/s² | Identification (linear into nonlinear shoulder, $\mu$) |
| `sine_log.csv` | Sine sweep (1.5°, 0.2–2.5 Hz) | 1201 | 43 | 0.182 rad/s | 3.65 m/s² | Identification (transient response, $C_\alpha$, $I_z$) |
| `dlc_log.csv` | Double lane change (1.5°, $T = 2.0$ s) | 801 | 44 | 0.181 rad/s | 3.30 m/s² | Out-of-sample validation |


## Parameter Estimation & Uncertainty Quantification

Logged maneuvers are replayed through the RK4 plant using linear steering interpolation and stacked into a whitened residual vector $e(\theta) \in \mathbb{R}^{2\sum N_m}$ scaled by sensor standard deviations:

$$e_{r,k}(\theta) = \frac{r_{\mathrm{pred},k}(\theta) - r_{\mathrm{meas},k}}{\sigma_r}, \qquad e_{a_y,k}(\theta) = \frac{a_{y,\mathrm{pred},k}(\theta) - a_{y,\mathrm{meas},k}}{\sigma_{a_y}}$$

Parameters are identified via `scipy.optimize.least_squares` (`method="trf"`, `x_scale="jac"`) under physical box bounds to handle the five-order-of-magnitude scale spread between $C_\alpha$ and $\mu$. Parameter covariance and correlation are computed from the thin SVD of the final Jacobian ($J = U S V^T$) to avoid squaring the condition number of $J$ and to flag rank-deficient maneuvers:

$$
s^2 = \frac{e^T e}{N - p}, \qquad \Sigma_\theta = s^2 V S^{-2} V^T, \qquad \theta_{\mathrm{std}} = \sqrt{\mathrm{diag}(\Sigma_\theta)}
$$

## Identifiability Analysis

Starting from a perturbed initial guess (`[0.8, 1.2, 0.85, 1.15] * theta_true`), comparing single-maneuver fits against the stacked joint fit demonstrates why complementary excitation is required:

**Solver Diagnostics**

| Method | Converged | `nfev` | $\chi^2_{\mathrm{red}}$ | Max Off-Diag $\lvert \mathrm{corr} \rvert$ |
|---|---|---|---|---|
| Ramp Only | True | 9 | 0.969 | 0.996 |
| Sine Only | True | 8 | 1.002 | 0.971 |
| Joint (Ramp + Sine) | True | 7 | 0.993 | 0.987 |

**Parameter Estimates**

| Parameter | Unit | Ground Truth | Ramp Only | Sine Only | Joint (Ramp + Sine) |
|---|---|---|---|---|---|
| $C_{\alpha f}$ | N/rad | 74331.8 | 73966.0<br>(-0.49%, ±1.26%) | 73883.2<br>(-0.60%, ±0.58%) | 73836.3<br>(-0.67%, ±0.47%) |
| $C_{\alpha r}$ | N/rad | 62717.4 | 62321.6<br>(-0.63%, ±1.32%) | 62421.7<br>(-0.47%, ±0.64%) | 62292.2<br>(-0.68%, ±0.49%) |
| $I_z$ | kg·m² | 2500.0 | 2526.2<br>(+1.05%, ±2.21%) | 2494.8<br>(-0.21%, ±0.63%) | 2491.8<br>(-0.33%, ±0.57%) |
| $\mu$ | — | 0.850 | 0.849<br>(-0.10%, ±0.83%) | 0.847<br>(-0.40%, ±3.40%) | 0.853<br>(+0.40%, ±0.61%) |

*Cell format: `estimate` on line 1; `(error vs. ground truth %, ±1σ relative uncertainty %)` on line 2, where relative uncertainty is `100 * theta_std / estimate`. The left panel below plots `±2σ` error bars (≈95% confidence).*

![Single-maneuver vs. joint identifiability and correlation matrix](figures/identifiability_analysis.png)

- **Ramp only** excites tire saturation and identifies $\mu$ ($\pm 0.83\%$), but leaves $I_z$ weakly constrained ($\pm 2.21\%$) due to limited yaw-acceleration transients.
- **Sine only** constrains $I_z$ ($\pm 0.63\%$) and cornering stiffnesses via dynamic yaw reversals, but under-excites peak grip ($\mu$ uncertainty rises to $\pm 3.40\%$).
- **Joint estimation** recovers all four parameters within $0.7\%$ of truth, minimizes uncertainty across every parameter ($\pm 0.47\%$ to $\pm 0.61\%$), and achieves $\chi^2_{\mathrm{red}} = 0.993$.

## Out-of-Sample Holdout Validation

The jointly identified model is evaluated strictly out-of-sample on the unseen double lane change log (`data/dlc_log.csv`):

| Channel | Model | RMSE | NRMSE (%) | VAF (%) | Whitened RMS |
|---|---|---|---|---|---|
| Yaw Rate $r$ [rad/s] | Initial Guess | 0.03950 | 21.86 | 79.487 | 7.901 |
| Yaw Rate $r$ [rad/s] | Joint Fit | 0.00511 | 2.83 | 99.658 | 1.022 |
| Lat Acc $a_y$ [m/s²] | Initial Guess | 0.77075 | 23.39 | 77.742 | 7.708 |
| Lat Acc $a_y$ [m/s²] | Joint Fit | 0.09536 | 2.89 | 99.660 | 0.954 |

![Out-of-sample double lane change validation and whitened residuals](figures/holdout_validation.png)

Holdout VAF rises from ~78–79% to **99.66%** on both channels, with RMSE matching the true IMU noise floors ($\sigma_r = 0.005\text{ rad/s}$, $\sigma_{a_y} = 0.1\text{ m/s}^2$) and whitened residuals tracking unit-variance white noise inside the $\pm 2\sigma$ bands.

## Structure

```text
src/
  params.py               # vehicle parameters, static axle loads, Pacejka B/D
  tire_models.py          # linear and Pacejka Magic Formula lateral forces
  integrator.py           # 4th-order Runge-Kutta step
  vehicle_model.py        # 2-DOF dynamics [v_y, r, psi, X, Y], simulate, lateral_acceleration
  maneuvers.py            # steering factories (ramp-step, cosine-tapered sine sweep, DLC)
  data_generator.py       # Gaussian IMU noise injection and SI-unit CSV log I/O
  estimator.py            # log replay, whitened residuals, TRF least-squares, SVD covariance
tests/
  test_physics.py         # 7 physics checks (tire limits, RK4 decay, straight line, saturation)
  test_maneuvers.py       # 4 maneuver profile, boundary, and input-validation checks
  test_data_generator.py  # 5 data pipeline checks (zero-noise, determinism, stats, CSV I/O, guards)
  test_estimator.py       # 10 estimator checks (interpolation, replay, whitening, recovery, bounds)
scripts/
  plot_step_steer.py      # generates linear vs. Pacejka step-steer plot
  generate_datasets.py    # generates training (ramp, sine) and validation (DLC) CSV logs
  run_validation.py       # runs identifiability study, DLC holdout validation, and diagnostic plots
figures/                  # saved comparison, identifiability, and holdout validation figures
data/                     # generated locally via scripts/generate_datasets.py (gitignored)
```

## Usage

Requires `numpy`, `scipy`, `matplotlib`, and `pytest`.

```bash
PYTHONPATH=. python -m pytest -v
PYTHONPATH=. python scripts/plot_step_steer.py
PYTHONPATH=. python scripts/generate_datasets.py
PYTHONPATH=. python scripts/run_validation.py
```