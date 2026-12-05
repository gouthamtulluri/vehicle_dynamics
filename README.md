# Nonlinear Vehicle Dynamics & System Identification

2-DOF bicycle model in Python comparing linear and Pacejka lateral tire models with a custom RK4 integrator. Built as the plant for a lateral dynamics parameter-identification workflow (estimating cornering stiffness, friction, and yaw inertia from noisy sensor data).

Assumptions: constant longitudinal speed (`v_x`), no load transfer, ISO sign conventions (`alpha > 0 -> Fy > 0`).

![Ramp-step steer comparison](figures/step_steer_comparison.png)

7 deg ramp-step steer at 20 m/s (0.5 s to 0.7 s ramp). Pacejka lateral acceleration caps below `mu * g` (~8.83 m/s^2); the linear model keeps climbing past 15 m/s^2.

## Model

State vector $x = [v_y,\, r,\, \psi,\, X,\, Y]^T$ at constant $v_x$:

$$
\dot{v}_y = \frac{F_{yf}\cos\delta + F_{yr}}{m} - v_x r, \qquad
\dot{r} = \frac{l_f F_{yf}\cos\delta - l_r F_{yr}}{I_z}
$$

Slip angles (ISO sign convention, $\alpha > 0 \Rightarrow F_y > 0$):

$$
\alpha_f = \delta - \mathrm{atan2}(v_y + l_f r,\, v_x), \qquad
\alpha_r = -\mathrm{atan2}(v_y - l_r r,\, v_x)
$$

Lateral tire forces (linear vs. Pacejka Magic Formula):

$$
F_{y,\mathrm{lin}} = C_\alpha \alpha, \qquad
F_{y,\mathrm{pac}} = D \sin\left(C \arctan\left(B\alpha - E(B\alpha - \arctan(B\alpha))\right)\right)
$$

## Synthetic Sensor Data

Simulated Pacejka runs at $v_x = 25\text{ m/s}$ with zero-mean Gaussian IMU noise ($\sigma_r = 0.005\text{ rad/s}$, $\sigma_{a_y} = 0.1\text{ m/s}^2$) and independent seeds. Exported CSVs exclude ground-truth states and keep five SI channels (`Time[s]`, `Steering_Input[rad]`, `Speed[m/s]`, `Measured_Yawrate[rad/s]`, `Measured_LatAcc[m/s^2]`).

| Log | Maneuver | Samples | Seed | Peak $\|r\|$ | Peak $\|a_y\|$ | Role |
|---|---|---|---|---|---|---|
| `data/ramp_log.csv` | Ramp-step ($2.5^\circ$, $2.0\text{ s}$ ramp) | 401 | 42 | 0.287 rad/s | 6.88 m/s² | Identification (linear to saturation, $\mu$) |
| `data/sine_log.csv` | Sine sweep ($1.5^\circ$, $0.2\text{–}2.5\text{ Hz}$) | 1201 | 43 | 0.173 rad/s | 3.46 m/s² | Identification (transient response, $C_\alpha$, $I_z$) |
| `data/dlc_log.csv` | Double lane change ($1.5^\circ$, $T = 2.0\text{ s}$) | 801 | 44 | 0.173 rad/s | 3.04 m/s² | Validation |

## Structure

```text
src/
  params.py               # vehicle parameters, static axle loads, Pacejka B/D
  tire_models.py          # linear and Pacejka Magic Formula lateral forces
  integrator.py           # 4th-order Runge-Kutta step
  vehicle_model.py        # 2-DOF dynamics [v_y, r, psi, X, Y], simulate, lateral_acceleration
  maneuvers.py            # steering factories (ramp-step, sine sweep, double lane change)
  data_generator.py       # Gaussian IMU noise injection and SI-unit CSV log I/O
tests/
  test_physics.py         # 7 physics checks (tire limits, RK4 decay, straight line, saturation)
  test_maneuvers.py       # 4 maneuver profile, boundary, and input-validation checks
  test_data_generator.py  # 5 data pipeline checks (zero-noise, determinism, stats, CSV I/O, guards)
scripts/
  plot_step_steer.py      # generates linear vs. Pacejka step-steer plot
  generate_datasets.py    # generates training (ramp, sine) and validation (DLC) CSV logs
data/                     # generated locally via scripts/generate_datasets.py 
(gitignored)
```

## Usage

Requires `numpy`, `matplotlib`, and `pytest`.

```bash
PYTHONPATH=. python -m pytest -v
PYTHONPATH=. python scripts/plot_step_steer.py
PYTHONPATH=. python scripts/generate_datasets.py
```

## In progress

- Parameter estimation (`scipy.optimize.least_squares`) for $C_{\alpha f}$, $C_{\alpha r}$, $I_z$, and $\mu$
- Out-of-sample cross-validation on the unseen double lane change log