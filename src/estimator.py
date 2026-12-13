import numpy as np
from collections.abc import Callable, Sequence
from dataclasses import replace, dataclass
from src.params import VehicleParams
from src.vehicle_model import simulate, lateral_acceleration
from scipy.optimize import least_squares

def make_steering_interpolator(
    time_s: np.ndarray,
    delta_rad: np.ndarray,
) -> Callable[[float], float]:

    time = np.array(time_s, dtype=float, copy=True)
    delta = np.array(delta_rad, dtype=float, copy=True)
    if (time.ndim != 1 or delta.ndim !=1):
        raise ValueError("Invalid Dimensions")
    t_l = len(time)
    d_l = len(delta)
    if t_l != d_l:
        raise ValueError("Mismatched Lengths")
    if t_l < 2:
        raise ValueError("Number of Samples can't be less than two")
    if not np.all(np.isfinite(time)):
        raise ValueError("Time sample not finite")
    if not np.all(np.isfinite(delta)):
        raise ValueError("Steering sample not finite")
    if np.any(np.diff(time) <= 0):
        raise ValueError("Time should be strictly-increasing")

    t_min = float(time[0])
    t_max = float(time[-1])
    tol = 1e-9

    def delta_fn(t: float) -> float:
        t_val = float(t)
        if not np.isfinite(t_val):
            raise ValueError("Invalid time input")
        if t_val < t_min - tol or t_val > t_max + tol:
            raise ValueError("Time out of bounds")
        return float(np.interp(t_val, time, delta))
    return delta_fn

def params_from_vector(
    theta: np.ndarray,
    base_params: VehicleParams,
) -> VehicleParams:
    theta_arr = np.asarray(theta,dtype=float)
    if (theta_arr.shape != (4,) or np.any(theta_arr <=0) or not np.all(np.isfinite(theta_arr))):
        raise ValueError("Invalid Parameters")
    c_af, c_ar, i_z, mu = (float(v) for v in theta_arr)
    B_f_new = c_af / (base_params.C * mu * base_params.F_zf)
    B_r_new = c_ar / (base_params.C * mu * base_params.F_zr)
    return replace(base_params, B_f = B_f_new, B_r = B_r_new, mu = mu, I_z = i_z)

def simulate_log(
        log: dict[str, np.ndarray],
        params: VehicleParams,
        tire_model: str = "pacejka",
) -> tuple[np.ndarray, np.ndarray]:
    
    required_keys = ("Time[s]", "Steering_Input[rad]", "Speed[m/s]")
    if any(k not in log for k in required_keys):
        raise ValueError("Missing required log keys")
    
    time = np.array(log["Time[s]"], dtype=float, copy=True)
    delta = np.array(log["Steering_Input[rad]"], dtype=float, copy=True)
    speed = np.array(log["Speed[m/s]"], dtype=float, copy=True)

    if (time.ndim != 1 or delta.ndim !=1 or speed.ndim!=1):
        raise ValueError("Invalid Dimensions")
    
    t_l = len(time)
    d_l = len(delta)
    s_l = len(speed)

    if not (t_l == d_l == s_l):
        raise ValueError("Mismatched Lengths")
    if t_l < 2:
        raise ValueError("Number of Samples can't be less than two")
    
    if not np.all(np.isfinite(time)):
        raise ValueError("Time sample not finite")
    if not np.all(np.isfinite(delta)):
        raise ValueError("Steering sample not finite")
    if not np.all(np.isfinite(speed)):
        raise ValueError("Speed sample not finite")

    dt_steps = np.diff(time)
    dt = float(dt_steps[0])   
    if np.any(dt_steps <= 0):
        raise ValueError("Time should be strictly-increasing")
    if not np.isclose(time[0], 0.0, atol=1e-9):
        raise ValueError("Start Time out of bounds")
    if not np.allclose(dt_steps, dt, rtol=1e-6, atol=1e-9):
        raise ValueError("Sampling Frequency is not constant")

    v_x = float(speed[0]) 
    if np.any(speed <= 0):
        raise ValueError("Speed should be positive")
    if not np.allclose(speed, v_x, rtol=1e-6, atol=1e-9):
        raise ValueError("Speed is not constant")

    delta_fn = make_steering_interpolator(time, delta)
    initial_state = np.zeros(5)
    t_end = float(time[-1])

    t_sim, states = simulate(initial_state=initial_state, delta_fn=delta_fn, v_x=v_x, params=params, t_end=t_end, dt=dt, tire_model=tire_model)
    a_y = lateral_acceleration(t_sim, states, delta_fn, v_x, params=params, tire_model=tire_model)

    r_pred = np.asarray(states[:,1], dtype=float)
    a_y_pred = np.asarray(a_y, dtype=float)

    if not (r_pred.shape == time.shape == a_y_pred.shape):
        raise ValueError("Simulation and Log shape mismatch")   

    if len(t_sim)!= len(time) or not np.allclose(t_sim, time, rtol=0.0, atol=1e-9):
        raise ValueError("Timestamps don't match between simulation and log data")

    return (r_pred, a_y_pred)

def compute_residuals(
    theta: np.ndarray,
    logs: Sequence[dict[str, np.ndarray]],
    base_params: VehicleParams,
    sigma_r: float,
    sigma_ay: float,
    tire_model: str = "pacejka",
) -> np.ndarray:

    residuals: list[np.ndarray] = []
    required_keys = ("Measured_Yawrate[rad/s]", "Measured_LatAcc[m/s^2]")
    params = params_from_vector(theta, base_params)
    if len(logs) == 0:
        raise ValueError("Empty log")
    sigma_r = float(sigma_r)
    sigma_ay = float(sigma_ay)
    if not np.isfinite(sigma_r) or sigma_r <= 0.0:
        raise ValueError("sigma_r must be finite and positive")
    if not np.isfinite(sigma_ay) or sigma_ay <= 0.0:
        raise ValueError("sigma_ay must be finite and positive")

    for log in logs: 

        if not isinstance(log, dict):
            raise ValueError("Each entry in logs must be a dict")   
        if any(k not in log for k in required_keys):
            raise ValueError("Missing required log keys")

        r_log = np.asarray(log["Measured_Yawrate[rad/s]"], dtype=float)
        ay_log = np.asarray(log["Measured_LatAcc[m/s^2]"], dtype=float)

        if (r_log.ndim != 1 or ay_log.ndim !=1):
            raise ValueError("Invalid Dimensions")
        
        r_l = len(r_log)
        ay_l = len(ay_log)

        if not (r_l == ay_l):
            raise ValueError("Mismatched Lengths")
        if r_l < 2:
            raise ValueError("Number of Samples can't be less than two")  
        if not np.all(np.isfinite(r_log)):
            raise ValueError("Yaw rate sample not finite")
        if not np.all(np.isfinite(ay_log)):
            raise ValueError("Lateral Acceleration sample not finite")

        r_pred, ay_pred = simulate_log(log, params, tire_model=tire_model)

        if r_log.shape != r_pred.shape or ay_log.shape != ay_pred.shape:
            raise ValueError("Predicted and Logged Output shapes mismatch")

        residuals.append((r_pred - r_log) / sigma_r)
        residuals.append((ay_pred - ay_log) / sigma_ay)

    return np.concatenate(residuals)

@dataclass(frozen=True)
class EstimationResult:
    params: VehicleParams
    theta: np.ndarray
    theta_std: np.ndarray
    cov: np.ndarray
    corr: np.ndarray
    reduced_chi2: float
    cost: float
    success: bool
    message: str
    nfev: int

def estimate_parameters(
    logs: Sequence[dict[str, np.ndarray]],
    initial_guess: np.ndarray,
    base_params: VehicleParams,
    sigma_r: float,
    sigma_ay: float,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    tire_model: str = "pacejka",
) -> EstimationResult:
    
    initial_guess = np.array(initial_guess, dtype=float, copy=True)
    if initial_guess.shape != (4,) or not np.all(np.isfinite(initial_guess)) or np.any(initial_guess <= 0):
        raise ValueError("Invalid initial guess")
    
    if bounds is None:
        lower = np.array([1.0e4, 1.0e4, 500.0, 0.2], dtype=float)
        upper = np.array([3.0e5, 3.0e5, 1.0e4, 1.5], dtype=float)
    else : lower, upper = bounds
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if lower.shape != (4,) or upper.shape != (4,) or np.any(lower <=0) or np.any(lower >= upper) or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("Invalid bounds")
    if np.any(initial_guess < lower) or np.any(initial_guess > upper):
        raise ValueError("Out of bounds initial guess")

    res = least_squares(fun=compute_residuals,
        x0 = initial_guess,
        bounds=(lower, upper),
        method="trf",
        x_scale="jac",
        args=(logs, base_params, sigma_r, sigma_ay, tire_model),
    )

    theta_hat = np.asarray(res.x, dtype=float)
    e = np.asarray(res.fun, dtype=float)
    J = np.asarray(res.jac, dtype=float)

    n_obs = e.size
    n_params = theta_hat.size
    if n_obs <= n_params:
        raise ValueError("Need more residual samples than parameters")
    reduced_chi2 = float((e @ e) / (n_obs - n_params))
    

    _, s_vals, vt = np.linalg.svd(J, full_matrices=False)

    if s_vals[0] == 0 or np.any(s_vals <= 1e-12 * s_vals[0]):
        raise ValueError("Rank-deficient or unidentifiable")

    jtj_inv = (vt.T / (s_vals ** 2)) @ vt
    jtj_inv = 0.5 * (jtj_inv + jtj_inv.T)
    cov = reduced_chi2 * jtj_inv
    theta_std = np.sqrt(np.diag(cov))

    jtj_diag_std = np.sqrt(np.diag(jtj_inv))
    corr = jtj_inv / np.outer(jtj_diag_std, jtj_diag_std)
    corr = np.clip(corr, -1.0, 1.0)

    return EstimationResult(
        params=params_from_vector(theta_hat, base_params),
        theta=theta_hat,
        theta_std=theta_std,
        cov=cov,
        corr=corr,
        reduced_chi2=reduced_chi2,
        cost=float(res.cost),
        success=bool(res.success),
        message=str(res.message),
        nfev=int(res.nfev)
        )

    




