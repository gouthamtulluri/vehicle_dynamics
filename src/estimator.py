import numpy as np
from collections.abc import Callable
from dataclasses import replace
from src.params import VehicleParams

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
