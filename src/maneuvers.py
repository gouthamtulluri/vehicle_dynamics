import numpy as np

#Maneuver signal for steering

#Ramp signal

def make_ramp_step(max_angle_deg=7.0, t_start=0.5, t_ramp=0.2):
    if t_ramp <= 0:
        raise ValueError("t_ramp can't be negative")
    def delta_fn(t):
        if t < t_start:
            return 0.0
        elif t < (t_start + t_ramp) and t>= t_start:
            return np.deg2rad(max_angle_deg * (t - t_start)/t_ramp)
        else : return np.deg2rad(max_angle_deg)
    return delta_fn

#Sine Sweep

def make_sine_sweep(amplitude_deg=2.5, f_start=0.2, f_end=2.5, t_end=10.0, t_start=0.5):
    if t_end <= t_start:
        raise ValueError("t_end can't be less than t_start")
    amplitude = np.deg2rad(amplitude_deg)
    period = t_end - t_start
    t_taper = min(0.5, 0.1 * period)
    if not np.isfinite(t_taper) or t_taper < 0.0 or t_taper > period:
        raise ValueError("t_taper must be finite and between 0 and (t_end - t_start)")
    t_fade = t_end - t_taper

    def delta_fn(t):
        if t <= t_start or t >= t_end:
            return 0.0
        tau = t - t_start
        raw = amplitude * np.sin(2 * np.pi * (f_start * tau + (f_end - f_start) * (tau**2) / (2 * period)))
        if t_taper > 0.0 and t > t_fade:
            u = (t - t_fade) / t_taper
            return float(0.5 * (1.0 + np.cos(np.pi * u)) * raw)
        return float(raw)
    
    return delta_fn

#Double Lane Change

def make_double_lane_change(amplitude_deg=4.5, period=2.0, t_start=1.0, gap=1.0):
    if period <= 0:
        raise ValueError("Period has to be positive")
    if gap < 0:
        raise ValueError("Gap can't be less than zero")
    amplitude = np.deg2rad(amplitude_deg)
    def delta_fn(t):
        if (t >= t_start and t<= (t_start + period)): 
            return amplitude * np.sin(2*np.pi * (t - t_start) / period)
        elif (t >= (t_start + period + gap) and t<= (t_start + period + gap + period)): 
            return -amplitude * np.sin(2*np.pi * (t - (t_start + period + gap)) / period)
        else: return 0.0
    return delta_fn