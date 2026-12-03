#Testing for steering response
import numpy as np
import pytest
from src.maneuvers import make_ramp_step, make_sine_sweep, make_double_lane_change

def test_ramp_step_profile():

    # Arrange
    max_angle_deg = 7.0
    t_start = 0.5
    t_ramp = 0.2
    delta_fn = make_ramp_step(max_angle_deg=max_angle_deg, t_start=t_start, t_ramp=t_ramp)

    time_ramp_mid = t_start + 0.5 * t_ramp
    t_end_ramp = t_start + t_ramp
    t_after_ramp = t_end_ramp + 1.0

    # Act
    delta_zero = delta_fn(0.0)
    delta_negative = delta_fn(-1.0)
    delta_ramp_mid = delta_fn(time_ramp_mid)
    delta_end_ramp = delta_fn(t_end_ramp)
    delta_after_ramp = delta_fn(t_after_ramp)
    steer_end_true = np.deg2rad(max_angle_deg)

    # Assert
    assert delta_zero == 0.0
    assert delta_negative == 0.0
    assert np.isclose(delta_ramp_mid, 0.5 * steer_end_true, atol=1e-8)
    assert np.isclose(delta_end_ramp, steer_end_true, atol=1e-8)
    assert np.isclose(delta_after_ramp, steer_end_true, atol=1e-8)

def test_sine_sweep_bounds_and_window():
    
    # Arrange
    amplitude_deg=2.5
    f_start=0.2
    f_end=2.5
    t_end=10.0
    t_start=0.5
    delta_fn = make_sine_sweep(amplitude_deg=amplitude_deg, f_start=f_start, f_end=f_end, t_end=t_end, t_start=t_start)

    sample_time = np.linspace(t_start, t_end, 500)

    # Act
    delta_before_t_start = delta_fn(0.9 * t_start)
    delta_after_t_end = delta_fn(1.1 * t_end)
    amplitude = np.deg2rad(amplitude_deg)
    amplitude_sample = np.array([delta_fn(t) for t in sample_time])
    amplitude_sample_max = np.max(np.abs(amplitude_sample))

    # Assert
    assert delta_before_t_start == 0.0
    assert delta_after_t_end == 0.0
    assert (amplitude_sample_max <= amplitude and amplitude_sample_max > 0.9 * amplitude)

def test_double_lane_change_symmetry_and_zero_regions():
    
    # Arrange
    amplitude_deg=4.5
    period=2.0
    t_start=1.0
    gap=1.0
    delta_fn = make_double_lane_change(amplitude_deg=amplitude_deg, period=period, t_start=t_start, gap=gap)

    # Act
    delta_before_t_start = delta_fn(0.9 * t_start)
    delta_mid_gap = delta_fn(t_start + period + 0.5 * gap)
    delta_after_maneuver_end = delta_fn(1.1 * (t_start + 2 * period + gap))
    amplitude = np.deg2rad(amplitude_deg)
    peak_delta_first_lane_change = delta_fn(t_start + 0.25 * period)
    peak_delta_second_lane_change = delta_fn(t_start + 1.25 * period + gap)

    # Assert
    assert delta_before_t_start == 0.0
    assert delta_mid_gap == 0.0
    assert delta_after_maneuver_end == 0.0
    assert np.isclose(peak_delta_first_lane_change, amplitude, atol=1e-8)
    assert np.isclose(peak_delta_second_lane_change, -amplitude, atol=1e-8)

def test_maneuver_invalid_parameters():

    #Assert
    with pytest.raises(ValueError):
        make_ramp_step(t_ramp=0.0)
    with pytest.raises(ValueError):
        make_sine_sweep(t_start=0.2, t_end=0.2)
    with pytest.raises(ValueError):
        make_double_lane_change(period=0.0)
    with pytest.raises(ValueError):
        make_double_lane_change(gap=-1.0)
