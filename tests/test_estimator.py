import numpy as np 
from src.estimator import make_steering_interpolator, params_from_vector
from src.params import VehicleParams
import pytest

def test_interpolator_values_and_immutability():

    #Arrange
    time = np.array([0.0, 1.0, 2.0, 3.0])
    delta = np.array([0.0, 0.2, 0.4, 0.6])
    delta_start = delta[0]
    delta_end = delta[-1]
    time_start = time[0]
    time_end = time[-1]
    time_knot = 0.5 * (time[0] + time[1]) 
    delta_knot = 0.5 * (delta[0] + delta[1])
    
    #Act
    interpolator_fn = make_steering_interpolator(time, delta)
    time[:] = -1.0
    delta[:] = 0.9

    #Assert
    assert np.isclose(interpolator_fn(time_start), delta_start, atol=1e-8)                      #Start Values
    assert np.isclose(interpolator_fn(time_end), delta_end, atol=1e-8)                          #End Values
    assert np.isclose(interpolator_fn(time_knot), delta_knot, atol=1e-8)                        #Knot Values
    assert np.isclose(interpolator_fn(time_start - 1e-12), delta_start, atol=1e-8)              #Start Tolerance
    assert np.isclose(interpolator_fn(time_end + 1e-12), delta_end, atol=1e-8)                  #End Tolerance

def test_interpolator_invalid_inputs_and_bounds():

    #Arrange & Act
    time = np.array([0.0, 1.0, 2.0, 3.0])
    delta = np.array([0.0, 0.2, 0.4, 0.6])
    time_2d = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]])
    delta_2d = np.array([[0.0, 0.2, 0.4, 0.6], [0.0, 0.2, 0.4, 0.6]])
    time_len_3 = np.array([0.0, 1.0, 2.0])
    delta_len_4 = np.array([0.0, 0.2, 0.4, 0.6])
    time_len_1 = np.array([0.0])
    delta_len_1 = np.array([0.0])
    time_nan = np.array([0.0, 1.0, 2.0, np.nan])
    delta_nan = np.array([0.0, 0.2, 0.4, np.nan])
    time_non_inc = np.array([0.0, 1.0, 3.0, 2.0])
    interpolator_fn = make_steering_interpolator(time, delta)
    time_out_min = time[0] - 0.1
    time_out_max = time[-1] + 0.1

    #Act & Assert
    with pytest.raises(ValueError):
        make_steering_interpolator(time_2d, delta_2d)                           #Mismatched Dimensions
    with pytest.raises(ValueError):
        make_steering_interpolator(time_len_3, delta_len_4)                     #Mismatched Lengths
    with pytest.raises(ValueError):
        make_steering_interpolator(time_len_1, delta_len_1)                     #One sample array
    with pytest.raises(ValueError):
        make_steering_interpolator(time_nan, delta)                             #NaN Error
    with pytest.raises(ValueError):
        make_steering_interpolator(time, delta_nan)                             #NaN Error
    with pytest.raises(ValueError):
        make_steering_interpolator(time_non_inc, delta)                         #Non-Increasing time
    with pytest.raises(ValueError):
        interpolator_fn(np.nan)                                                 #NaN error
    with pytest.raises(ValueError):
        interpolator_fn(time_out_min)                                           #Out of Bounds
    with pytest.raises(ValueError):
        interpolator_fn(time_out_max)                                           #Out of Bounds

def test_params_from_vector_roundtrip():

    #Arrange
    theta_new = np.array([1000.0, 1100.0, 2000.0, 0.75])
    c_af_n, c_ar_n, i_z_n, mu_n = (float(v) for v in theta_new)
    params = VehicleParams()
    base_params = VehicleParams()
 
    #Act
    new_params = params_from_vector(theta_new, base_params)

    #Assert
    assert np.isclose(c_af_n, new_params.C_af, rtol=1e-12)
    assert np.isclose(c_ar_n, new_params.C_ar, rtol=1e-12)
    assert np.isclose(i_z_n, new_params.I_z, rtol=1e-12)
    assert np.isclose(mu_n, new_params.mu, rtol=1e-12)

    assert new_params.m == base_params.m
    assert new_params.l_f == base_params.l_f
    assert new_params.l_r == base_params.l_r
    assert new_params.C == base_params.C
    assert new_params.E == base_params.E

    assert base_params == params

def test_params_from_vector_invalid_raises():

    #Arrange
    base_params = VehicleParams()
    theta_len_w = np.array([1000.0, 1100.0, 2000.0])
    theta_2d = np.array([[1000.0, 1100.0],[ 2000.0, 0.75]])
    theta_o = 5.0
    theta_neg = np.array([1000.0, -1100.0, 2000.0, 0.75])
    theta_zero = np.array([1000.0, 0.0, 2000.0, 0.75])
    theta_nan = np.array([1000.0, np.nan, 2000.0, 0.75])
    theta_inf = np.array([1000.0, np.inf, 2000.0, 0.75])

    #Act & Assert
    with pytest.raises(ValueError):
        params_from_vector(theta_2d, base_params)                                            #Mismatched Dimensions
    with pytest.raises(ValueError):
        params_from_vector(theta_len_w, base_params)                                         #Mismatched Lengths
    with pytest.raises(ValueError):
        params_from_vector(theta_o, base_params)                                             #0D Scalar
    with pytest.raises(ValueError):
        params_from_vector(theta_zero, base_params)                                          #Zero Error
    with pytest.raises(ValueError):
        params_from_vector(theta_neg, base_params)                                           #Negative Error
    with pytest.raises(ValueError):
        params_from_vector(theta_nan, base_params)                                           #NaN Error
    with pytest.raises(ValueError):
        params_from_vector(theta_inf, base_params)                                           #Inf Error
