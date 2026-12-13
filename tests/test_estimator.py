import numpy as np 
from src.estimator import make_steering_interpolator, params_from_vector, simulate_log, compute_residuals, estimate_parameters
from src.params import VehicleParams
from src.maneuvers import make_ramp_step, make_sine_sweep
from src.data_generator import generate_maneuver_data, save_log_csv, load_log_csv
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

def test_simulate_log_zero_noise_recovery(tmp_path):

    #Arrange
    params = VehicleParams()
    v_x = 25
    tire_model = 'pacejka'
    sigma_r = 0.0
    sigma_ay = 0.0

    # Ramp Act
    delta_ramp = make_ramp_step(max_angle_deg=2.5, t_start=0.5, t_ramp=2)
    output_ramp = generate_maneuver_data(delta_fn=delta_ramp, v_x=v_x, params=params, t_end=4, tire_model=tire_model, sigma_r=sigma_r, sigma_ay=sigma_ay)
    filepath_ramp = tmp_path/"subdir"/"test_ramp_log.csv"
    save_log_csv(output_ramp, filepath_ramp)
    ramp_log = load_log_csv(filepath_ramp)
    ramp_r_log = ramp_log["Measured_Yawrate[rad/s]"]
    ramp_ay_log = ramp_log["Measured_LatAcc[m/s^2]"]
    ramp_r_pred, ramp_ay_pred = simulate_log(ramp_log, params, tire_model)

    # Sinesweep Act
    delta_sine = make_sine_sweep(amplitude_deg=1.5, f_start=0.2, f_end=2.5, t_end=10.0, t_start=0.5)
    output_sine = generate_maneuver_data(delta_fn=delta_sine, v_x=v_x, params=params, t_end=12, tire_model=tire_model, sigma_r=sigma_r, sigma_ay=sigma_ay)
    filepath_sine = tmp_path/"subdir"/"test_sine_log.csv"
    save_log_csv(output_sine, filepath_sine)
    sine_log = load_log_csv(filepath_sine)
    sine_r_log = sine_log["Measured_Yawrate[rad/s]"]
    sine_ay_log = sine_log["Measured_LatAcc[m/s^2]"]
    sine_r_pred, sine_ay_pred = simulate_log(sine_log, params, tire_model)
    rel_err_r = np.max(np.abs(sine_r_pred - sine_r_log)) / np.max(np.abs(sine_r_log))
    rel_err_ay = np.max(np.abs(sine_ay_pred - sine_ay_log)) / np.max(np.abs(sine_ay_log))

    #Assert

    assert np.allclose(ramp_r_pred, ramp_r_log, atol=1e-8)
    assert np.allclose(ramp_ay_pred, ramp_ay_log, atol=1e-8)
    assert rel_err_r < 5e-3
    assert rel_err_ay < 5e-3


def test_simulate_log_invalid_inputs():

    #Arrange

    params = VehicleParams()
    tire_model = 'pacejka'

    #Act

    log_miss = {
        "Time[s]": np.array([0.0, 0.01, 0.02]),
        "Steering_Input[rad]": np.array([0.0, 0.01, 0.02]),
    }

    log_dt_irregular = {
        "Time[s]": np.array([0.0, 0.01, 0.03]),
        "Steering_Input[rad]": np.array([0.0, 0.01, 0.02]),
        "Speed[m/s]": np.array([15.0, 15.0, 15.0]),
    }

    log_speed_irregular = {
        "Time[s]": np.array([0.0, 0.01, 0.02]),
        "Steering_Input[rad]": np.array([0.0, 0.01, 0.02]),
        "Speed[m/s]": np.array([15.0, 10.0, 15.0]),
    }

    log_speed_negative = {
        "Time[s]": np.array([0.0, 0.01, 0.02]),
        "Steering_Input[rad]": np.array([0.0, 0.01, 0.02]),
        "Speed[m/s]": np.array([-15.0, -15.0, -15.0]),
    }
    log_speed_zero = {
        "Time[s]": np.array([0.0, 0.01, 0.02]),
        "Steering_Input[rad]": np.array([0.0, 0.01, 0.02]),
        "Speed[m/s]": np.array([0.0, 0.0, 0.0]),
    }

    #Assert

    with pytest.raises(ValueError):
        simulate_log(log_miss, params, tire_model)
    with pytest.raises(ValueError):
        simulate_log(log_dt_irregular, params, tire_model)
    with pytest.raises(ValueError):
        simulate_log(log_speed_irregular, params, tire_model)
    with pytest.raises(ValueError):
        simulate_log(log_speed_negative, params, tire_model)
    with pytest.raises(ValueError):
        simulate_log(log_speed_zero, params, tire_model)

def test_compute_residuals_shape_zero_noise_and_whitening(tmp_path):
    #Arrange
    params = VehicleParams()
    v_x = 25
    tire_model = 'pacejka'
    sigma_r = 0.005
    sigma_ay = 0.1

    theta_true = np.array([params.C_af, params.C_ar, params.I_z, params.mu])
    theta_pertubed = 1.1 * theta_true

    # Ramp Act
    delta_ramp = make_ramp_step(max_angle_deg=2.5, t_start=0.5, t_ramp=2)
    output_ramp = generate_maneuver_data(delta_fn=delta_ramp, v_x=v_x, params=params, t_end=4, tire_model=tire_model, sigma_r=0.0, sigma_ay=0.0)
    filepath_ramp = tmp_path/"subdir"/"test_ramp_log.csv"
    save_log_csv(output_ramp, filepath_ramp)
    ramp_log = load_log_csv(filepath_ramp)
    ramp_time = ramp_log["Time[s]"]

    # Sinesweep Act
    delta_sine = make_sine_sweep(amplitude_deg=1.5, f_start=0.2, f_end=2.5, t_end=10.0, t_start=0.5)
    output_sine = generate_maneuver_data(delta_fn=delta_sine, v_x=v_x, params=params, t_end=12, tire_model=tire_model, sigma_r=0.0, sigma_ay=0.0)
    filepath_sine = tmp_path/"subdir"/"test_sine_log.csv"
    save_log_csv(output_sine, filepath_sine)
    sine_log = load_log_csv(filepath_sine)
    sine_time = sine_log["Time[s]"]
    
    logs = [ramp_log, sine_log]

    residuals = compute_residuals(theta_true, logs, params, sigma_r, sigma_ay, tire_model)
    residuals_theta_pertubed = compute_residuals(theta_pertubed, logs, params, sigma_r, sigma_ay, tire_model)
    residuals_sigma_pertubed = compute_residuals(theta_pertubed, logs, params, 2 * sigma_r, 2* sigma_ay, tire_model)

    #Assert

    assert residuals.ndim == 1
    assert len(residuals) == 2 * (len(ramp_time) + len(sine_time))
    assert np.allclose(residuals_sigma_pertubed, 0.5 * residuals_theta_pertubed, rtol=1e-12)
    assert np.max(np.abs(residuals)) < 0.1
    assert np.max(np.abs(residuals_theta_pertubed)) > 1.0

def test_compute_residuals_invalid_inputs():

    #Arrange
    params = VehicleParams()
    tire_model = 'pacejka'
    sigma_r = 0.005
    sigma_ay = 0.01
    theta_true = np.array([params.C_af, params.C_ar, params.I_z, params.mu])

    logs = [{
        "Time[s]": np.array([0.0, 0.01, 0.02]),
        "Steering_Input[rad]": np.array([0.0, 0.01, 0.02]),
        "Speed[m/s]": np.array([10.0, 10.0, 10.0]),
        "Measured_Yawrate[rad/s]": np.array([0.0, 0.01, 0.02]),
        "Measured_LatAcc[m/s^2]": np.array([0.0, 0.1, 0.2])

    }, {
        "Time[s]": np.array([0.0, 0.01, 0.02]),
        "Steering_Input[rad]": np.array([0.0, 0.01, 0.02]),
        "Speed[m/s]": np.array([10.0, 10.0, 10.0]),
        "Measured_Yawrate[rad/s]": np.array([0.0, 0.01, 0.02]),
        "Measured_LatAcc[m/s^2]": np.array([0.0, 0.1, 0.2])
    }]

    #Act 
    logs_empty = []

    sigma_r_neg = -0.005
    sigma_ay_nan = np.nan
    logs_miss = [{
        "Time[s]": np.array([0.0, 0.01, 0.02]),
        "Steering_Input[rad]": np.array([0.0, 0.01, 0.02]),
    }, {
        "Time[s]": np.array([0.0, 0.01, 0.02]),
        "Steering_Input[rad]": np.array([0.0, 0.01, 0.02]),
    }] 

    #Assert
    with pytest.raises(ValueError):
        compute_residuals(theta_true, logs_empty, params, sigma_r, sigma_ay, tire_model)
    with pytest.raises(ValueError):
        compute_residuals(theta_true, logs, params, sigma_r_neg, sigma_ay, tire_model)
    with pytest.raises(ValueError):
        compute_residuals(theta_true, logs, params, sigma_r, sigma_ay_nan, tire_model)
    with pytest.raises(ValueError):
        compute_residuals(theta_true, logs_miss, params, sigma_r, sigma_ay, tire_model)

def test_estimate_parameters_recovers_perturbed_guess(tmp_path):

    #Arrange
    base = VehicleParams()
    theta_true = np.array([base.C_af, base.C_ar, base.I_z, base.mu])
    v_x = 25
    tire_model = 'pacejka'
    sigma_r = 0.005
    sigma_ay = 0.1

    delta_ramp = make_ramp_step(max_angle_deg=2.5, t_start=0.5, t_ramp=2)
    output_ramp = generate_maneuver_data(delta_fn=delta_ramp, v_x=v_x, params=base, t_end=4, tire_model=tire_model, sigma_r=sigma_r, sigma_ay=sigma_ay, seed=42)
    filepath_ramp = tmp_path/"subdir"/"test_ramp_log.csv"
    save_log_csv(output_ramp, filepath_ramp)
    ramp_log = load_log_csv(filepath_ramp)

    delta_sine = make_sine_sweep(amplitude_deg=1.5, f_start=0.2, f_end=2.5, t_end=10.0, t_start=0.5)
    output_sine = generate_maneuver_data(delta_fn=delta_sine, v_x=v_x, params=base, t_end=12, tire_model=tire_model, sigma_r=sigma_r, sigma_ay=sigma_ay, seed=43)
    filepath_sine = tmp_path/"subdir"/"test_sine_log.csv"
    save_log_csv(output_sine, filepath_sine)
    sine_log = load_log_csv(filepath_sine)

    x0 = np.array([0.8, 1.2, 0.85, 1.15]) * theta_true #Initial Guess by offseting ground truth 

    #Act
    est_result = estimate_parameters(
        logs = [ramp_log, sine_log],
        initial_guess = x0,
        base_params = base,
        sigma_r = sigma_r,
        sigma_ay = sigma_ay,
        tire_model = tire_model,
    )

    abs_err = abs(est_result.theta - theta_true)
    pct_err = 100.0 * (est_result.theta - theta_true) / theta_true
    est_params = est_result.params
    est_theta = np.array(est_result.theta)
    est_params_changed = np.array([est_params.C_af, est_params.C_ar, est_params.I_z, est_params.mu], dtype=float)
    base_unchanged = np.array([base.m, base.l_f, base.l_r, base.C, base.E])
    est_params_unchanged = np.array([est_params.m, est_params.l_f, est_params.l_r, est_params.C, est_params.E])

    #Assert 
    assert (est_result.success and est_result.nfev > 0 and est_result.cost >=0 and np.isfinite(est_result.cost))
    assert np.all(np.abs(pct_err) < 2)
    assert np.all(abs_err < 4 * est_result.theta_std)
    assert np.allclose(est_params_changed, est_theta, rtol=1e-12)
    assert np.array_equal(est_params_unchanged, base_unchanged)
    assert np.isfinite(est_result.reduced_chi2)
    assert (est_result.reduced_chi2 > 0.7 and est_result.reduced_chi2 < 1.3)
    assert len(est_result.theta_std) ==4 and np.all(np.isfinite(est_result.theta_std)) and np.all(est_result.theta_std >0)
    assert est_result.cov.shape == (4,4) and np.all(np.isfinite(est_result.cov))
    assert np.allclose(est_result.cov, est_result.cov.T)
    assert np.allclose(np.diag(est_result.cov), est_result.theta_std ** 2, rtol=1e-12)
    assert est_result.corr.shape == (4,4) and np.all(np.isfinite(est_result.corr))
    assert np.allclose(est_result.corr, est_result.corr.T)
    assert np.all((est_result.corr >= -1.0) & (est_result.corr <= 1.0))
    assert np.allclose(np.diag(est_result.corr), 1.0, atol=1e-12)

def test_estimate_parameters_invalid_bounds_and_guess():

    #Arrange
    logs = [{
            "Time[s]": np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05]),
            "Steering_Input[rad]": np.array([0.0, 0.000218166156499291, 0.000436332312998583, 0.000654498469497874, 0.000872664625997166, 0.00109083078249646]),
            "Speed[m/s]": np.array([25.0, 25.0, 25.0, 25.0, 25.0, 25.0]),
            "Measured_Yawrate[rad/s]": np.array([0.00144559699344992, 0.00319484168647097, -0.0071342242454615, -0.00126189595523432, -0.00176165951077604, -0.00228442715908074]),
            "Measured_LatAcc[m/s^2]": np.array([0.0348775894046295, 0.205740089957764, 0.228684060259704, 0.0380548384289144, 0.0571199383089035, 0.158627331188629])
        }, {
            "Time[s]": np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05]),
            "Steering_Input[rad]": np.array([0.0, 0.000218166156499291, 0.000436332312998583, 0.000654498469497874, 0.000872664625997166, 0.00109083078249646]),
            "Speed[m/s]": np.array([25.0, 25.0, 25.0, 25.0, 25.0, 25.0]),
            "Measured_Yawrate[rad/s]": np.array([0.00144559699344992, 0.00319484168647097, -0.0071342242454615, -0.00126189595523432, -0.00176165951077604, -0.00228442715908074]),
            "Measured_LatAcc[m/s^2]": np.array([0.0348775894046295, 0.205740089957764, 0.228684060259704, 0.0380548384289144, 0.0571199383089035, 0.158627331188629])
        }]
    
    base = VehicleParams()
    theta_true = np.array([base.C_af, base.C_ar, base.I_z, base.mu])
    tire_model = 'pacejka'
    sigma_r = 0.005
    sigma_ay = 0.1

    x0 = np.array([0.8, 1.2, 0.85, 1.15]) * theta_true #Initial Guess by offseting ground truth

    #Act
    x0_w_len = np.array(x0[:3])
    x0_2d = np.array([x0,x0])
    x0_0 = np.array(np.append(x0[:3], 0.0))
    x0_neg = np.array(np.append(x0[:3], -0.70))
    x0_nan = np.array(np.append(x0[:3], np.nan))

    bounds_single = (np.array([1.0e4, 1.0e4, 500.0, 0.2], dtype=float),)
    lower = np.array([1.0e4, 1.0e4, 500.0, 0.2], dtype=float)
    upper = np.array([3.0e5, 3.0e5, 1.0e4, 1.5], dtype=float)
    lower_w = np.array([1.0e4, 1.0e4, 500.0], dtype=float)
    upper_nan = np.array([3.0e5, 3.0e5, 1.0e4, np.nan], dtype=float)
    lower_eq_upper = np.array([3.0e5, 1.0e4, 500.0, 0.2], dtype=float)
    lower_neg = np.array([-4.0e5, 1.0e4, 500.0, 0.2], dtype=float)

    x0_out_of_lower = np.array(np.append(x0[:3], 0.1))
    x0_out_of_upper = np.array(np.append(x0[:3], 1.8))

    #Assert
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0_w_len, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model)
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0_2d, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model)
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0_0, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model)
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0_neg, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model)
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0_nan, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model)
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model, bounds=bounds_single)
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model, bounds=(lower_w, upper))
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model, bounds=(lower, upper_nan))
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model, bounds=(lower_eq_upper,upper))
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model, bounds=(lower_neg, upper))
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0_out_of_lower, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model, bounds=(lower,upper))
    with pytest.raises(ValueError):
        estimate_parameters(logs=logs, initial_guess=x0_out_of_upper, base_params=base, sigma_r=sigma_r, sigma_ay=sigma_ay, tire_model=tire_model, bounds=(lower,upper))
















    


