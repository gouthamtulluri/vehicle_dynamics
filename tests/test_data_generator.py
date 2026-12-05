#Unit Tests for the data generator

import numpy as np
import pytest
from src.data_generator import generate_maneuver_data, LOG_COLUMNS, save_log_csv, load_log_csv
from src.params import VehicleParams
from src.maneuvers import make_ramp_step

def test_no_noise_data_matching():

    #Arrange
    params = VehicleParams()
    delta_fn = make_ramp_step()
    v_x = 15
    t_end = 5
    sigma_r = 0.0
    sigma_ay = 0.0

    #Act
    output_dict = generate_maneuver_data(delta_fn=delta_fn, v_x=v_x, params=params, t_end=t_end, sigma_r=sigma_r, sigma_ay=sigma_ay)
    value_lengths = np.array([len(v) for v in output_dict.values()])

    #Assert
    assert np.allclose(output_dict["Measured_Yawrate[rad/s]"], output_dict["True_yawrate"], atol=1e-8)
    assert np.allclose(output_dict["Measured_LatAcc[m/s^2]"], output_dict["True_latacc"], atol=1e-8)
    assert np.all(value_lengths == len(output_dict["Time[s]"]))

def test_noise_reproducibility():

    #Arrange
    params = VehicleParams()
    delta_fn = make_ramp_step()
    v_x = 15
    t_end = 5
    seed_1 = 42
    seed_2 = 43

    #Act
    output_dict_same1 = generate_maneuver_data(delta_fn=delta_fn, v_x=v_x, params=params, t_end=t_end, seed = seed_1)
    output_dict_same2 = generate_maneuver_data(delta_fn=delta_fn, v_x=v_x, params=params, t_end=t_end, seed = seed_1)
    output_dict_diff = generate_maneuver_data(delta_fn=delta_fn, v_x=v_x, params=params, t_end=t_end, seed = seed_2)

    #Assert
    assert np.array_equal(output_dict_same1["Measured_Yawrate[rad/s]"], output_dict_same2["Measured_Yawrate[rad/s]"])
    assert np.array_equal(output_dict_same1["Measured_LatAcc[m/s^2]"], output_dict_same2["Measured_LatAcc[m/s^2]"])
    assert not np.allclose(output_dict_same1["Measured_Yawrate[rad/s]"], output_dict_diff["Measured_Yawrate[rad/s]"], atol=1e-8)
    assert not np.allclose(output_dict_same1["Measured_LatAcc[m/s^2]"], output_dict_diff["Measured_LatAcc[m/s^2]"], atol=1e-8)
    assert np.array_equal(output_dict_same1["True_yawrate"], output_dict_diff["True_yawrate"])
    assert np.array_equal(output_dict_same1["True_latacc"], output_dict_diff["True_latacc"])

def test_noise_distribution_sanity_check():

    #Arrange
    params = VehicleParams()
    delta_fn = make_ramp_step()
    v_x = 15
    t_end = 20
    sigma_r = 0.005
    sigma_ay = 0.1

    #Act
    output_dict = generate_maneuver_data(delta_fn=delta_fn, v_x=v_x, params=params, t_end=t_end, sigma_r=sigma_r, sigma_ay=sigma_ay)
    r_residual = output_dict["Measured_Yawrate[rad/s]"] - output_dict["True_yawrate"]
    ay_residual = output_dict["Measured_LatAcc[m/s^2]"] - output_dict["True_latacc"]
    

    #Assert
    assert np.isclose(np.mean(r_residual), 0.0, atol=0.15 * sigma_r)
    assert np.isclose(np.mean(ay_residual), 0.0, atol=0.15 * sigma_ay)
    assert np.isclose(np.std(r_residual), sigma_r, rtol=0.15)
    assert np.isclose(np.std(ay_residual), sigma_ay,rtol=0.15)

def test_csv_roundtrip(tmp_path):

    #Arrange
    params = VehicleParams()
    delta_fn = make_ramp_step()
    v_x = 15
    t_end = 2
    sigma_r = 0.005
    sigma_ay = 0.1
    filepath = tmp_path/"subdir"/"test_log.csv"

    #Act
    output_dict = generate_maneuver_data(delta_fn=delta_fn, v_x=v_x, params=params, t_end=t_end, sigma_r=sigma_r, sigma_ay=sigma_ay)
    save_log_csv(output_dict, filepath)
    loaded_csv = load_log_csv(filepath)

    #Assert
    assert set(loaded_csv.keys()) == set(LOG_COLUMNS)
    for col in LOG_COLUMNS:
        assert np.allclose(loaded_csv[col], output_dict[col])

def test_negative_sigma_raises():

    #Arrange
    params = VehicleParams()
    delta_fn = make_ramp_step()
    v_x = 15
    t_end = 2

    #Act
    sigma_r = -0.001
    sigma_ay = -0.1

    #Assert
    with pytest.raises(ValueError):
        generate_maneuver_data(delta_fn=delta_fn, v_x=v_x, params=params, t_end=t_end, sigma_r=sigma_r)
    with pytest.raises(ValueError):
        generate_maneuver_data(delta_fn=delta_fn, v_x=v_x, params=params, t_end=t_end, sigma_ay=sigma_ay)