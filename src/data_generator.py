import csv
from pathlib import Path
import numpy as np
from src.vehicle_model import simulate, lateral_acceleration

LOG_COLUMNS = [
                "Time[s]",
                "Steering_Input[rad]",
                "Speed[m/s]",
                "Measured_Yawrate[rad/s]",
                "Measured_LatAcc[m/s^2]"
                ]

def generate_maneuver_data(delta_fn, v_x, params, t_end, dt=0.01, tire_model='pacejka', sigma_r=0.005, sigma_ay=0.1, seed=42):
    initial_state= np.zeros(5)
    if (sigma_r < 0 or sigma_ay < 0):
        raise ValueError("Standard Deviation can't be negative")  

    t, states_true = simulate(initial_state=initial_state, delta_fn=delta_fn, v_x=v_x, params=params, t_end=t_end, dt=dt, tire_model=tire_model)
    a_y_true = lateral_acceleration(t, states_true, delta_fn=delta_fn, v_x=v_x, params=params, tire_model=tire_model)

    time_size = len(t)
    rng = np.random.default_rng(seed=seed)
    r_noise = rng.normal(0.0, scale=sigma_r, size=time_size)
    a_y_noise = rng.normal(0.0, scale=sigma_ay, size=time_size)
    r_true = states_true[:,1].copy()
    steering_input = np.array([delta_fn(ti) for ti in t])
    r_meas = r_true + r_noise
   
    a_y_meas = a_y_true + a_y_noise

    output_dict = {
        "Time[s]" : t,
        "Steering_Input[rad]" : steering_input,
        "Speed[m/s]" : np.full_like(t, v_x),
        "Measured_Yawrate[rad/s]" : r_meas,
        "Measured_LatAcc[m/s^2]" : a_y_meas,
        "True_yawrate" : r_true,
        "True_latacc" : a_y_true,
        "True_states" : states_true
    }

    return output_dict

def save_log_csv(data, filepath):
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    log_data = [data[col] for col in LOG_COLUMNS]
    with open(path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_COLUMNS)
        writer.writerows(zip(*log_data))

def load_log_csv(path):
    output_data = [[], [], [], [], []]
    with open(path, mode="r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for i in range(len(LOG_COLUMNS)):
                output_data[i].append(float(row[LOG_COLUMNS[i]]))
    output_data_array = np.array(output_data)
    return dict(zip(LOG_COLUMNS, output_data_array))
