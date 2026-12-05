import numpy as np
from src.params import VehicleParams
from src.maneuvers import make_ramp_step, make_sine_sweep, make_double_lane_change
from src.data_generator import generate_maneuver_data, save_log_csv

def print_summary(name, output, filepath):
    peak_delta = np.max(np.abs(np.rad2deg(output["Steering_Input[rad]"])))
    peak_r = np.max(np.abs(output["True_yawrate"]))
    peak_ay = np.max(np.abs(output["True_latacc"]))
    print(f"{name} -> {filepath}")
    print(f"  Samples: {len(output['Time[s]'])} | Peak |delta|: {peak_delta:.2f} deg | Peak |r|: {peak_r:.3f} rad/s | Peak |ay|: {peak_ay:.2f} m/s^2")

def main():

    #Initiate Parameters
    params = VehicleParams()
    v_x = 25
    tire_model = 'pacejka'
    sigma_r = 0.005
    sigma_ay = 0.1

    # Ramp dataset

    delta_ramp = make_ramp_step(max_angle_deg=2.5, t_start=0.5, t_ramp=2)
    output_ramp = generate_maneuver_data(delta_fn=delta_ramp, v_x=v_x, params=params, t_end=4, tire_model=tire_model, sigma_r=sigma_r, sigma_ay=sigma_ay, seed = 42)
    filepath_ramp = "data/ramp_log.csv"
    save_log_csv(output_ramp, filepath_ramp)
    print_summary(name="Ramp Steer", output=output_ramp, filepath=filepath_ramp)

    # Sinesweep dataset

    delta_sine = make_sine_sweep(amplitude_deg=1.5, f_start=0.2, f_end=2.5, t_end=10.0, t_start=0.5)
    output_sine = generate_maneuver_data(delta_fn=delta_sine, v_x=v_x, params=params, t_end=12, tire_model=tire_model, sigma_r=sigma_r, sigma_ay=sigma_ay, seed = 43)
    filepath_sine = "data/sine_log.csv"
    save_log_csv(output_sine, filepath_sine)
    print_summary(name="Sine Sweep", output=output_sine, filepath=filepath_sine)

    # Double Lane Change dataset

    delta_dlc = make_double_lane_change(amplitude_deg=1.5, period=2.0, t_start=1.0, gap=1.0)
    output_dlc = generate_maneuver_data(delta_fn=delta_dlc, v_x=v_x, params=params, t_end=8, tire_model=tire_model, sigma_r=sigma_r, sigma_ay=sigma_ay, seed = 44)
    filepath_dlc = "data/dlc_log.csv"
    save_log_csv(output_dlc, filepath_dlc)
    print_summary(name="Double Lane Change", output=output_dlc, filepath=filepath_dlc)

if __name__ == "__main__":
    main()