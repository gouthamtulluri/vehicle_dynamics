import numpy as np
from src.data_generator import load_log_csv
from src.params import VehicleParams
from src.estimator import estimate_parameters, simulate_log, params_from_vector

def print_identifiability_table(
    records: dict[str, dict | None],
    theta_true: np.ndarray,
) -> None:
    param_names = ["C_af", "C_ar", "I_z", "mu"]
    methods = list(records.keys())

    print("\n=== Table 1: Single-Maneuver vs. Joint Identifiability ===")
    print(f"{'Method':<12} {'OK':<6} {'nfev':>5} {'chi2_red':>10} {'max |corr|':>12}")
    print("-" * 50)
    for name in methods:
        rec = records[name]
        if rec is None:
            print(f"{name:<12} {'FAIL':<6} {'-':>5} {'-':>10} {'-':>12}")
        else:
            ok = "True" if rec["success"] else "False"
            print(
                f"{name:<12} {ok:<6} {rec['nfev']:>5d} "
                f"{rec['reduced_chi2']:>10.3f} {rec['max_off_diag_corr']:>12.3f}"
            )

    col_w = 29
    print()
    header = f"{'Param':<6} {'True':>10} " + " ".join(f"{m:>{col_w}}" for m in methods)
    print(header)
    print("-" * len(header))
    for i, pname in enumerate(param_names):
        fmt_val = ".3f" if pname == "mu" else ".1f"
        row = f"{pname:<6} {theta_true[i]:>10{fmt_val}} "
        cells = []
        for m in methods:
            rec = records[m]
            if rec is None:
                cells.append(f"{'unidentifiable':>{col_w}}")
            else:
                cell = (
                    f"{rec['theta_hat'][i]:{fmt_val}} "
                    f"({rec['per_err'][i]:+.2f}%, +/-{rec['rel_uncer'][i]:.2f}%)"
                )
                cells.append(f"{cell:>{col_w}}")
        print(row + " ".join(cells))


def print_holdout_table(holdout_rows: list[tuple[str, str, dict[str, float]]]) -> None:
    print("\n=== Table 2: Out-of-Sample Holdout Validation (Double Lane Change) ===")
    print(f"{'Channel':<20} {'Model':<15} {'RMSE':>10} {'NRMSE (%)':>11} {'VAF (%)':>10} {'WRMS':>10}")
    print("-" * 80)
    for channel, model, m in holdout_rows:
        print(
            f"{channel:<20} {model:<15} {m['RMSE']:>10.5f} "
            f"{m['NRMSE']:>11.2f} {m['VAF']:>10.3f} {m['WRMS']:>10.3f}"
        )

def main():

    #Load datasets
    filepath_ramp = "data/ramp_log.csv"
    ramp_step_log = load_log_csv(filepath_ramp)
    filepath_sine = "data/sine_log.csv"
    sine_sweep_log = load_log_csv(filepath_sine)
    filepath_dlc = "data/dlc_log.csv"
    unseen_dlc_log = load_log_csv(filepath_dlc)

    #Initiate Parameters
    base = VehicleParams()
    tire_model = 'pacejka'
    sigma_r = 0.005
    sigma_ay = 0.1
    theta_true = np.array([base.C_af, base.C_ar, base.I_z, base.mu])
    x0 = theta_true * np.array([0.8, 1.2, 0.85, 1.15])                  #Initial Guess by offseting ground truth 


    def get_metrics(pred, meas, sigma):

        n = len(pred)
        rmse = np.sqrt(np.sum((pred - meas) ** 2) / n)                  #RMSE (physical units)
        nrmse = 100 * rmse / np.max(abs(meas))                          #Peak-normalized NRMSE (%)
        vaf = 100 * (1 - np.var(meas-pred) / np.var(meas))              #VAF — Variance Accounted For (%)
        wrms = np.sqrt(np.sum(((pred - meas)/ sigma) ** 2) / n)         #Whitened Residual RMS (dimensionless)

        metrics = ["RMSE", "NRMSE", "VAF", "WRMS"]
        output_metrics = np.array([rmse, nrmse, vaf, wrms], dtype=float)

        return dict(zip(metrics, output_metrics))

    ramp_record = None

    try:
        est_results_ramp = estimate_parameters(logs= [ramp_step_log],
            initial_guess=x0,
            base_params=base,
            sigma_r=sigma_r,
            sigma_ay=sigma_ay, 
            tire_model=tire_model
            )
        mask = ~np.eye(est_results_ramp.corr.shape[0], est_results_ramp.corr.shape[1], dtype=bool)
        abs_max_ramp = np.abs(est_results_ramp.corr[mask]).max()
    
        ramp_record = {
            "success": est_results_ramp.success,
            "nfev": est_results_ramp.nfev,
            "reduced_chi2": est_results_ramp.reduced_chi2,
            "theta_hat": est_results_ramp.theta,
            "per_err": 100.0 * (est_results_ramp.theta - theta_true) / theta_true,
            "theta_std": est_results_ramp.theta_std,
            "rel_uncer": 100 * est_results_ramp.theta_std / est_results_ramp.theta,
            "max_off_diag_corr": abs_max_ramp
        }  
    except ValueError:
        print("Invalid Inputs Ramp")

    sine_record = None

    try:
        est_results_sine = estimate_parameters(logs= [sine_sweep_log],
            initial_guess=x0,
            base_params=base,
            sigma_r=sigma_r,
            sigma_ay=sigma_ay, 
            tire_model=tire_model
            )
        mask = ~np.eye(est_results_sine.corr.shape[0], est_results_sine.corr.shape[1], dtype=bool)
        abs_max_sine = np.abs(est_results_sine.corr[mask]).max()
        sine_record = {
            "success": est_results_sine.success,
            "nfev": est_results_sine.nfev,
            "reduced_chi2": est_results_sine.reduced_chi2,
            "theta_hat": est_results_sine.theta,
            "per_err": 100.0 * (est_results_sine.theta - theta_true) / theta_true,
            "theta_std": est_results_sine.theta_std,
            "rel_uncer": 100 * est_results_sine.theta_std / est_results_sine.theta,
            "max_off_diag_corr": abs_max_sine
        } 
    except ValueError:
        print("Invalid Inputs Sine")

    joint_record = None

    try:
        est_results_joint = estimate_parameters(logs= [ramp_step_log, sine_sweep_log],
            initial_guess=x0,
            base_params=base,
            sigma_r=sigma_r,
            sigma_ay=sigma_ay, 
            tire_model=tire_model
            )
        mask = ~np.eye(est_results_joint.corr.shape[0], est_results_joint.corr.shape[1], dtype=bool)
        abs_max_joint = np.abs(est_results_joint.corr[mask]).max()
        joint_record = {
            "success": est_results_joint.success,
            "nfev": est_results_joint.nfev,
            "reduced_chi2": est_results_joint.reduced_chi2,
            "theta_hat": est_results_joint.theta,
            "per_err": 100.0 * (est_results_joint.theta - theta_true) / theta_true,
            "theta_std": est_results_joint.theta_std,
            "rel_uncer": 100 * est_results_joint.theta_std / est_results_joint.theta,
            "max_off_diag_corr": abs_max_joint
        } 

    except ValueError:
        print("Invalid Inputs Joint")

    #DLC replay

    if est_results_joint is not None:

        uncalib_params = params_from_vector(theta=x0, base_params=base)
        calib_params_joint = est_results_joint.params
        dlc_sim_baseline_r, dlc_sim_baseline_ay = simulate_log(log=unseen_dlc_log, params=uncalib_params, tire_model=tire_model)
        dlc_sim_identified_r, dlc_sim_identified_ay = simulate_log(log=unseen_dlc_log, params=calib_params_joint, tire_model=tire_model)

        metrics_dlc_baseline_r = get_metrics(pred=dlc_sim_baseline_r, meas=unseen_dlc_log["Measured_Yawrate[rad/s]"], sigma=sigma_r)
        metrics_dlc_baseline_ay = get_metrics(pred=dlc_sim_baseline_ay, meas=unseen_dlc_log["Measured_LatAcc[m/s^2]"], sigma=sigma_ay)
        metrics_dlc_identified_r = get_metrics(pred=dlc_sim_identified_r, meas=unseen_dlc_log["Measured_Yawrate[rad/s]"], sigma=sigma_r)
        metrics_dlc_identified_ay = get_metrics(pred=dlc_sim_identified_ay, meas=unseen_dlc_log["Measured_LatAcc[m/s^2]"], sigma=sigma_ay)

    print_identifiability_table(
        {"Ramp Only": ramp_record, "Sine Only": sine_record, "Joint": joint_record},
        theta_true,
    )
    print_holdout_table([
        ("Yaw Rate r [rad/s]", "Initial Guess", metrics_dlc_baseline_r),
        ("Yaw Rate r [rad/s]", "Joint Fit", metrics_dlc_identified_r),
        ("Lat Acc ay [m/s^2]", "Initial Guess", metrics_dlc_baseline_ay),
        ("Lat Acc ay [m/s^2]", "Joint Fit", metrics_dlc_identified_ay),
    ])
 

if __name__ == "__main__":
    main()