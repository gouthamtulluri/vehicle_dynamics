# Ramp steer test

import numpy as np
from src.vehicle_model import simulate, lateral_acceleration
from src.params import VehicleParams
import matplotlib.pyplot as plt
import os

v_x = 20.0 #[m/s]
t_end = 5 #[s]

#Ramp signal from t = 0.5 to 0.7 s
def delta_ramp_step(t):
    if t < 0.5 and t >= 0:
        return np.deg2rad(0)
    elif t < 0.7 and t>= 0.5:
        return np.deg2rad(7 * (t - 0.5)/0.2)
    else : return np.deg2rad(7)

#Computing the lateral acceleration

initial_state = np.zeros(5)
v_x = 20
t_end = 5
params = VehicleParams()
dt = 0.01

t_lin, states_lin = simulate(initial_state, delta_ramp_step, v_x, params, t_end, dt, tire_model='linear')
t_pac, states_pac = simulate(initial_state, delta_ramp_step, v_x, params, t_end, dt, tire_model='pacejka')

a_y_lin = lateral_acceleration(t_lin, states_lin, delta_ramp_step, v_x, params, tire_model='linear')
a_y_pac = lateral_acceleration(t_pac, states_pac, delta_ramp_step, v_x, params, tire_model='pacejka')

#Plots

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))

# Linear Model vs Pacejka Model
#The XY Trajectory

ax1.plot(states_lin[:,3], states_lin[:,4], states_pac[:,3], states_pac[:,4])
ax1.set_aspect("equal", adjustable= "box")
ax1.set_title("XY Trajectory")
ax1.set_xlabel("X [m]")
ax1.set_ylabel("Y [m]")
ax1.legend(['Linear', 'Pacejka'])

#Yaw rate
ax2.plot(t_lin, np.rad2deg(states_lin[:,1]),t_pac, np.rad2deg(states_pac[:,1]))
ax2.set_title("Yaw rate")
ax2.set_xlabel("Time [s]")
ax2.set_ylabel("Yaw Rate [deg/s]")
ax2.legend(['Linear', 'Pacejka'])

#Lateral Acceleration
ax3.plot(t_lin, a_y_lin, label='Linear')
ax3.plot(t_pac, a_y_pac, label='Pacejka')
ax3.axhline(params.mu * params.g, color ='r', linestyle =':', label = r'Grip Limit($\mu g$)')
ax3.set_title("Lateral Acceleration")
ax3.set_xlabel("Time [s]")
ax3.set_ylabel("Lateral Acceleration [m/s2]")
ax3.legend()
plt.tight_layout()

#Saving Plot
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/step_steer_comparison.png", dpi=150, bbox_inches="tight")

plt.show()
 



