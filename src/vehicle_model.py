import numpy as np
from src.integrator import rk4_step
from src.tire_models import pacejka_tire_force, linear_tire_force

#All angles are in rad

#Vehicle model for dynamics

def bicycle_dynamics(state, delta, v_x, params, tire_model='pacejka'):
    v_y, r, psi, X, Y = state
    if v_x <= 0:
        raise ValueError("v_x can't be non-positive")

    #Slip angles [rad]
    alpha_f = delta - np.arctan2(v_y + params.l_f * r, v_x)
    alpha_r = -np.arctan2(v_y - params.l_r * r, v_x)

    #Lateral_forces            

    if tire_model == 'pacejka':
        #Lateral forces [N]
        f_yf = pacejka_tire_force(alpha_f, params.B_f, params.C, params.D_f, params.E)
        f_yr = pacejka_tire_force(alpha_r, params.B_r, params.C, params.D_r, params.E)

    elif tire_model == 'linear':
        #Lateral forces [N]
        f_yf = linear_tire_force(alpha_f, params.C_af)
        f_yr = linear_tire_force(alpha_r, params.C_ar)

    else: 
        raise ValueError(f"Invalid Model:{tire_model!r}, only available models are 'linear' or 'pacejka' ")

    #state_derivates

    dv_y = (f_yf * np.cos(delta)+ f_yr)/params.m - v_x * r
    dr = ((f_yf * np.cos(delta) * params.l_f) - params.l_r * f_yr) / (params.I_z)
    dpsi = r
    dX = v_x * np.cos(psi) - v_y * np.sin(psi)
    dY = v_x * np.sin(psi) + v_y * np.cos(psi)

    return np.array([dv_y, dr, dpsi, dX, dY], dtype=float)

#Simulate the model

def simulate(initial_state, delta_fn, v_x, params, t_end, dt=0.01, tire_model='pacejka'):

    n_steps = int(round(t_end/dt)) #Number of steps
    t = np.arange(n_steps + 1) * dt
    states = np.zeros((n_steps + 1, 5))
    states[0] = initial_state

    def deriv_fn(s, ti):
        return bicycle_dynamics(s, delta_fn(ti), v_x, params, tire_model)

    for i in range(n_steps):
        states[i + 1] = rk4_step(deriv_fn, states[i], t[i], dt)
    return t, states

def lateral_acceleration(t, states, delta_fn, v_x, params, tire_model='pacejka'):
    l_states = len(states)
    a_y = np.zeros(l_states)
    for i in range(l_states):
        a_y[i] = (bicycle_dynamics(states[i], delta_fn(t[i]), v_x, params, tire_model)[0]) + v_x * states[i,1]
    return a_y
    



    

    

