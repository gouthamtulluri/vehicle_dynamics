# Python script for checking if model is consistent with physics

import numpy as np
from src.params import VehicleParams
from src.tire_models import linear_tire_force, pacejka_tire_force
from src.integrator import rk4_step
from src.vehicle_model import simulate, bicycle_dynamics

def test_zero_slip_produces_zero_force():
    #Arrange: instantiate your parameters and inputs
    p = VehicleParams()
    alpha = 0.0

    #Act: call the functions under test
    f_lin = linear_tire_force(alpha, p.C_af)
    f_pac = pacejka_tire_force(alpha, p.B_f, p.C, p.D_f, p.E)
    r_lin = linear_tire_force(alpha, p.C_ar)
    r_pac = pacejka_tire_force(alpha, p.B_r, p.C, p.D_r, p.E)

    #Assert: verify the expected physical truth
    assert f_lin == 0.0
    assert f_pac == 0.0
    assert r_lin == 0.0
    assert r_pac == 0.0

def test_pacejka_linear_match_small_angles():

    #Arrange
    p = VehicleParams()
    alpha = 0.001 #[rad]

    #Act
    f_lin = linear_tire_force(alpha, p.C_af)
    f_pac = pacejka_tire_force(alpha, p.B_f, p.C, p.D_f, p.E)
    r_lin = linear_tire_force(alpha, p.C_ar)
    r_pac = pacejka_tire_force(alpha, p.B_r, p.C, p.D_r, p.E)

    #Assert
    assert np.isclose(f_lin, f_pac, rtol=1e-3)
    assert np.isclose(r_lin, r_pac, rtol=1e-3)


def test_pacejka_grip_limit():

    #Arrange
    p = VehicleParams()
    alpha = np.linspace(-0.5, 0.5, 500) #[rad]

    #Act
    f_lin = linear_tire_force(alpha, p.C_af)
    f_pac = pacejka_tire_force(alpha, p.B_f, p.C, p.D_f, p.E)
    r_lin = linear_tire_force(alpha, p.C_ar)
    r_pac = pacejka_tire_force(alpha, p.B_r, p.C, p.D_r, p.E) 

    #Assert
    assert np.max(np.abs(f_pac)) <= p.D_f
    assert np.max(np.abs(r_pac)) <= p.D_r
    assert np.max(np.abs(f_lin)) > p.D_f
    assert np.max(np.abs(r_lin)) > p.D_r

def test_rk4_exponential_decay():

    #Arrange 
    y = 1.0 # Initiate state
    t = 0.0 # Initiate time [s]
    dt = 0.01 # Time step [s]
    n_steps = 100 # Number of steps

    #Act
    def decay(y, t):
        return -y

    for _ in range(n_steps):
        y = rk4_step( decay, y, t, dt)
        t += dt

    #Assert

    assert np.isclose(y, np.exp(-1.0), atol=1e-7)

def test_straight_line_motion():

    #Arrange
    params = VehicleParams()
    delta_fn = lambda t: 0.0
    initial_state = np.zeros(5) #[v_y, r, psi, X, Y]
    v_x = 15 #[m/s]
    t_end = 5 #[s]

    #Act
    t, states = simulate(initial_state, delta_fn, v_x, params, t_end)

    # Assert
    assert np.allclose(states[-1,:3], np.zeros(3), atol=1e-12)
    assert np.isclose(states[-1,3], 75, atol=1e-12)
    assert np.isclose(states[-1, 4], 0, atol=1e-12)

def test_small_steer_linear_vs_pacejka():

    #Arrange
    params = VehicleParams()
    delta_fn = lambda t: np.deg2rad(1)
    initial_state = np.zeros(5) #[v_y, r, psi, X, Y]
    v_x = 15 #[m/s]
    t_end = 3 #[s]

    #Act
    t_linear, states_linear = simulate(initial_state, delta_fn, v_x, params, t_end, tire_model='linear')
    t_pacejka, states_pacejka = simulate(initial_state, delta_fn, v_x, params, t_end, tire_model='pacejka')

    # Assert
    assert np.allclose(states_linear[-1], states_pacejka[-1], rtol=0.05)

def test_aggressive_steer_saturation():

     #Arrange
    params = VehicleParams()
    delta_fn = lambda t: np.deg2rad(7)
    initial_state = np.zeros(5) #[v_y, r, psi, X, Y]
    v_x = 20 #[m/s]
    t_end = 3 #[s]

    #Act
    t_linear, states_linear = simulate(initial_state, delta_fn, v_x, params, t_end, tire_model='linear')
    t_pacejka, states_pacejka = simulate(initial_state, delta_fn, v_x, params, t_end, tire_model='pacejka')
    a_y_pac = (bicycle_dynamics(states_pacejka[-1], delta_fn(t_end), v_x, params, tire_model='pacejka')[0]) + v_x * states_pacejka[int(t_end/0.01),1]
    a_y_lin = (bicycle_dynamics(states_linear[-1], delta_fn(t_end), v_x, params, tire_model='linear')[0]) + v_x * states_linear[int(t_end/0.01),1]

    # Assert
    assert abs(a_y_pac) <= params.mu * params.g
    assert abs(a_y_lin) > params.mu * params.g
