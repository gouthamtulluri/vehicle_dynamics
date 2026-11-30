# Python script for checking if model is consistent with physics

import numpy as np
from src.params import VehicleParams
from src.tire_models import linear_tire_force, pacejka_tire_force
from src.integrator import rk4_step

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

        
