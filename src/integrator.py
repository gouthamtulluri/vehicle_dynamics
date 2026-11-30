# 4th-order Runge-Kutta Integrator

def rk4_step(deriv_fn, state, t, dt):

    k1 = deriv_fn(state, t)
    k2 = deriv_fn(state + dt*k1/2, t + dt/2)
    k3 = deriv_fn(state + dt*k2/2, t + dt/2)
    k4 = deriv_fn(state + dt*k3, t + dt)

    return state + (dt/6) * ( k1 + 2*k2 + 2*k3 + k4)