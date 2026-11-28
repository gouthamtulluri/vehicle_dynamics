import matplotlib.pyplot as plt
import numpy as np

from src.params import VehicleParams
from src.tire_models import linear_tire_force, pacejka_tire_force

p = VehicleParams()
alpha_deg = np.linspace(-15, 15, 300)
alpha = np.deg2rad(alpha_deg)
f_lin = linear_tire_force(alpha, p.C_af)
r_lin = linear_tire_force(alpha, p.C_ar)
f_pac = pacejka_tire_force(alpha, p.B_f, p.C, p.D_f, p.E)
r_pac = pacejka_tire_force(alpha, p.B_r, p.C, p.D_r, p.E)

#plots

fig, (ax1, ax2) = plt.subplots(1, 2, sharey = True)
ax1.plot(alpha_deg, f_pac, 'r', alpha_deg, f_lin, 'b')
ax1.axhline(p.D_f, linestyle='--')
ax1.set_title("Front Axle")
ax1.set_xlabel('Slip Angle [deg]')
ax1.set_ylabel('Lateral Force [N]')
ax1.legend(['f_pac','f_lin'])
ax2.plot(alpha_deg, r_pac, 'r', alpha_deg, r_lin, 'b')
ax2.axhline(p.D_r, linestyle='--')
ax2.set_title("Rear Axle")
ax2.set_xlabel('Slip Angle [deg]')
ax2.set_ylabel('Lateral Force [N]')
ax2.legend(['r_pac','r_lin'])
plt.tight_layout()
plt.show()