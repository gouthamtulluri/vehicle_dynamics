# Importing the parameters

import numpy as np

#Lateral_force_simplified_pacejka
def linear_tire_force(alpha, C_alpha):
    return alpha * C_alpha

def pacejka_tire_force(alpha, B, C, D, E):
    return D * np.sin(C * np.arctan(B * alpha - E * (B * alpha - np.arctan(B * alpha)))) 





