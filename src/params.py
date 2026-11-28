#imports
from dataclasses import dataclass

#Define the vehicle parameter class
@dataclass(frozen=True)
class VehicleParams:
    m: float = 1500.0 #mass
    I_z: float = 2500.0 #MOIz
    l_f: float = 1.2 #COG_to_Frontaxle 
    l_r: float = 1.6 #OG_to_Rearaxle
    g: float = 9.81 #gravity
    mu: float = 0.85 #COF_tire
    B_f: float = 8.0 #Pacejka_front_stiffness_factor
    B_r: float = 9.0 #Pacejka_rear_stiffness_factor
    c: float = 1.3 #Pacejka_constants
    e: float = 0.0 #Pacejka_constants

    #Derived properties

    #front_axle_load        
    @property
    def F_zf(self):
        return self.m * self.g * self.l_r / (self.l_r + self.l_f)
    
    #rear_axle_load
    @property
    def F_zr(self):
        return self.m * self.g * self.l_f / (self.l_r + self.l_f)

    #constants    
    @property
    def D_f(self):
        return self.mu * self.F_zf

    @property
    def D_r(self):
        return self.mu * self.F_zr

    #Simplified Cornering stiffnesses
    @property
    def C_af(self):
        return self.B_f * self.c * self.D_f

    @property
    def C_ar(self):
        return self.B_r * self.c * self.D_r