# -*- coding: utf-8 -*-
"""
Created on Fri Dec  6 15:01:36 2024

@author: jackt
"""

E1 = 2.3e11   # Young's modulus in fiber direction (Pa)
E2 = 2.3e10    # Young's modulus transverse to fiber direction (Pa)
nu12 = 0.2  # Poisson's ratio
G12 = 9e9    # Shear modulus (Pa)

def get_material_properties():
    return {"E1": E1, "E2": E2, "nu12": nu12, "G12": G12}
