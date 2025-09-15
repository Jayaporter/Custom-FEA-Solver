# -*- coding: utf-8 -*-
"""
Created on Wed Dec  4 14:27:35 2024

@author: heath
"""

import numpy as np

def D_Matrix_Orthotropic(E1, E2, nu12, G12):
    """
    Computes the stiffness matrix D for an orthotropic material under plane stress.

    Inputs:
    E1, E2   : Young's moduli in principal directions
    nu12     : Poisson's ratio (in direction 1-2)
    G12      : Shear modulus

    Output:
    D        : Stiffness matrix (3x3)
    """
    nu21 = nu12 * E2 / E1           # Reciprocal Poisson's ratio
    coeff = 1 / (1 - nu12 * nu21)   # Denominator for plane stress

    D = coeff * np.array([
        [E1, nu21 * E2, 0],
        [nu12 * E1, E2, 0],
        [0, 0, G12 * (1 - nu12 * nu21)]
    ])
    return D
