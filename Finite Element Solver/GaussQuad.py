"""
Calculate the Gauss Quadrature points & weights

@author: abhishek
"""

import numpy as np
from numpy import *

def GaussQuad(npts, rule="Gauss") :
    """
    Calculates the Gauss Quadrature points & weights
    
    Inputs  :
    ntps    :  number of quadrature integration points
    
    Outputs :
    point   : vector quadrature points  (npts)
    weit    : vector quadrature weights (npts)
    """
    
    point, weit = None, None
    
    if rule == "Gauss":
        # Gauss Quadrature Rules
        if npts == 2 :
            point, weit = zeros((2,2)), zeros(2)
            
            point[0, :] = 1.0/sqrt(3.0)
            point[1, :] = -point[0]
            
            weit[0] = 1.000000000000000
            weit[1] = weit[0]
        
        
        if npts == 3 :
            point, weit = zeros((3,2)), zeros(3)
            
            point[0, :] = 0.774596669241483
            point[1, :] = 0.000000000000000
            point[2, :] = -point[0]
            
            weit[0] = 0.555555555555556
            weit[1] = 0.888888888888889
            weit[2] = weit[0]
           
           
        if npts == 4 :
            point, weit = zeros((4,2)), zeros(4)
            
            point[0, :] = 0.861136311590453
            point[1, :] = 0.339981043583856
            point[2, :] = -point[1]
            point[3, :] = -point[0]
            
            weit[0] = 0.347854845137454
            weit[1] = 0.652145154862526
            weit[2] = weit[1]
            weit[3] = weit[0]
            
            
        if npts == 5 :
            point, weit = zeros((5,2)), zeros(5)
            
            point[0, :] = 0.0000000000000000
            point[1, :] = 1.0/3.0*sqrt(5.0-2.0*sqrt(10.0/7.0))
            point[2, :] = -point[1]
            point[3, :] = 1.0/3.0*sqrt(5.0+2.0*sqrt(10.0/7.0))
            point[4, :] = -point[3]
            
            weit[0] = 128.0/225.0
            weit[1] = (322.0+13.0*sqrt(70.0))/900.0
            weit[2] = weit[1]
            weit[3] = (322.0-13.0*sqrt(70.0))/900.0
            weit[4] = weit[3]
            
            
        if npts == 6 :
            point, weit = zeros((6,2)), zeros(6)
            
            point[0, :] = 0.2386191861
            point[1, :] = -point[0]
            point[2, :] = 0.6612093865
            point[3, :] = -point[2]
            point[4, :] = 0.9324695142
            point[5, :] = -point[4]
            
            weit[0] = 0.4679139346
            weit[1] = weit[0]
            weit[2] = 0.3607615730
            weit[3] = weit[2]
            weit[4] = 0.1713244924
            weit[5] = weit[4]
        
    elif rule == "Radau":
        # Radau Quadrature Rules
        if npts == 1:
            point, weit = zeros((1,2)), zeros(1)
            point[0, :] = 1 / 3
            weit[0] = 1 / 2
        elif npts == 3:
            point, weit = zeros((3,2)), zeros(3)
            point[0, :] = 1 / 2
            point[1, :] = 1 / 2
            point[2, :] = 0
            weit[0] = 1 / 6
            weit[1] = 1 / 6
            weit[2] = 1 / 6
        elif npts == 7:
            point, weit = zeros((7, 2)), zeros(7)
            
            point[0, :] = [1 / 3, 1 / 3]  # Point 1 (barycentric)
            point[1, :] = [0.0597158717, 0.4701420641]  # Point 2
            point[2, :] = [0.4701420641, 0.0597158717]  # Point 3
            point[3, :] = [0.4701420641, 0.4701420641]  # Point 4
            point[4, :] = [0.1012865073, 0.1012865073]  # Point 5
            point[5, :] = [0.1012865073, 0.7974269853]  # Point 6
            point[6, :] = [0.7974269853, 0.1012865073]  # Point 7
            
            weit[0] = 0.1125
            weit[1] = 0.0661970764
            weit[2] = 0.0661970764
            weit[3] = 0.0661970764
            weit[4] = 0.0629695903
            weit[5] = 0.0629695903
            weit[6] = 0.0629695903
    
        elif npts == 13:
            point, weit = zeros((13, 2)), zeros(13)
            
            point[0, :] = [1 / 3, 1 / 3]  # Point 1 (barycentric)
            point[1, :] = [0.4793080678, 0.2603459661]  # Point 2
            point[2, :] = [0.2603459661, 0.4793080678]  # Point 3
            point[3, :] = [0.2603459661, 0.2603459661]  # Point 4
            point[4, :] = [0.8697397941, 0.0651301029]  # Point 5
            point[5, :] = [0.0651301029, 0.8697397941]  # Point 6
            point[6, :] = [0.0651301029, 0.0651301029]  # Point 7
            point[7, :] = [0.0486903154, 0.3128654960]  # Point 8
            point[8, :] = [0.0486903154, 0.6384441886]  # Point 9
            point[9, :] = [0.3128654960, 0.0486903154]  # Point 10
            point[10, :] = [0.3128654960, 0.6384441886]  # Point 11
            point[11, :] = [0.6384441886, 0.0486903154]  # Point 12
            point[12, :] = [0.6384441886, 0.3128654960]  # Point 13
            
            weit[0] = -0.1495700444
            weit[1] = 0.1756152574
            weit[2] = 0.1756152574
            weit[3] = 0.1756152574
            weit[4] = 0.0533472356
            weit[5] = 0.0533472356
            weit[6] = 0.0533472356
            weit[7] = 0.0771137608
            weit[8] = 0.0771137608
            weit[9] = 0.0771137608
            weit[10] = 0.0771137608
            weit[11] = 0.0771137608
            weit[12] = 0.0771137608
    
        else:
            raise ValueError("Radau rule currently supports only 1, 3, 7, and 13 points")

    else:
        raise ValueError("Unknown rule type. Use 'Gauss' or 'Radau'.")
    
    return point, weit


