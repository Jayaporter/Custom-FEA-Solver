"""
Function to calculate area

@author: abhishek
"""

import numpy as np
from numpy import *

from shapeFun import shapeFun
from JacobianMat import ajacob

def area_triangle(points):
    x1, y1 = points[0]
    x2, y2 = points[1]
    x3, y3 = points[2]
    
    # Area calculation using the determinant formula
    area = 0.5 * abs(x1*(y2 - y3) + x2*(y3 - y1) + x3*(y1 - y2))
    return area

def areaFun(qpt,qwt,xyel) :
    
    """
    Calculates the area of an element
    
    Inputs  :
    qpt     :  a quadrature integration points
    qwt     :  a quadrature integration weights
    
    Outputs :
    A       :  area of the quadrangular element
    """
    nne = xyel.shape[0]
    nquad = qpt.shape[0]

    A = 0.0
    for ii in range(nquad) :
        for jj in range(nquad) :

            xi  = qpt[ii,1]
            eta = qpt[jj,0]
            # xi, eta = qpt[ii]
            sf, dsfdx, dsfde = shapeFun(xi,eta,nne)
            jacobmat, detj = ajacob(dsfdx, dsfde, xyel)

            A = A + detj*qwt[ii]*qwt[jj]
            
    if nne == 3 or nne == 6:
        A = A * 2
    #A = area_triangle(xyel)

    return A