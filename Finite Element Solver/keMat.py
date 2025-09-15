"""
Python subroutine to calculate the element stiffness matrix of a 2D element.

@author: abhishek
"""

import numpy as np
from numpy import *

from shapeFun import shapeFun
from JacobianMat import ajacob
from strainDisp2D import strainDisp2D


def keMat2D(qpt,qwt,xyel,Ce) :
    """
    Calculates the element stiffness matrix for plane stress
    
    Inputs  :
    qpt     :  quadrature integration points
    qwt     :  quadrature integration weights
    Ce      : elasticity tensor
    
    Outputs :
    ke      :  element stiffness matrix
    """

    nne = xyel.shape[0]
    nquad = qpt.shape[0]

    Jacob, SF = {}, {}
    ke = 0.0
    for ii in range(nquad) :
        for jj in range(nquad) :

            xi  = qpt[ii,1]
            eta = qpt[jj,0]
            sf, dsfdx, dsfde = shapeFun(xi,eta,nne)
            invJ, detj = ajacob(dsfdx, dsfde, xyel)

            SF['sf'], SF['dndx'], SF['dnde'] = sf, dsfdx, dsfde
            Jacob['invJ'], Jacob['detJ'] = invJ, detj

            B = strainDisp2D(SF,xyel,Jacob)

            kemat = B.T.dot(Ce.dot(B))
            ke = ke + kemat*qwt[ii]*qwt[jj]*Jacob['detJ']

            # A = A + detj*qwt[ii]*qwt[jj]


    return ke, B


