# -*- coding: utf-8 -*-
"""
Created on Wed Dec  4 14:27:35 2024

@author: heath
"""

import numpy as np
from D_Matrix import D_Matrix_Orthotropic
from shapeFun import shapeFun
from JacobianMat import ajacob
from strainDisp2D import strainDisp2D
from materialProperties import E1, E2, nu12, G12


def Stress(u,nnodes,con_mat,nodeCoor,nelem):
    """
    Calculates the stress for a 2D finite element system.

    Inputs   :
    u         : Displacement vector of the nodes (1D array)
    nnodes    : Number of nodes in the system (integer)
    con_mat   : Connectivity matrix defining nodes for each element (2D array)
    nodeCoor  : Nodal coordinates (2D array of size [nnodes, 2])
    nelem     : Number of elements in the system (integer)

    Outputs  :
    Sigma1    : Array of first principal stresses for each element (1D array)
    Sigma2    : Array of second principal stresses for each element (1D array)
    """
    
    if con_mat.shape[1] == 8 or 4:
        
        # Initialize arrays to store principal stresses
        Sigma1=np.zeros((nelem,1))
        Sigma2=np.zeros((nelem,1))
        Shear=np.zeros((nelem,1))
        VM=np.zeros((nelem,1))
            
        # xyEl=np.zeros((4,2))
        
        # Calculate the material stiffness matrix
        # D=D_Matrix(E,nu)
        
        D = D_Matrix_Orthotropic(E1, E2, nu12, G12)
        
        # Gauss point coordinates for stress calculation
        eta=0
        xi=0
        
        for ii in range(nelem) :
            
            # Extract the node indices for the current element
            ix = con_mat[ii]
            
            # Degrees of freedom associated with the current element
            dofix = np.c_[2*ix, 2*ix+1].flatten()
            
            # Extract nodal coordinates and displacements for the current element
            #xyEl = nodeCoor[ix]
            xyEl = nodeCoor[con_mat[ii], :][:, :2]
            u_elem = u[dofix]
            
            # Compute shape functions and their derivatives at the Gauss point
            sn, dndx, dnde = shapeFun(xi,eta,con_mat.shape[1])
            SF_dict = {'sf': sn, 'dndx': dndx, 'dnde': dnde}
            
            # Compute the inverse Jacobian matrix and determinant
            invJ, detJ = ajacob(dndx, dnde, xyEl)
            Jac_dict = {'invJ': invJ, 'detJ': detJ}
            
            # Compute the strain-displacement matrix
            B = strainDisp2D(SF_dict, xyEl, Jac_dict)
            
            # Compute the stress using the material stiffness matrix and strain-displacement matrix
            D_B=np.dot(D,B)
            Sigma_E=np.dot(D_B,u_elem)
            
            # Store the stresses for the current element
            Sigma1[ii]=Sigma_E[0]
            Sigma2[ii]=Sigma_E[1]
            #Principle stresses
            P1 = 0.5*(Sigma_E[0]+Sigma_E[1]) + np.sqrt((Sigma_E[0]*0.5-Sigma_E[1]*0.5)**2+Sigma_E[2]**2)
            P2 = 0.5*(Sigma_E[0]+Sigma_E[1]) - np.sqrt((Sigma_E[0]*0.5-Sigma_E[1]*0.5)**2+Sigma_E[2]**2)
            Shear1 = 0.5*(P1-P2)
            Sigma1[ii]=Sigma_E[0]
            Sigma2[ii]=Sigma_E[1]
            Shear[ii]=Sigma_E[2]
            
            # von miesses stress
            VM[ii]=(1/np.sqrt(2))*np.sqrt((P1-P2)**2+P2**2+P1**2)
            
            # if VM[ii] > 1.7e+4:
            #     print("elem no = ",ii,". VM = ", VM[ii])
            
        return Sigma1, Sigma2, Shear, VM
    
    elif con_mat.shape[1] == 6 or 3:
        # Initialize arrays to store principal stresses
        Sigma1=np.zeros((nelem,1))
        Sigma2=np.zeros((nelem,1))
        Shear=np.zeros((nelem,1))
        VM=np.zeros((nelem,1))
            
        xyEl=np.zeros((4,2))
        
        D = D_Matrix_Orthotropic(E1, E2, nu12, G12)
        
        # Gauss point coordinates for stress calculation
        eta=0
        xi=0
        
        for ii in range(nelem) :
            
            # Extract the node indices for the current element
            ix = con_mat[ii]
            
            # Degrees of freedom associated with the current element
            dofix = np.c_[2*ix, 2*ix+1].flatten()
            
            # Extract nodal coordinates and displacements for the current element
            xyEl = nodeCoor[ix]
            u_elem = u[dofix]
            
            # Compute shape functions and their derivatives at the Gauss point
            sn, dndx, dnde = shapeFun(xi,eta,con_mat.shape[1])
            SF_dict = {'sf': sn, 'dndx': dndx, 'dnde': dnde}
            
            # Compute the inverse Jacobian matrix and determinant
            invJ, detJ = ajacob(dndx, dnde, xyEl)
            Jac_dict = {'invJ': invJ, 'detJ': detJ}
            
            # Compute the strain-displacement matrix
            B = strainDisp2D(SF_dict, xyEl, Jac_dict)
            
            # Compute the stress using the material stiffness matrix and strain-displacement matrix
            D_B=np.dot(D,B)
            Sigma_E=np.dot(D_B,u_elem)
            
            # Store the stresses for the current element
            Sigma1[ii]=Sigma_E[0]
            Sigma2[ii]=Sigma_E[1]
            #Principle stresses
            P1 = 0.5*(Sigma_E[0]+Sigma_E[1]) + np.sqrt((Sigma_E[0]*0.5-Sigma_E[1]*0.5)**2+Sigma_E[2]**2)
            P2 = 0.5*(Sigma_E[0]+Sigma_E[1]) - np.sqrt((Sigma_E[0]*0.5-Sigma_E[1]*0.5)**2+Sigma_E[2]**2)
            Shear1 = 0.5*(P1-P2)
            Sigma1[ii]=Sigma_E[0]
            Sigma2[ii]=Sigma_E[1]
            Shear[ii]=Sigma_E[2]
            
            # von miesses stress
            VM[ii]=(1/np.sqrt(2))*np.sqrt((P1-P2)**2+P2**2+P1**2)
  
    return Sigma1, Sigma2, Shear, VM