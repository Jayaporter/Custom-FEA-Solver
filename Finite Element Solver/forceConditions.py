# -*- coding: utf-8 -*-
"""
Created on Tue Dec 10 08:56:23 2024

@author: tomda
"""

import numpy as np
from shapeFun import shapeFun

def forceConditions(F_per_Unit_Area, mesh):

    dofpn = 2  # Degrees of freedom per node (x, y)
    ndof = mesh.points.shape[0] * dofpn  # Total DOF
    
    # Initialize the global force vector
    F = np.zeros(ndof)
    
    tri_elems = mesh.cells_dict.get(5, None)
    tri_elems = mesh.cells_dict.get(22, None)
    quad_elems = mesh.cells_dict.get(9, None)
    quad_elems = mesh.cells_dict.get(23, None)
    
    # Element initialization
    nelem_tri = len(tri_elems) if tri_elems is not None else 0
    nelem_quad = len(quad_elems) if quad_elems is not None else 0
    nelem = nelem_tri + nelem_quad
    
    # Connectivity initialization for triangular elements
    if nelem_tri > 0:
        con_tri = tri_elems
        if tri_elems.shape[1] == 6 and nelem_tri > 0:
            con_tri = con_tri[:, np.array([0, 3, 1, 4, 2, 5])]
        elif tri_elems.shape[1] == 3 and nelem_tri > 0:
            con_tri = con_tri[:, np.array([0, 1, 2])]
    else:
        None
        
    # Connectivity initialisation for quadrangular elements
    if nelem_quad > 0:
        con_quad = quad_elems
        # if 8 noded, 2nd order:
        if quad_elems.shape[1] == 8 and nelem_quad > 0:
            con_quad = con_quad[:, np.array([0, 4, 1, 5, 2, 6, 3, 7])]
        # if 4 noded, 1st order:
        elif quad_elems.shape[1] == 4 and nelem_quad > 0:
            con_quad = con_quad[:, np.array([0, 1, 2, 3])]
    else:
        None
    
    dofpe_tri = tri_elems.shape[1] * dofpn if nelem_tri > 0 else None # DOF per triangular element (3 nodes × 2 DOF)
    dofpe_quad = quad_elems.shape[1] * dofpn if nelem_quad > 0 else None # DOF per quadrilateral element (4 nodes × 2 DOF)
    
    area_tri = mesh.cell_data['AreaAll'][:nelem_tri]
    area_quad = mesh.cell_data['AreaAll'][nelem_tri:nelem_tri + nelem_quad]
    
    nodeCoor = mesh.points
    
    # Loop through each element
    for elem in range(nelem_tri):
        area_elem = area_tri[elem]       # Get element area
        # Calculate element force (distributed over the element area)
        #f_elem = (F_total / np.sum(areaAll)) * area_elem  # Proportional to area        # Replace F_applied and total_area appropriately
        f_elem = (F_per_Unit_Area) * area_elem  # Proportional to area        # Replace F_applied and total_area appropriately
        # Element nodal coordinates
        xyel = nodeCoor[con_tri[elem], :][:, :2]
        # Evaluate shape functions at the element center (xi = 0, eta = 0)
        xi, eta = 0, 0
        sf, _, _ = shapeFun(xi, eta, xyel.shape[0])
        # Distribute the force to the element's nodes
        node_indices = con_tri[elem]
        dof_indices = np.c_[dofpn * node_indices, dofpn * node_indices + 1].flatten()
        # Force in y-direction (drag direction)
        fe = np.zeros(dofpe_tri)
        for i in range(xyel.shape[0]):
            fe[2 * i + 1] = f_elem * sf[i]  # Force proportional to shape function
     
        # Assemble into the global force vector
        F[dof_indices] += fe
     
    # Loop through each element
    for elem in range(nelem_quad):
        area_elem = area_quad[elem]       # Get element area
        # Calculate element force (distributed over the element area)
        #f_elem = (F_total / np.sum(areaAll)) * area_elem  # Proportional to area        # Replace F_applied and total_area appropriately
        f_elem = (F_per_Unit_Area) * area_elem  # Proportional to area        # Replace F_applied and total_area appropriately
        # Element nodal coordinates
        xyel = nodeCoor[con_quad[elem], :][:, :2]
        # Evaluate shape functions at the element center (xi = 0, eta = 0)
        xi, eta = 0, 0
        sf, _, _ = shapeFun(xi, eta, xyel.shape[0])
        # Distribute the force to the element's nodes
        node_indices = con_quad[elem]
        dof_indices = np.c_[dofpn * node_indices, dofpn * node_indices + 1].flatten()
        # Force in y-direction (drag direction)
        fe = np.zeros(dofpe_quad)
        for i in range(xyel.shape[0]):
            fe[2 * i + 1] = f_elem * sf[i]  # Force proportional to shape function
     
        # Assemble into the global force vector
        F[dof_indices] += fe
        
        return F