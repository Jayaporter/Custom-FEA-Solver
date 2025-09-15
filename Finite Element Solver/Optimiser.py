# -*- coding: utf-8 -*-
"""
Created on Mon Dec  9 15:44:57 2024

@author: tomda
"""

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import numpy as np
import scipy as sp
import pyvista
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from shapeFun import shapeFun
from JacobianMat import ajacob
from GaussQuad import *
from areaFun import areaFun
from keMat import keMat2D
from geoFun import geoFun
from strainDisp2D import strainDisp2D
from DirichletBC import DirichletBC
from D_Matrix import D_Matrix_Orthotropic  # Material property matrix computation
from materialProperties import E1, E2, nu12, G12
from Stress import Stress
import os  # For file existence checks

# Function to recursively refine the search
def optimize_theta_psi(initial_theta_range, initial_psi_range, step_size, target_accuracy, shape, max_iterations=10):
    iteration = 1
    current_theta_range = initial_theta_range
    current_psi_range = initial_psi_range
    current_step_size = step_size
    
    while current_step_size > target_accuracy and iteration <= max_iterations:
        print(f"\nIteration {iteration}: Searching in Theta={current_theta_range} and Psi={current_psi_range} with step size {current_step_size}")
        
        # Generate new theta and psi values for this iteration
        theta_vals = np.arange(current_theta_range[0], current_theta_range[1] + current_step_size, current_step_size)
        psi_vals = np.arange(current_psi_range[0], current_psi_range[1] + current_step_size, current_step_size)
        
        # # Store results for plotting the final stress surface
        # theta_vals = np.arange(current_theta_range[0], current_theta_range[1] + current_step_size, current_step_size)
        # psi_vals = np.arange(current_psi_range[0], current_psi_range[1] + current_step_size, current_step_size)
        
        # Initialize arrays for stress results
        n_theta, n_psi = len(theta_vals), len(psi_vals)
        stress_results = np.full((n_theta, n_psi), np.nan)
        
        # Loop through theta and psi to calculate stress
        for n, theta in enumerate(theta_vals):
            for j, psi in enumerate(psi_vals):
                #try:
                # Generate the geometry and run FEM simulation
                geoFun(44.77, theta, psi, 3.645, "workingWing", shape, 0.2)
                
                if not os.path.exists('workingWing.msh'):
                    print(f"Mesh file missing for Theta={theta}, Psi={psi}. Skipping...")
                    continue
                
                # Load the mesh
                try:
                    mesh = pyvista.read_meshio('workingWing.msh')
                except Exception as e:
                    print(f"Error loading mesh for theta={theta}, psi={psi}: {e}")
                    continue  # Skip iteration if mesh cannot be loaded
                
                # --- Identify Element Types ---
                cells_dict = mesh.cells_dict  # Access element types and connectivity
                tri_elems = cells_dict.get(22, None)  # Triangular elements
                quad_elems = cells_dict.get(23, None)  # Quadrilateral elements

                # Node coordinates
                nodeCoor = mesh.points
                nnodes = nodeCoor.shape[0]

                # Element and connectivity initialization
                nelem_tri = len(tri_elems) if tri_elems is not None else 0
                nelem_quad = len(quad_elems) if quad_elems is not None else 0
                nelem = nelem_tri + nelem_quad

                con_tri = tri_elems if nelem_tri > 0 else None
                if nelem_tri > 0:
                    con_tri = tri_elems
                    if tri_elems.shape[1] == 6 and nelem_tri > 0:
                        con_tri = con_tri[:, np.array([0, 3, 1, 4, 2, 5])]
                    elif tri_elems.shape[1] == 3 and nelem_tri > 0:
                        con_tri = con_tri[:, np.array([0, 1, 2])]
                else:
                    None
                    
                con_quad = quad_elems if nelem_quad > 0 else None
                if nelem_quad > 0:
                    con_quad = quad_elems
                    if quad_elems.shape[1] == 8 and nelem_quad > 0:
                        con_quad = con_quad[:, np.array([0, 4, 1, 5, 2, 6, 3, 7])]
                    elif quad_elems.shape[1] == 4 and nelem_quad > 0:
                        con_quad = con_quad[:, np.array([0, 1, 2, 3])]
                else:
                    None

                # --- DOF and Stiffness Matrix Initialization ---
                dofpn = 2  # Degrees of freedom per node (x, y)
                ndof = nnodes * dofpn  # Total DOF
                dofpe_tri = tri_elems.shape[1] * dofpn if nelem_tri > 0 else None # DOF per triangular element (3 nodes × 2 DOF)
                dofpe_quad = quad_elems.shape[1] * dofpn if nelem_quad > 0 else None # DOF per quadrilateral element (4 nodes × 2 DOF)

                # Stiffness matrices and area arrays
                ke_tri = np.zeros((dofpe_tri, dofpe_tri, nelem_tri)) if nelem_tri > 0 else None
                ke_quad = np.zeros((dofpe_quad, dofpe_quad, nelem_quad)) if nelem_quad > 0 else None
                area_tri = np.zeros(nelem_tri) if nelem_tri > 0 else None
                area_quad = np.zeros(nelem_quad) if nelem_quad > 0 else None

                # Gaussian quadrature setup
                nquad = 6
                quad_qpt, quad_qwt = GaussQuad(nquad, "Gauss")

                ntri = 7
                tri_qpt, tri_qwt = GaussQuad(ntri, "Radau")

                # # Material properties
                # nu = 0.33
                # E = 1e11
                # Ce = D_Matrix(E, nu)
                
                # Material Properties
                Ce = D_Matrix_Orthotropic(E1, E2, nu12, G12)  # Computes the material property matrix

                # --- Element Area and Stiffness Matrix Calculations ---
                if nelem_tri > 0:
                    for ii in range(nelem_tri):
                        xyel = nodeCoor[con_tri[ii], :][:, :2]
                        area_tri[ii] = areaFun(tri_qpt, tri_qwt, xyel)
                        ke, _ = keMat2D(tri_qpt, tri_qwt, xyel, Ce)
                        ke_tri[:, :, ii] = ke

                if nelem_quad > 0:
                    for ii in range(nelem_quad):
                        xyel = nodeCoor[con_quad[ii], :][:, :2]
                        area_quad[ii] = areaFun(quad_qpt, quad_qwt, xyel)
                        ke, _ = keMat2D(quad_qpt, quad_qwt, xyel, Ce)
                        ke_quad[:, :, ii] = ke

                # Combine areas for visualization
                mesh.cell_data['AreaAll'] = np.zeros(mesh.n_cells)
                if nelem_tri > 0:
                    mesh.cell_data['AreaAll'][:nelem_tri] = area_tri
                if nelem_quad > 0:
                    mesh.cell_data['AreaAll'][nelem_tri:nelem_tri + nelem_quad] = area_quad

                # --- Global Stiffness Matrix Assembly ---
                K_global = lil_matrix((ndof, ndof))

                # Map DOF and assemble the stiffness matrix
                def map_dof_and_assemble(con, ke_matrix, dofpe):
                    for elem in range(con.shape[0]):
                        global_indices = np.ravel([
                            np.array([dofpn * node, dofpn * node + 1]) for node in con[elem]
                        ])
                        for i, dof_i in enumerate(global_indices):
                            for j, dof_j in enumerate(global_indices):
                                K_global[dof_i, dof_j] += ke_matrix[i, j, elem]

                if nelem_tri > 0:
                    map_dof_and_assemble(con_tri, ke_tri, dofpe_tri)
                if nelem_quad > 0:
                    map_dof_and_assemble(con_quad, ke_quad, dofpe_quad)

                K_global = K_global.tolil()  # Convert to CSR format for efficiency

                # --- Apply Boundary Conditions ---
                nodebc = np.where(nodeCoor[:, 0] == 0)[0]
                dofbc = np.ravel([[dofpn * n, dofpn * n + 1] for n in nodebc])
                K_bc = DirichletBC(K_global, dofbc)

                # # --- Apply Forces ---
                # forceNodebc = np.where(nodeCoor[:, :] == nodeCoor[:, :].max())[0]
                # forceDofbc = np.ravel([[dofpn * n, dofpn * n + 1] for n in forceNodebc])
                # F = np.zeros(ndof)
                # F[forceDofbc] = -5.0
                
                try:
                    # Initialize the global force vector
                    F = np.zeros(ndof)
                    F_total = -100.0  # Total drag force in the y-direction

                    # Loop through each element
                    for elem in range(nelem_tri):
                        area_elem = area_tri[elem]       # Get element area
                        # Calculate element force (distributed over the element area)
                        #f_elem = (F_total / np.sum(areaAll)) * area_elem  # Proportional to area        # Replace F_applied and total_area appropriately
                        f_elem = (F_total) * area_elem  # Proportional to area        # Replace F_applied and total_area appropriately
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
                        f_elem = (F_total) * area_elem  # Proportional to area        # Replace F_applied and total_area appropriately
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
                except Exception as e:
                    print(f"Error in operation Force Generation: {e}")

                try:
                    # --- Solve the System ---
                    u = sp.sparse.linalg.spsolve(K_bc, F)
                    ux = u[::2]
                    uy = u[1::2]
                except Exception as e:
                    print(f"Error in operation Solve System: {e}")

                

                # Deformed mesh visualization
                scaleFac = 1e8
                deformedPoints = np.c_[ux, uy, np.zeros_like(ux)] * scaleFac + nodeCoor
                deformedMesh = mesh.copy()
                deformedMesh.points = deformedPoints
                deformedMesh.point_data['Ux'] = ux
                deformedMesh.point_data['Uy'] = uy

                quadCellInd = mesh.n_cells - nelem
                #con_mat = mesh.cells_dict[9]

                # --- Stress Calculations ---
                if nelem_tri > 0:
                    tri_Sigma1, tri_Sigma2, tri_Shear, tri_VM = Stress(u, nnodes, con_tri, nodeCoor, nelem_tri)
                if nelem_quad > 0:
                    quad_Sigma1, quad_Sigma2, quad_Shear, quad_VM = Stress(u, nnodes, con_quad, nodeCoor, nelem_quad)

                # Initialize stress arrays for all elements
                Sigma1 = np.zeros(nelem)
                Sigma2 = np.zeros(nelem)
                Shear = np.zeros(nelem)
                VM = np.zeros(nelem)

                # Assign stresses for triangular elements
                if nelem_tri > 0:
                    Sigma1[:nelem_tri] = tri_Sigma1.flatten()  # Flatten to ensure it's 1D
                    Sigma2[:nelem_tri] = tri_Sigma2.flatten()
                    Shear[:nelem_tri] = tri_Shear.flatten()
                    VM[:nelem_tri] = tri_VM.flatten()

                # Assign stresses for quadrilateral elements
                if nelem_quad > 0:
                    Sigma1[nelem_tri:nelem] = quad_Sigma1.flatten()
                    Sigma2[nelem_tri:nelem] = quad_Sigma2.flatten()
                    Shear[nelem_tri:nelem] = quad_Shear.flatten()
                    VM[nelem_tri:nelem] = quad_VM.flatten()
                
                print(f"Stress calculation complete for theta={theta}, psi={psi}.")
                
                # Store the computed stress
                stress_results[n, j] = VM.max()
                
                theta_data.append(theta)
                psi_data.append(psi)
                st.append(VM.max())
                #theta_vals = np.hstack(theta_vals,theta)                
                # except Exception as e:
                #     print(f"Error during simulation for Theta={theta}, Psi={psi}: {e}")
                #     continue
        
        # Find the minimum stress and its location
        min_stress = np.nanmin(stress_results)
        min_index = np.unravel_index(np.nanargmin(stress_results), stress_results.shape)
        min_theta, min_psi = theta_vals[min_index[0]], psi_vals[min_index[1]]
        
        print(f"Iteration {iteration} Results: Min Stress = {min_stress:.4f} at Theta={min_theta}, Psi={min_psi}")
        
        convergence_data.append(min_stress)
        
        # Update ranges for next iteration
        current_theta_range = [max(min_theta - current_step_size, initial_theta_range[0]), 
                               min(min_theta + current_step_size, initial_theta_range[1])]
        current_psi_range = [max(min_psi - current_step_size, initial_psi_range[0]), 
                             min(min_psi + current_step_size, initial_psi_range[1])]
        
        # Reduce step size for finer resolution
        current_step_size /= 2
        iteration += 1
    
    print(f"\nOptimization Complete: Min Stress = {min_stress:.4f} at Theta={min_theta}, Psi={min_psi}")
    return min_theta, min_psi, min_stress

# Convergence data
convergence_data = []
theta_data = []
psi_data = []
st = []

# Convergence curve plot
def plot_convergence_curve(convergence_data):
    plt.figure(figsize=(4, 3))
    plt.plot(range(1, len(convergence_data) + 1), convergence_data, marker='o', color='b')
    plt.xlabel('Iteration')
    plt.ylabel('Minimum Stress (VM)')
    plt.title('Convergence Curve')
    plt.grid(True)
    plt.show()

# Example Usage
initial_theta_range = [60, 90]  # Initial range for Theta
initial_psi_range = [60, 90]    # Initial range for Psi
step_size = 10                   # Initial step size
target_accuracy = 0.1             # Target accuracy in degrees
shape = input("What shape element do you want? \n0 = Quadrangular dominant \n1 = Triangular\nEnter Number and press enter: ")

# Call the optimization function
optimal_theta, optimal_psi, min_stress = optimize_theta_psi(initial_theta_range, initial_psi_range, step_size, target_accuracy, shape)

# Call the plotting functions after optimization loop
plot_convergence_curve(convergence_data)  # Plot convergence curve

# Create a grid for theta and psi
theta_grid, psi_grid = np.meshgrid(np.unique(np.transpose(theta_data)), np.unique(np.transpose(psi_data)))

# Interpolate the st values to match the grid
st_grid = np.zeros(theta_grid.shape)

# Loop over the data and fill the st grid
for i in range(len(theta_data)):
    theta_idx = np.where(np.unique(theta_data) == theta_data[i])[0][0]
    psi_idx = np.where(np.unique(psi_data) == psi_data[i])[0][0]
    st_grid[psi_idx, theta_idx] = st[i]
    
for i in range(st_grid.shape[0]):
    for j in range(st_grid.shape[1]):
        if st_grid[i,j] == 0 or st_grid[i,j] > 16000:
            st_grid[i,j] = 16000

# Plotting
plt.figure(figsize=(4, 3))
CS = plt.contourf(theta_grid, psi_grid, st_grid, levels=10, cmap="viridis")
plt.clabel(CS, inline=True, fontsize=10)
plt.scatter(optimal_theta, optimal_psi, color="red", s=50)

# Highlight the feasible region
# plt.contourf(A1, A2, feasible, 1, colors=["none", "gray"], alpha=0.3)

plt.title("Objective Function Contours")
plt.xlabel("Theta")
plt.ylabel("Phi")
plt.colorbar(CS, label="Von Mises Stress")
plt.grid(True)
plt.show()
