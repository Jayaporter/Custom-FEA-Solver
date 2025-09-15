# -*- coding: utf-8 -*-
"""
Script for calculating the area of elements (triangular and quadrilateral dominant),
assembling a global stiffness matrix, applying boundary conditions, and visualizing
a mesh with PyVista.
"""

# Necessary Python Libraries
import numpy as np
import scipy as sp
import pyvista
import sys
from scipy.sparse import lil_matrix

# Import user-defined subroutines
from areaFun import areaFun  # Area calculation for elements
from shapeFun import shapeFun
from keMat import keMat2D    # Element stiffness matrix calculation
from geoFun import geoFun    # Geometry generation and mesh creation
from GaussQuad import GaussQuad  # Gaussian quadrature points and weights
from DirichletBC import DirichletBC  # Apply Dirichlet boundary conditions
from Stress import Stress  # Stress calculation
from D_Matrix import D_Matrix_Orthotropic  # Material property matrix computation

# ------ User Parameters ------
Element_size = 0.5
Theta = 59.78
Phi = 73.01
Area = 54.77
Length1 = 3.645
Order = 2           # 1 = linear, 2 = quadratic
E1 = 2.3e11         # Young's modulus in fiber direction (Pa)
E2 = 2.3e10         # Young's modulus transverse to fiber direction (Pa)
nu12 = 0.2          # Poisson's ratio
G12 = 9e9           # Shear modulus (Pa)

shape = input("What shape element do you want? \n0 = Quadrangular dominant \n1 = Triangular\nEnter Number and press enter: ")

# --- Geometry and Mesh Generation ---
geoFun(Area, Theta, Phi, Length1, "workingWing", shape, Element_size, Order)
# Load the mesh
try:
    mesh = pyvista.read_meshio('workingWing.msh')
except Exception as e:
    sys.exit()
    
# Save the modified mesh with point and cell data
pyvista.save_meshio('simpleMod_pyVistaMeshio.vtk', mesh)

# --- Identify Element Types ---
cells_dict = mesh.cells_dict  # Access element types and connectivity
if int(Order) == 1:
    tri_elems = cells_dict.get(5, None) # Triangular elements
    quad_elems = cells_dict.get(9, None)  # Quadrilateral elements
elif int(Order) == 2:
    tri_elems = cells_dict.get(22, None)  # Triangular elements
    quad_elems = cells_dict.get(23, None)  # Quadrilateral elements
else:
    print("The element order is incorrect. Please choose 1 = linear, 2 = quadratic")
    sys.exit()

# Node coordinates
nodeCoor = mesh.points
nnodes = nodeCoor.shape[0]

# Element and connectivity initialization
nelem_tri = len(tri_elems) if tri_elems is not None else 0
nelem_quad = len(quad_elems) if quad_elems is not None else 0
nelem = nelem_tri + nelem_quad

if nelem_tri > 0:
    con_tri = tri_elems
    if tri_elems.shape[1] == 6 and nelem_tri > 0:
        con_tri = con_tri[:, np.array([0, 3, 1, 4, 2, 5])]
    elif tri_elems.shape[1] == 3 and nelem_tri > 0:
        con_tri = con_tri[:, np.array([0, 1, 2])]
else:
    None
    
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

# Radau
ntri = 7
tri_qpt, tri_qwt = GaussQuad(ntri, "Radau")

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

K_global = K_global.tocsr()  # Convert to CSR format for efficiency

# --- Apply Boundary Conditions ---
nodebc = np.where(nodeCoor[:, 0] == 0)[0]
dofbc = np.ravel([[dofpn * n, dofpn * n + 1] for n in nodebc])
K_bc = DirichletBC(K_global, dofbc)
 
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

# --- Solve the System ---
u = sp.sparse.linalg.spsolve(K_bc, F)
ux = u[::2]
uy = u[1::2]

# Deformed mesh visualization
scaleFac = 1.2e2
deformedPoints = np.c_[ux, uy, np.zeros_like(ux)] * scaleFac + nodeCoor
deformedMesh = mesh.copy()
deformedMesh.points = deformedPoints
deformedMesh.point_data['Ux'] = ux
deformedMesh.point_data['Uy'] = uy
deformedMesh.point_data['Total Deformation'] = np.sqrt(ux**2+uy**2)

# --- Visualization ---
deformedMesh.plot(scalars='Uy', component=0, cmap='turbo', cpos='xy', show_edges=False, notebook=True)
deformedMesh.plot(scalars='Ux', component=0, cmap='turbo', cpos='xy', show_edges=False, notebook=True)
deformedMesh.plot(scalars='Total Deformation', component=0, cmap='turbo', cpos='xy', show_edges=False, notebook=True)

quadCellInd = mesh.n_cells - nelem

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

mesh.cell_data['Sigma1'] = np.zeros(mesh.n_cells)
mesh.cell_data['Sigma1'][quadCellInd:] = Sigma1.flatten()
mesh.cell_data['Sigma2'] = np.zeros(mesh.n_cells)
mesh.cell_data['Sigma2'][quadCellInd:] = Sigma2.flatten()
mesh.cell_data['Shear'] = np.zeros(mesh.n_cells)
mesh.cell_data['Shear'][quadCellInd:] = Shear.flatten()
mesh.cell_data['VM'] = np.zeros(mesh.n_cells)
mesh.cell_data['VM'][quadCellInd:] = VM.flatten()
mesh.plot(scalars='Sigma1', cmap='turbo', cpos='xy', show_edges=False, notebook=True)
mesh.plot(scalars='Sigma2', cmap='turbo', cpos='xy', show_edges=False, notebook=True)
mesh.plot(scalars='Shear', cmap='turbo', cpos='xy', show_edges=False, notebook=True)
mesh.plot(scalars='VM', cmap='turbo', cpos='xy', show_edges=False, notebook=True)
