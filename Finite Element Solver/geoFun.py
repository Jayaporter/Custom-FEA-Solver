import numpy as np
import gmsh
import sys
import os

def geoFun(Area, theta, psi, Length1, filename, shape, mesh_size, Order):
    
    """
    Generates a 2D geometry and mesh for the FEM solver using the gmsh libary

    Inputs   :
    Area     : Desired area of the geometry
    heta     : Angle in degrees
    Psi      : Angle in degrees
    Length1  : Length of part of the segment
    filename : The name of the output mesh file
    
    Outputs  :
    mesh and geometry file : Creates a .msh file with the specified filename containing the generated mesh
    Prints a warning if the geometry is invalid

    """
    
    # Delete the previous mesh file if it exists
    mesh_file = f"{filename}.msh"
    if os.path.exists(mesh_file):
        os.remove(mesh_file)

    # Set parameters and update point coordinates
    t = np.radians(theta)
    p = np.radians(psi)
    A = Area
    L1 = Length1
    L2 = L1 * 3
    L = L1 + L2
    c = L2 * np.cos(p)
    x = 0.5 * ((A / (2 * L1)) + c / 4 - L2 * np.cos(p) + (L1 + L2) * np.cos(t))
    a = x + L2 * np.cos(p) - (L1 + L2) * np.cos(t)
    small_length = L / np.tan(t)
    long_length = x + (L2 / np.tan(p))
    
    # Error handling - Checking for intersection
    # if small_length >= long_length:
    #     print("The mesh cannot be generated as the geometry intersects")
    if a <= 0:
         print("\nERROR : The mesh cannot be generated as the geometry intersects")
    else:
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 0)  # Suppress messages
        gmsh.model.add("geometry")
        
        # Points to define veritices
        # gmsh.model.geo.addPoint(0, x, 0, 0.2, 1)
        # gmsh.model.geo.addPoint(0, 0, 0, 0.2, 2)
        # gmsh.model.geo.addPoint(L1, 0, 0, 0.2, 3)
        # gmsh.model.geo.addPoint(L, -c, 0, 0.2, 4)
        # gmsh.model.geo.addPoint(L, a-c, 0, 0.2, 5)
        
        gmsh.model.geo.addPoint(0, x, 0, mesh_size, 1)
        gmsh.model.geo.addPoint(0, 0, 0, mesh_size, 2)
        gmsh.model.geo.addPoint(L1, 0, 0, mesh_size, 3)
        gmsh.model.geo.addPoint(L, -c, 0, mesh_size, 4)
        gmsh.model.geo.addPoint(L, a-c, 0, mesh_size, 5)        
        
        # Lines connecting the points
        gmsh.model.geo.addLine(1, 2, 1)
        gmsh.model.geo.addLine(2, 3, 2)
        gmsh.model.geo.addLine(3, 4, 3)
        gmsh.model.geo.addLine(4, 5, 4)
        gmsh.model.geo.addLine(5, 1, 5)
        
        gmsh.model.geo.addCurveLoop([1, 2, 3, 4, 5], 1)
        gmsh.model.geo.addPlaneSurface([1], 1)
        
        if int(shape) == 0:
            # Recombine the surface to generate quadrangular elements
            gmsh.model.geo.mesh.setRecombine(2, 1)  # Surface tag 1
        elif int(shape) == 1:
            None
        else:
            "This is not a valid element shape"
    
        # # Set a recombination algorithm (optional)
        # gmsh.option.setNumber("Mesh.RecombineAll", 1)  # Recombine all surfaces if applicable
        # gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)
        # gmsh.option.setNumber("Mesh.Algorithm", 8)  # Use the frontal-Delaunay quadrilateral algorithm
        
        gmsh.model.geo.synchronize()
        gmsh.model.mesh.generate(2)
        
        if int(Order) == 1:
            gmsh.model.mesh.setOrder(1)
        elif int(Order) == 2:
            gmsh.option.setNumber('Mesh.SecondOrderIncomplete', 1)
            # Set the order of the mesh elements to 2
            gmsh.model.mesh.setOrder(2)
        else:
            print("The element order is incorrect. Please choose 1 = linear, 2 = quadratic")
            sys.exit()
        # gmsh.option.setNumber('Mesh.SecondOrderIncomplete', 1)
        # # Set the order of the mesh elements to 2
        # gmsh.model.mesh.setOrder(2)
        
        # Write the mesh file to the specified filename
        gmsh.write(f"{filename}.msh")
        
        # if '-nopopup' not in sys.argv:
        #     gmsh.fltk.run()
        
        gmsh.finalize()

# Example usage
# geoFun(3000, 70, 80, 30, "workingWong")
