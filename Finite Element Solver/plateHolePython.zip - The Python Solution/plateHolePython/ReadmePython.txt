This achieve consists of the following files -

    CODE FILES
    * mainPlateHole.py          : The main Python script
    * DirichletBC.py            : subroutine for implementing Dirichlet BC
    * assembleSys.py            : subroutine for assembling matrix

    FIGURE FILES
    * meshParaview.png          : Plot of the empty mesh (generated with Paraview)
    * sparsity_K_beforeBC.png   : Sparsity of system matrix before implementing BC
    * sparsity_K_afterBC.png    : Sparsity of system matrix after implementing BC
    * eVec01.png                : The first eigenVector (generated with Paraview)

    OTHER FILES 
    * plateHole_linear_U.vtk    : the VTK file to be visualized with Paraview

    FILES NEEDED (ALREADY PROVIDED BEFORE)
    * ke.mat
    * plateHole.msh
        

Please refer to Chapter 5 of the lecture notes for the details of assembling
matrices and implementing boundary conditions.
