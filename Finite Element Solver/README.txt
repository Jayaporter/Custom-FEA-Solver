This is a Finite Element solver designed and developed as a group project for Cardiff University. The purpose of the solver was to develop the optimal wing aerofoil shape within set boundary conditions by analysing the applied forces and subsequent stresses on the wing. Multiple approaches were undertaken such as applying either quad or tri elements, or both simultaneously to optimally map the stress and strain on the wing. The finite element solver was iteratively ran using a simple optimisation algorithm to validate results. 



ADDITIONAL INFORMATION
============================

If the code is not displaying the plots that look identical 
to the reports, and instead is showing high numbers of singularities, 
Incompatibilities between versions of libraries may be occurring.

The following versions of libraries work correctly to produce results:

Python==3.11.10
Spyder==6.0.2
pyvista==0.44.2
numpy==1.26.4
scipy==1.11.1

Errors occurred with scipy, numpy, spyder and Python versions not being compatible with one another.
No issues with the following libraries occured:

trame==3.7.1
trame-vuetify==2.7.2
trame-vtk==2.8.12
ipywidgets==8.1.5
meshio==5.3.5
gmsh==4.13.1
vtk==vtk==9.3.1

Other versions will likely also produce correct results.