import numpy as np

def shapeFun(xi, eta, nne):
    """ 
    Calculates the shape function at specified points in the local
    coordinate specified by xi and eta.

    Inputs  :
    xi, eta : local coordinates in the quadrangular element
    nne     : number of nodes per element (scalar)

    Outputs :
    sn      : vector of shape functions (1 by nne)
    dndx    : vector derivatives of shape functions w.r.t xi (1 by nne)
    dnde    : vector derivatives of shape functions w.r.t eta (1 by nne)
    """

    # Ensure nne is treated as an integer for comparison
    nne = int(nne)
    
    if nne == 3:
        sn = np.zeros(3)
        dndx, dnde = np.zeros(3), np.zeros(3)
        
        # Shape functions
        sn[0] = 1 - xi - eta  # N1
        sn[1] = xi            # N2
        sn[2] = eta           # N3
        
        # Derivatives w.r.t xi
        dndx[0] = -1         # dN1/dxi
        dndx[1] = 1           # dN2/dxi
        dndx[2] = 0           # dN3/dxi
        
        # Derivatives w.r.t eta
        dnde[0] = -1         # dN1/deta
        dnde[1] = 0           # dN2/deta
        dnde[2] = 1           # dN3/deta

    # case for 4 nodes per element (linear)
    elif nne == 4:
        sn = np.zeros(4)
        sn[0] = (1.0 - xi) * (1.0 - eta) / 4.0
        sn[1] = (1.0 + xi) * (1.0 - eta) / 4.0
        sn[2] = (1.0 + xi) * (1.0 + eta) / 4.0
        sn[3] = (1.0 - xi) * (1.0 + eta) / 4.0
        
        dndx, dnde = np.zeros(4), np.zeros(4)
        dndx[0] = -(1.0 - eta) / 4.0
        dnde[0] = -(1.0 - xi) / 4.0
        dndx[1] = (1.0 - eta) / 4.0
        dnde[1] = -(1.0 + xi) / 4.0
        dndx[2] = (1.0 + eta) / 4.0
        dnde[2] = (1.0 + xi) / 4.0
        dndx[3] = -(1.0 + eta) / 4.0
        dnde[3] = (1.0 - xi) / 4.0

    # case for 8 nodes per element (quadratic)
    elif nne == 8:
        sn = np.zeros(8)
        sn[0] = -(1.0 - xi) * (1.0 - eta) * (1.0 + xi + eta) / 4.0
        sn[1] = (1.0 - xi**2) * (1.0 - eta) / 2.0
        sn[2] = (1.0 + xi) * (1.0 - eta) * (-1.0 + xi - eta) / 4.0
        sn[3] = (1.0 + xi) * (1.0 - eta**2) / 2.0
        sn[4] = (1.0 + xi) * (1.0 + eta) * (-1.0 + xi + eta) / 4.0
        sn[5] = (1.0 - xi**2) * (1.0 + eta) / 2.0
        sn[6] = (1.0 - xi) * (1.0 + eta) * (-1.0 - xi + eta) / 4.0
        sn[7] = (1.0 - xi) * (1.0 - eta**2) / 2.0

        dndx, dnde = np.zeros(8), np.zeros(8)
        dndx[0] = -((eta - 1.0) * (2.0 * xi + eta)) / 4.0
        dnde[0] = -((xi - 1.0) * (xi + 2.0 * eta)) / 4.0
        dndx[1] = (eta - 1.0) * xi
        dnde[1] = ((xi - 1.0) * (xi + 1.0)) / 2.0
        dndx[2] = -((eta - 1.0) * (2.0 * xi - eta)) / 4.0
        dnde[2] = -((xi + 1.0) * (xi - 2.0 * eta)) / 4.0
        dndx[3] = -((eta - 1.0) * (eta + 1.0)) / 2.0
        dnde[3] = -eta * (xi + 1.0)
        dndx[4] = ((eta + 1.0) * (2.0 * xi + eta)) / 4.0
        dnde[4] = ((xi + 1.0) * (xi + 2.0 * eta)) / 4.0
        dndx[5] = -(eta + 1.0) * xi
        dnde[5] = -((xi - 1.0) * (xi + 1.0)) / 2.0
        dndx[6] = ((eta + 1.0) * (2.0 * xi - eta)) / 4.0
        dnde[6] = ((xi - 1.0) * (xi - 2.0 * eta)) / 4.0
        dndx[7] = ((eta - 1.0) * (eta + 1.0)) / 2.0
        dnde[7] = eta * (xi - 1.0)
        
    # case for 6 noded triangle
    elif nne == 6:
        t = 1 - xi - eta
        sn = np.zeros(6)
        sn[0] = (2*t - 1) * t
        sn[1] = 4 * t * xi
        sn[2] = (2*xi - 1) * xi
        sn[3] = 4 * xi * eta
        sn[4] = (2*eta - 1) * eta
        sn[5] = 4 * t * eta
        
        dndx, dnde = np.zeros(6), np.zeros(6)
        dndx[0] = -4*t + 1
        dnde[0] = -4*t + 1
        dndx[1] = 4 * (1 - 2*xi - eta)
        dnde[1] = -4 * xi
        dndx[2] = 4 * xi - 1
        dnde[2] = 0
        dndx[3] = 4 * eta
        dnde[3] = 4 * xi
        dndx[4] = 0
        dnde[4] = 4 * eta -1
        dndx[5] = -4 * eta
        dnde[5] = 4 * (1 - xi - 2 * eta)

    else:
        raise ValueError("Unsupported number of nodes per element (",nne,". Use nne=3, nne=4, nne=6, or nne=8.")
        
    return sn, dndx, dnde
