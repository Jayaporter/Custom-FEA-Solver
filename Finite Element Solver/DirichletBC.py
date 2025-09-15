from numpy import *
import scipy as sp

from scipy import sparse

def DirichletBC(K,dof_bc) :
    
    """
    Applies Dirichlet boundary conditions to the stiffness matrix.

    Inputs   :
    K        : Global stiffness matrix
    dof_bc   : Array of degrees of freedom (DOFs) where boundary conditions are applied 

    Outputs  :
    K_bc     : Modified stiffness matrix with boundary conditions applied
    """

       # Create a copy of the original stiffness matrix
    K0_bc = sp.sparse.csr_matrix(K, copy=True)
    ndofBC = dof_bc.shape[0]  # Number of DOFs with boundary conditions

    # Remove the columns associated with the boundary condition DOFs
    csr_rows_set_nz_to_val(K0_bc, dof_bc)

    # Transpose to CSC format, modify the rows for boundary conditions, and transpose back
    K0_bc_int = K0_bc.T.tocsr()  # Transposing changes CSR to CSC format
    csr_rows_set_nz_to_val(K0_bc_int, dof_bc)

    # Return to the original CSR format
    K_bc = K0_bc_int.T.tocsr()

    # Reset the diagonal values to the original matrix's diagonal
    K_bc.setdiag(K.diagonal())
    
    return K_bc


def csr_row_set_nz_to_val(csr, row, value=0):

    """
    Sets all nonzero elements in a specific row of a CSR matrix to a given value.

    Inputs   :
    csr      : Sparse matrix in CSR format
    row      : Index of the row to be modified (integer)
    value    : Value to set for all nonzero elements in the row (default: 0)

    """
    
    # Ensure the matrix is in CSR format
    if not isinstance(csr, sp.sparse.csr_matrix):
        raise ValueError("Matrix given must be of CSR format.")
    
    # Set all nonzero elements in the row to the specified value
    csr.data[csr.indptr[row]:csr.indptr[row + 1]] = value


def csr_rows_set_nz_to_val(csr, rows, value=0):
    """
    Sets all nonzero elements in specific rows of a CSR matrix to a given value.

    Inputs   :
    csr      : Sparse matrix in CSR format
    rows     : Array or list of row indices to be modified (1D array or list)
    value    : Value to set for all nonzero elements in the rows (default: 0)
    """
    
    # Loop through each row index and modify the corresponding row
    for row in rows:
        csr_row_set_nz_to_val(csr, row)
    
    # Eliminate explicit zeros from the matrix if the value is set to 0
    if value == 0:
        csr.eliminate_zeros()

