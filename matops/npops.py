"""
WELCOME!

This is a small little library which contains some useful functions for a plethora of operations involving numpy arrays

This library is a side effect from my journey in Professor Jianliang's class on Numerical Linear Algebra (NLA)

THINGS TO DO:
    * givens_rotator needs to be implemented
    * solve_tridiagonal needs to be implemented

go crazy go stupid ahhhhh
"""

import numpy as np

###################################
# MATRTIX OPERATIONS
#
#
#
#
#
#
#
# empty space to do whatever you want
#
#
###################################

def matmul_rows(A, B):
    """Matrix multiplication of A (m x p) and B (p x n)."""
    assert A.shape[1] == B.shape[0], "Incompatible dimensions"
    return A @ B

def matmul_tridiagonal_rows(L, M, U, B):
    """Compute T @ B where T is tridiagonal.
    
    L: (n-1,) sub-diagonal      (T[i+1, i])
    M: (n,) main diagonal       (T[i,i])
    U: (n-1) super-diagonal     (T[i,i+1])

    it is completely unambiguous what L,M,U are therefore
    if the user didn't unsqueeze these vectors,
    we will do it for them.
    """
    assert L.shape[1] == B.shape[0], "Incompatible dimensions"

    B = np.asarray(B)
    

def transpose(M):
    """Transpose of M where M is a numpy matrix"""
    return M.T

def dot(u, v):
    """Dot product of two vectors of the same dimension. u and v are numpy vectors."""

    assert u.shape == v.shape, "Vectors must be of same dimension"
    return np.sum(u * v)

def add(u, v):
    """Add two vectors of the same dimension. u and v are numpy vectors."""

    assert u.shape == v.shape, "Vectors must be of same dimension"
    return u + v

def scalar_multiply(c, v):
    """Multiply a scalar by a vector. c is a constant and v is a numpy vector."""

    return c * v

def sign(x):
    """Returns the sign of the first element of a vector. x is a numpy vector"""
    if x[0] >= 0:
        return 1
    return -1

### HELPER FUNCTIONS ###

def unsqueeze(x, dim=0):
    """Insert a size-1 axis at position `dim` (like torch.unsqueeze)."""
    return np.expand_dims(np.asarray(x), axis=dim)

def show(M, transpose_it=False, decimals=3):
    """Print a numpy matrix neatly, rounded to the given decimals.

    If transpose_it is True, the matrix is displayed transposed. Use this to
    display an array of column vectors (like A) as the matrix it represents.
    """
    M = np.asarray(M)
    if transpose_it:
        M = M.T

    cells = []
    for row in M:
        cells.append([f"{round(float(x), decimals) + 0.0:.{decimals}f}" for x in row])

    width = max(len(c) for row in cells for c in row)

    for row in cells:
        print("[ " + "  ".join(c.rjust(width) for c in row) + " ]")

def generate_hilbert_matrix(n):
    """Generates an n x n Hilbert matrix as a numpy array."""
    i, j = np.indices((n, n))
    # Element at row i, column j is 1 / (i + j + 1)
    return 1.0 / (i + j + 1)

def orthogonal_complement_vector(Q, m):
    """Unit vector in R^m orthogonal to every row of Q (requires Q.shape[0] < m).

    Q is a k x m numpy array whose ROWS are orthonormal vectors (k may be 0).
    Tries each standard basis vector, projects out span(Q) (twice, for
    stability), and keeps the candidate with the largest leftover norm.
    """
    Q = np.asarray(Q, dtype=float).reshape(-1, m)
    U = np.eye(m)  # row k is the k-th standard basis vector
    for _ in range(2):
        U = U - (U @ Q.T) @ Q
    norms = np.linalg.norm(U, axis=1)
    k = int(np.argmax(norms))
    return U[k] / norms[k]

def givens_rotator(A):
    """FIXME"""
    pass



###################################
# ORTHOGONALIZATION ALGORITHMS 
#
#
#
#
#
#
#
# empty space to do whatever you want
#
#
###################################


def qr_classical_gram_schmidt(A, tol=1e-10):
    """Full QR via classical Gram-Schmidt.

    A is an m x n numpy array.
    Returns (Q, R), both numpy arrays:
      Q - m x m orthogonal matrix
      R - m x n upper triangular matrix
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape

    Qrows = np.zeros((m, m))  # row k holds the k-th column of Q
    k = 0                     # number of orthonormal vectors found so far
    R = np.zeros((m, n))

    for j in range(n):
        aj = A[:, j]  # column j of A

        # Classical GS: every projection coefficient uses the ORIGINAL column
        coeffs = Qrows[:k] @ aj
        R[:k, j] = coeffs
        vj = aj - Qrows[:k].T @ coeffs

        if k < m:
            normj = np.linalg.norm(vj)
            scalej = np.linalg.norm(aj)

            if scalej > 0 and normj > tol * scalej:
                R[k, j] = normj
                Qrows[k] = vj / normj
            else:
                # Dependent (or zero) column: R[k, j] stays 0, but we still
                # need a new orthonormal direction to keep Q on track.
                Qrows[k] = orthogonal_complement_vector(Qrows[:k], m)
            k += 1

    # If n < m, complete Q to a full m x m orthogonal matrix
    while k < m:
        Qrows[k] = orthogonal_complement_vector(Qrows[:k], m)
        k += 1

    return Qrows.T, R

def qr_modified_gram_schmidt(A, tol=1e-10):
    """Full QR via modified Gram-Schmidt.

    A is an m x n numpy array.
    Returns (Q, R), both numpy arrays:
      Q - m x m orthogonal matrix
      R - m x n upper triangular matrix
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape

    V = A.T.copy()  # row j is column j of A
    scales = np.linalg.norm(V, axis=1)
    Qrows = np.zeros((m, m))
    R = np.zeros((m, n))

    for i in range(min(m, n)):
        rii = np.linalg.norm(V[i])

        if scales[i] > 0 and rii > tol * scales[i]:
            qi = V[i] / rii
            R[i, i] = rii
        else:
            qi = orthogonal_complement_vector(Qrows[:i], m)
        Qrows[i] = qi

        # Remove the q_i component from every remaining column right away
        R[i, i + 1:] = V[i + 1:] @ qi
        V[i + 1:] -= np.outer(R[i, i + 1:], qi)

    # Complete Q to a full m x m orthogonal matrix if n < m
    for i in range(min(m, n), m):
        Qrows[i] = orthogonal_complement_vector(Qrows[:i], m)

    return Qrows.T, R


def qr_householder_transform(A, tol=1e-10):
    """Full QR via Householder reflections.

    A is an m x n numpy array.
    Returns (Q, R), both numpy arrays:
      Q - m x m orthogonal matrix
      R - m x n upper triangular matrix
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape

    R = A.copy()
    Q = np.eye(m)

    scale = np.max(np.abs(R)) if R.size else 0.0
    scale = scale or 1.0

    for k in range(min(m - 1, n)):
        x = R[k:, k]                    # column k, from the diagonal down
        xnorm = np.linalg.norm(x)

        # Column already (numerically) zero below the diagonal!
        if xnorm <= tol * scale:
            continue

        alpha = xnorm if x[0] >= 0 else -xnorm
        v = x.copy()
        v[0] += alpha
        v = v / np.linalg.norm(v)

        R[k:, k:] -= 2 * np.outer(v, v @ R[k:, k:])
        Q[:, k:] -= 2 * np.outer(Q[:, k:] @ v, v)

    # Below-diagonal entries are rounding noise (or exact zeros); clean them up.
    R = np.triu(R)

    # Normalize signs so that diag(R) >= 0.
    # A = Q R = (Q D)(D R) with D = diag(±1), so flip row i of R and column i of Q.
    for i in range(min(m, n)):
        if R[i, i] < 0:
            R[i, i:] = -R[i, i:]
            Q[:, i] = -Q[:, i]

    return Q, R

###################################
# LINEAR SYSTEM SOLVERS
#
#
#
#
#
#
#
# empty space to do whatever you want
#
#
###################################

def tall_upper_triangular_solver(U, b, tol=1e-10):
    """Solve Ux = b by back-substitution, U an m x n upper triangular matrix, m >= n.

    U - m x n numpy array (entries below the diagonal assumed zero)
    b - m x 1 numpy column vector
    Returns x as an n x 1 numpy column vector.
    Raises ValueError if U is not tall or the system is inconsistent.
    """
    U = np.asarray(U, dtype=float)
    b = np.asarray(b, dtype=float)
    m, n = U.shape
    if m < n:
        raise ValueError("U must be a tall matrix (m >= n)")

    # Rows n..m-1 of U are zero, so b must vanish there
    if np.any(np.abs(b[n:m, 0]) > tol):
        raise ValueError("System is inconsistent, no solution exists.")

    x = np.zeros((n, 1))
    for k in range(n - 1, -1, -1):
        residual = b[k, 0] - U[k, k + 1:n] @ x[k + 1:n, 0]
        if abs(U[k, k]) < tol:
            if abs(residual) > tol:
                raise ValueError("System is inconsistent, no solution exists.")

        else:
            x[k, 0] = residual / U[k, k]

    return x

def wide_lower_triangular_solver(L, b, tol=1e-10):
    """Solve Lx = b by forward substitution, L an m x n lower triangular matrix, n >= m.

    L - m x n numpy array (entries above the diagonal assumed zero)
    b - m x 1 numpy column vector
    Returns x as an n x 1 numpy column vector.
    Raises ValueError if L is not wide or the system is inconsistent.
    """
    L = np.asarray(L, dtype=float)
    b = np.asarray(b, dtype=float)
    m, n = L.shape
    if n < m:
        raise ValueError("L must be a wide matrix (n >= m)")

    x = np.zeros((n, 1))
    for k in range(m):
        residual = b[k, 0] - L[k, :k] @ x[:k, 0]
        if abs(L[k, k]) < tol:
            if abs(residual) > tol:
                raise ValueError("System is inconsistent, no solution exists.")

        else:
            x[k, 0] = residual / L[k, k]

    return x

def solve_tridiagonal(L, M, U, b, tol=1e-10):
    """Solve the system Tx = b where T is assumed to be a square tridiagonal matrix

    FIXME
    b - nx1 numpy column vector
    Returns x as a nx1 numpy column vector
    Raises ValueError if system is inconsistent
    """
    pass


