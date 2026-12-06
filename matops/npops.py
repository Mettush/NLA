"""
WELCOME!

This is a small little library which contains some useful functions for a plethora of operations involving numpy arrays

This library is a side effect from my journey in Professor Jianliang's class on Numerical Linear Algebra (NLA)

THINGS TO DO:
    * givens_rotator needs to be implemented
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
    """Matrix product of A and B.

    Parameters
    ----------
    A : ndarray, shape (m, p)
    B : ndarray, shape (p, n)

    Returns
    -------
    ndarray, shape (m, n)
        The product A @ B.

    Raises
    ------
    AssertionError
        If the inner dimensions do not match (A.shape[1] != B.shape[0]).
    """
    assert A.shape[1] == B.shape[0], "Incompatible dimensions"
    return A @ B

def transpose(M):
    """Transpose of a matrix.

    Parameters
    ----------
    M : ndarray, shape (m, n)

    Returns
    -------
    ndarray, shape (n, m)
        A view of M with its axes swapped (no data is copied).
    """
    return M.T

def dot(u, v):
    """Dot product of two vectors.

    Parameters
    ----------
    u : ndarray, shape (n,)
    v : ndarray, shape (n,)

    Returns
    -------
    scalar
        sum(u[i] * v[i]).

    Raises
    ------
    AssertionError
        If u and v do not have the same shape.
    """

    assert u.shape == v.shape, "Vectors must be of same dimension"
    return np.sum(u * v)

def add(u, v):
    """Add two vectors element-wise.

    Parameters
    ----------
    u : ndarray, shape (n,)
    v : ndarray, shape (n,)

    Returns
    -------
    ndarray, shape (n,)
        The sum u + v.

    Raises
    ------
    AssertionError
        If u and v do not have the same shape.
    """

    assert u.shape == v.shape, "Vectors must be of same dimension"
    return u + v

def scalar_multiply(c, v):
    """Multiply a vector by a scalar.

    Parameters
    ----------
    c : scalar
    v : ndarray, shape (n,)

    Returns
    -------
    ndarray, shape (n,)
        The vector c * v.
    """

    return c * v

def sign(x):
    """Sign of the first element of a vector.

    Parameters
    ----------
    x : ndarray, shape (n,)

    Returns
    -------
    int
        +1 if x[0] >= 0, otherwise -1.

    Notes
    -----
    Unlike np.sign, this returns +1 (not 0) when x[0] == 0. That is the
    convention needed when choosing the sign of a Householder reflector.
    """
    if x[0] >= 0:
        return 1
    return -1

### HELPER FUNCTIONS ###

def unsqueeze(x, dim=0):
    """Insert a size-1 axis at position `dim` (like torch.unsqueeze).

    Parameters
    ----------
    x : array_like
        Input array with k dimensions.
    dim : int, default 0
        Position the new axis will occupy in the result. Valid range is
        -(k+1) to k; negative values count from the end, so -1 appends
        the new axis last.

    Returns
    -------
    ndarray, with k+1 dimensions
        x with a new axis of length 1 at position `dim`.

    Examples
    --------
    >>> v = np.array([1, 1, 2])      # shape (3,)
    >>> unsqueeze(v, 0).shape        # row vector
    (1, 3)
    >>> unsqueeze(v, 1).shape        # column vector
    (3, 1)
    """
    return np.expand_dims(np.asarray(x), axis=dim)

def show(M, transpose_it=False, decimals=3):
    """Print a 2D array neatly, rounded to a fixed number of decimals.

    Parameters
    ----------
    M : array_like, shape (m, n)
        The matrix to display.
    transpose_it : bool, default False
        If True, display M transposed. Use this to show an array of
        column vectors (like A) as the matrix it represents.
    decimals : int, default 3
        Number of digits shown after the decimal point.

    Returns
    -------
    None
        The matrix is printed to stdout, one bracketed line per row, with
        every entry right-aligned to a common width.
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
    """Generate the n x n Hilbert matrix.

    Parameters
    ----------
    n : int
        Size of the matrix.

    Returns
    -------
    ndarray, shape (n, n)
        H[i, j] = 1 / (i + j + 1), using 0-based indices.

    Notes
    -----
    Hilbert matrices are famously ill-conditioned, which makes them a
    good stress test for the QR algorithms in this file.
    """
    i, j = np.indices((n, n))
    # Element at row i, column j is 1 / (i + j + 1)
    return 1.0 / (i + j + 1)

def orthogonal_complement_vector(Q, m):
    """Find a unit vector in R^m orthogonal to every row of Q.

    Parameters
    ----------
    Q : array_like, shape (k, m)
        Matrix whose ROWS are orthonormal vectors. k may be 0, and must
        satisfy k < m.
    m : int
        Dimension of the ambient space.

    Returns
    -------
    ndarray, shape (m,)
        A unit vector orthogonal to span(Q).

    Notes
    -----
    Tries each standard basis vector, projects out span(Q) (twice, for
    numerical stability), and keeps the candidate with the largest
    leftover norm. If k >= m there is no such vector and the leftover
    norms are all ~0; no error is raised, so the caller must ensure k < m.
    """
    Q = np.asarray(Q, dtype=float).reshape(-1, m)
    U = np.eye(m)  # row k is the k-th standard basis vector
    for _ in range(2):
        U = U - (U @ Q.T) @ Q
    norms = np.linalg.norm(U, axis=1)
    k = int(np.argmax(norms))
    return U[k] / norms[k]

def qr_tridiagonal_givens(L,M,U):
    """FIXME

    Parameters
    ----------
    FIXME

    Returns
    -------
    FIXME
    """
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
    """Full QR factorization via classical Gram-Schmidt.

    Parameters
    ----------
    A : array_like, shape (m, n)
        Matrix to factor.
    tol : float, default 1e-10
        A column is treated as linearly dependent on the previous ones if
        its leftover norm after projection is <= tol * (its original norm).

    Returns
    -------
    Q : ndarray, shape (m, m)
        Orthogonal matrix.
    R : ndarray, shape (m, n)
        Upper triangular matrix, with A = Q @ R.

    Notes
    -----
    Every projection coefficient uses the ORIGINAL column of A. This is
    the classical variant, which loses orthogonality on ill-conditioned
    inputs (e.g. Hilbert matrices); see qr_modified_gram_schmidt for a
    more stable version.

    For a dependent (or zero) column, R[k, j] is set to 0 and a new
    orthonormal direction is chosen with orthogonal_complement_vector so
    Q stays orthogonal. If n < m, Q is likewise completed to a full
    m x m orthogonal matrix.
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
    """Full QR factorization via modified Gram-Schmidt.

    Parameters
    ----------
    A : array_like, shape (m, n)
        Matrix to factor.
    tol : float, default 1e-10
        A column is treated as linearly dependent on the previous ones if
        its leftover norm after projection is <= tol * (its original norm).

    Returns
    -------
    Q : ndarray, shape (m, m)
        Orthogonal matrix.
    R : ndarray, shape (m, n)
        Upper triangular matrix, with A = Q @ R.

    Notes
    -----
    As soon as q_i is found, its component is removed from every
    remaining column. This is more numerically stable than classical
    Gram-Schmidt, though still less so than Householder.

    For a dependent (or zero) column, R[i, i] is left as 0 and a new
    orthonormal direction is chosen with orthogonal_complement_vector.
    If n < m, Q is likewise completed to a full m x m orthogonal matrix.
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
    """Full QR factorization via Householder reflections.

    Parameters
    ----------
    A : array_like, shape (m, n)
        Matrix to factor.
    tol : float, default 1e-10
        A column whose part on and below the diagonal has norm
        <= tol * max(|A|) is treated as already zero and skipped.

    Returns
    -------
    Q : ndarray, shape (m, m)
        Orthogonal matrix.
    R : ndarray, shape (m, n)
        Upper triangular matrix, with A = Q @ R.

    Notes
    -----
    Each step reflects column k onto a multiple of e_k, choosing the sign
    of alpha to match x[0] to avoid cancellation. Q is accumulated
    explicitly. This is the most stable of the three QR routines here.

    Entries of R below the diagonal are cleaned to exact zeros, and signs
    are normalized so that diag(R) >= 0 (by flipping row i of R and
    column i of Q), matching the Gram-Schmidt routines.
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
    """Solve Ux = b by back-substitution, for tall upper triangular U.

    Parameters
    ----------
    U : array_like, shape (m, n), m >= n
        Upper triangular matrix. Entries below the diagonal are assumed
        to be zero and are never read.
    b : array_like, shape (m, 1)
        Right-hand side, as a column vector.
    tol : float, default 1e-10
        Threshold below which a diagonal entry of U, or an entry of b in
        the zero rows of U, is treated as zero.

    Returns
    -------
    ndarray, shape (n, 1)
        The solution x, as a column vector.

    Raises
    ------
    ValueError
        If U is not tall (m < n), or if the system is inconsistent.

    Notes
    -----
    Rows n..m-1 of U are zero, so b must vanish there (within tol) or the
    system has no solution.

    If a diagonal entry U[k, k] is ~0 and the equation is still
    consistent, x[k] is a free variable and is set to 0, so the returned
    solution is not unique in that case.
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
    """Solve Lx = b by forward substitution, for wide lower triangular L.

    Parameters
    ----------
    L : array_like, shape (m, n), n >= m
        Lower triangular matrix. Entries above the diagonal are assumed
        to be zero and are never read.
    b : array_like, shape (m, 1)
        Right-hand side, as a column vector.
    tol : float, default 1e-10
        Threshold below which a diagonal entry of L is treated as zero.

    Returns
    -------
    ndarray, shape (n, 1)
        The solution x, as a column vector.

    Raises
    ------
    ValueError
        If L is not wide (n < m), or if the system is inconsistent.

    Notes
    -----
    The system is underdetermined when n > m. The free variables
    x[m:] are set to 0, so the returned solution is the one supported on
    the first m coordinates. The same convention applies to any x[k] with
    L[k, k] ~ 0 whose equation is still consistent.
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

###################################
# TRIDIAGONAL ALGORITHMS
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

def matmul_tridiagonal_rows(L, M, U, B):
    """Compute T @ B, where T is the n x n tridiagonal matrix defined by
    its three diagonals.

    The matrix T is never built, so the cost is O(n * m) rather than
    O(n^2 * m).

    Parameters
    ----------
    L : array_like, shape (n-1,)
        Sub-diagonal:   L[i] = T[i+1, i]
    M : array_like, shape (n,)
        Main diagonal:  M[i] = T[i, i]
    U : array_like, shape (n-1,)
        Super-diagonal: U[i] = T[i, i+1]
    B : array_like, shape (n,) or (n, m)
        The tridiagonal matrix acts on axis 0 of B.

    Returns
    -------
    ndarray, same shape as B
        Row i of the result is
        L[i-1] * B[i-1] + M[i] * B[i] + U[i] * B[i+1],
        with terms that fall outside the matrix omitted.

    Raises
    ------
    ValueError
        If the lengths of L, M, U, and B are inconsistent.

    Notes
    -----
    L, M, and U are plain 1D vectors; each holds one value per row of B,
    so there is only one sensible way to apply them and no reshaping is
    needed on the caller's side. A 1D B is treated as a single column.
    """

    B = np.asarray(B)
    shape = (-1,) + (1,) * (B.ndim - 1) # either (-1,1) or (-1,), the latter will leave vec as is and the former wraps vec entries
    L, M, U = (np.asarray(x).reshape(shape) for x in (L, M, U)) # does the reshaping

    C = (M * B).astype(np.result_type(L, M, U, B), copy=False) # allows the handling of complex data type
    C[1:] += L * B[:-1] # broadcasting
    C[:-1] += U * B[1:]
    return C

def solve_tridiagonal(L, M, U, b, tol=10e-10):
    """Solve Tx = b, where T is a square tridiagonal matrix.

    Parameters
    ----------
    L : array_like, shape (n-1,)
        Sub-diagonal:   L[i] = T[i+1, i]
    M : array_like, shape (n,)
        Main diagonal:  M[i] = T[i, i]
    U : array_like, shape (n-1,)
        Super-diagonal: U[i] = T[i, i+1]
    b : array_like, shape (n, 1)
        Right-hand side, as a column vector.

    Returns
    -------
    ndarray, shape (n, 1)
        The solution x, as a column vector.

    Raises
    ------
    ValueError
        If the system is inconsistent.

    Notes
    -----
    Current implementation requires the entries of M to be all non-zero.
    #FIXME Future work should add pivoting to allow for non-zero entries in M
    """
    L, M, U, x = map(lambda a: np.array(a, dtype=float), (L, M, U, b))

    n = M.shape[0]

    # Forward step, eliminate sub-diagonal entries
    for i in range(n - 1):
        if abs(M[i]) < tol:
            raise ValueError("Zero-like entries detected in M, unable to proceed with current implementation")

        # normalize row i
        U[i] = U[i] / M[i]
        x[i] = x[i] / M[i]
        M[i] = 1

        # row i+1 -= L[i] * row i
        M[i + 1] = M[i + 1] - L[i] * U[i]
        x[i + 1] = x[i + 1] - L[i] * x[i]
        L[i] = 0

    # Last row has no U entry, but it still needs to be normalized
    if abs(M[n - 1]) < tol:
        raise ValueError("Zero-like entries detected in M, unable to proceed with current implementation")
    x[n - 1] = x[n - 1] / M[n - 1]
    M[n - 1] = 1

    # Backward step, eliminate super-diagonal entries
    for i in range(n - 2, -1, -1):
        # row i -= U[i] * row i+1
        x[i] = x[i] - U[i] * x[i + 1]
        U[i] = 0

    return x

def cholesky_tridiagonal(L, M):
    """Cholesky factorization B = F F' of a symmetric positive definite
    tridiagonal matrix.

    Parameters
    ----------
    L : array_like, shape (n-1,)
        Sub-diagonal of B (equal to the super-diagonal, since B is
        symmetric):  L[i] = B[i+1, i] = B[i, i+1]
    M : array_like, shape (n,)
        Main diagonal of B:  M[i] = B[i, i]

    Returns
    -------
    LF : ndarray, shape (n-1,)
        Sub-diagonal of F:  LF[i] = F[i+1, i]
    MF : ndarray, shape (n,)
        Main diagonal of F:  MF[i] = F[i, i]

    Raises
    ------
    ValueError
        If a non-positive pivot is encountered, meaning B is not
        positive definite.

    Notes
    -----
    F is lower bidiagonal, so only two arrays are needed to store it.
    The recurrences are

        MF[0]   = sqrt(M[0])
        LF[i-1] = L[i-1] / MF[i-1]
        MF[i]   = sqrt(M[i] - LF[i-1]**2)

    The cost is O(n) in time and memory. Symmetry is assumed, not
    checked: only L (not the super-diagonal) is read.
    """
    L = np.asarray(L, dtype=float)
    M = np.asarray(M, dtype=float)
    n = M.shape[0]

    MF = np.zeros(n)
    LF = np.zeros(n - 1)

    if M[0] <= 0:
        raise ValueError("Matrix is not positive definite (non-positive pivot at row 0)")
    MF[0] = np.sqrt(M[0])

    for i in range(1, n):
        LF[i - 1] = L[i - 1] / MF[i - 1]
        pivot = M[i] - LF[i - 1] ** 2
        if pivot <= 0:
            raise ValueError(f"Matrix is not positive definite (non-positive pivot at row {i})")
        MF[i] = np.sqrt(pivot)

    return LF, MF


def matmul_cholesky_factor(LF, MF, v):
    """Compute F v, where F is a lower bidiagonal Cholesky factor.

    Parameters
    ----------
    LF : array_like, shape (n-1,)
        Sub-diagonal of F:  LF[i] = F[i+1, i]
    MF : array_like, shape (n,)
        Main diagonal of F:  MF[i] = F[i, i]
    v : array_like, shape (n,)
        Vector to multiply.

    Returns
    -------
    ndarray, shape (n,)
        The product F v, where
        (F v)[i] = MF[i] * v[i] + LF[i-1] * v[i-1].

    Notes
    -----
    F is never formed, so the cost is O(n).
    """
    v = np.asarray(v, dtype=float)
    out = MF * v
    out[1:] += LF * v[:-1]
    return out


def matmul_cholesky_factor_transpose(LF, MF, v):
    """Compute F' v, where F is a lower bidiagonal Cholesky factor.

    Parameters
    ----------
    LF : array_like, shape (n-1,)
        Sub-diagonal of F (which is the super-diagonal of F').
    MF : array_like, shape (n,)
        Main diagonal of F.
    v : array_like, shape (n,)
        Vector to multiply.

    Returns
    -------
    ndarray, shape (n,)
        The product F' v, where
        (F' v)[i] = MF[i] * v[i] + LF[i] * v[i+1].

    Notes
    -----
    F' is upper bidiagonal. Neither F nor F' is formed, so the cost is
    O(n).
    """
    v = np.asarray(v, dtype=float)
    out = MF * v
    out[:-1] += LF * v[1:]
    return out


def solve_cholesky_factor(LF, MF, b):
    """Solve F x = b by forward substitution, where F is a lower
    bidiagonal Cholesky factor.

    Parameters
    ----------
    LF : array_like, shape (n-1,)
        Sub-diagonal of F.
    MF : array_like, shape (n,)
        Main diagonal of F. Must be non-zero (guaranteed when F comes
        from cholesky_tridiagonal).
    b : array_like, shape (n,)
        Right-hand side.

    Returns
    -------
    ndarray, shape (n,)
        The solution x = F^-1 b.

    Notes
    -----
    Costs O(n); F^-1 is never formed.
    """
    b = np.asarray(b, dtype=float)
    n = len(MF)
    x = np.zeros(n)
    x[0] = b[0] / MF[0]
    for i in range(1, n):
        x[i] = (b[i] - LF[i - 1] * x[i - 1]) / MF[i]
    return x


def solve_cholesky_factor_transpose(LF, MF, b):
    """Solve F' x = b by back substitution, where F is a lower
    bidiagonal Cholesky factor.

    Parameters
    ----------
    LF : array_like, shape (n-1,)
        Sub-diagonal of F (the super-diagonal of F').
    MF : array_like, shape (n,)
        Main diagonal of F. Must be non-zero (guaranteed when F comes
        from cholesky_tridiagonal).
    b : array_like, shape (n,)
        Right-hand side.

    Returns
    -------
    ndarray, shape (n,)
        The solution x = F'^-1 b.

    Notes
    -----
    Costs O(n); F'^-1 is never formed.
    """
    b = np.asarray(b, dtype=float)
    n = len(MF)
    x = np.zeros(n)
    x[-1] = b[-1] / MF[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (b[i] - LF[i] * x[i + 1]) / MF[i]
    return x

def solve_cholesky_tridiagonal(L, M, b):
    """Solve B x = b for a symmetric positive definite tridiagonal B,
    using its Cholesky factorization.

    Parameters
    ----------
    L : array_like, shape (n-1,)
        Sub-diagonal of B (equal to its super-diagonal).
    M : array_like, shape (n,)
        Main diagonal of B.
    b : array_like, shape (n,)
        Right-hand side.

    Returns
    -------
    ndarray, shape (n,)
        The solution x.

    Notes
    -----
    Factors B = F F', then solves F y = b followed by F' x = y.
    If you solve with the same B many times, call cholesky_tridiagonal
    once and reuse LF, MF with the two triangular solvers instead.
    """
    LF, MF = cholesky_tridiagonal(L, M)
    y = solve_cholesky_factor(LF, MF, b)
    return solve_cholesky_factor_transpose(LF, MF, y)

def qr_tridiagonal_givens(L, M, U):
    """QR of a tridiagonal matrix T from its diagonals.
    
    Parameters
    ----------
    L : array_like, shape (n-1,)
        Sub-diagonal of T.
    M : array_like, shape (n,1)
        Main-diagonal of T.
    U : array_like, shape(n-1,)
        Super-diagonal of T.
    
    Returns
    -------
    Q : ndarray, shape (n,n)
        Upper Hessenberg matrix
    R : ndarray, shape (n,n)
        Upper triagonal matrix with bandwidth
    
    Notes
    -----
    Costs O(n^2); speedup possible by utilizing structures of
    tridiagonal matrix T and Givens rotators.
    """
    L, M, U = (np.asarray(v, dtype=float) for v in (L, M, U))
    n = len(M)
    r0, r1, r2 = np.empty(n), np.empty(n - 1), np.zeros(max(n - 2, 0))
    Q = np.eye(n)

    a, b = M[0], U[0]          # active row k: entries at columns k, k+1
    for k in range(n - 1):
        r = np.hypot(a, L[k])
        c, s = (a / r, -L[k] / r) if r else (1.0, 0.0)

        r0[k] = r
        r1[k] = c * b - s * M[k + 1]
        a_next = s * b + c * M[k + 1]
        if k < n - 2:
            r2[k] = -s * U[k + 1]
            b = c * U[k + 1]
        a = a_next

        qk, qk1 = Q[:k + 2, k].copy(), Q[:k + 2, k + 1].copy()
        Q[:k + 2, k] = c * qk - s * qk1
        Q[:k + 2, k + 1] = s * qk + c * qk1
    r0[-1] = a

    R = np.diag(r0) + np.diag(r1, 1) + np.diag(r2, 2)
    return Q, R
