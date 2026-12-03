### MATRIX OPERATIONS ###

def sign(x):
    """Returns the sign of the first element of a vector. x is a vector"""
    if x[0] >= 0:
        return 1
    return -1

def matmul_rows(A, B):
    """Matrix multiplication of A (m x p) and B (p x n)."""
    m, p, n = len(A), len(B), len(B[0])
    assert len(A[0]) == p, "Incompatible dimensions"

    return [[sum(A[i][k] * B[k][j] for k in range(p)) for j in range(n)]
            for i in range(m)]

def transpose(M):
    """Transpose of M where M is a matrix"""
    return [list(col) for col in zip(*M)]

def dot(u, v):
    """Dot product of two vectors of the same dimension. u and v are vectors."""

    assert len(u) == len(v), "Vectors must be of same dimension"
    return sum(x * y for x, y in zip(u, v))

def add(u,v):
    """Add two vectors of the same dimension. u and v are vectors."""
    
    assert len(u) == len(v), "Vectors must be of same dimension"
    return [x + y for x, y in zip(u, v)]

def scalar_multiply(c, v):
    """Multiply a scalar by a vector. c is a constant and v is a vector."""

    return [c * x for x in v]

def orthogonal_complement_vector(Q, m):
    """Unit vector in R^m orthogonal to every vector in Q (requires len(Q) < m).

    Tries each standard basis vector, projects out span(Q) (twice, for
    stability), and keeps the candidate with the largest leftover norm.
    """
    best, best_norm = None, 0.0
    for k in range(m):
        u = [0.0] * m
        u[k] = 1.0
        for _ in range(2):
            for q in Q:
                u = add(u, scalar_multiply(-dot(q, u), q))
        norm = dot(u, u) ** 0.5
        if norm > best_norm:
            best, best_norm = u, norm
    return scalar_multiply(1 / best_norm, best)

### HELPER FUNCTIONS ###

def show(M, transpose_it=False, decimals=3):
    """Print a matrix (list of rows) neatly, rounded to the given decimals.

    If transpose_it is True, the matrix is displayed transposed. Use this to
    display a list of column vectors (like A) as the matrix it represents.
    """
    if transpose_it:
        M = [[M[i][j] for i in range(len(M))] for j in range(len(M[0]))]

    cells = []
    for row in M:
        cells.append([f"{round(x, decimals) + 0.0:.{decimals}f}" for x in row])

    width = max(len(c) for row in cells for c in row)

    for row in cells:
        print("[ " + "  ".join(c.rjust(width) for c in row) + " ]")
    
def generate_hilbert_matrix(n):
    """Generates an n x n Hilbert matrix using standard Python lists."""
    hilbert_matrix = []
    for i in range(n):
        row = []
        for j in range(n):
            # Element at row i, column j is 1 / (i + j + 1)
            row.append(1.0 / (i + j + 1))
        hilbert_matrix.append(row)
    return hilbert_matrix

### ORTHOGONALIZATION ALGORITHMS ###


def qr_classical_gram_schmidt(A, tol=1e-10):
    """Full QR via classical Gram-Schmidt.

    A is an m x n matrix stored as a list of rows.
    Returns (Q, R), both as lists of rows:
      Q - m x m orthogonal matrix
      R - m x n upper triangular matrix
    """
    m, n = len(A), len(A[0])

    Q = []  # columns of Q
    R = [[0.0] * n for _ in range(m)]

    for j in range(n):
        aj = [A[t][j] for t in range(m)]  # column j of A
        vj = list(aj)

        # Classical GS: every projection coefficient uses the ORIGINAL column
        for i in range(len(Q)):
            rij = dot(Q[i], aj)
            R[i][j] = rij
            vj = add(vj, scalar_multiply(-rij, Q[i]))

        if len(Q) < m:
            normj = dot(vj, vj) ** 0.5
            scalej = dot(aj, aj) ** 0.5

            if scalej > 0 and normj > tol * scalej:
                R[len(Q)][j] = normj
                Q.append(scalar_multiply(1 / normj, vj))
            else:
                # Dependent (or zero) column: R[j][j] stays 0, but we still
                # need a new orthonormal direction to keep Q on track.
                Q.append(orthogonal_complement_vector(Q, m))

    # If n < m, complete Q to a full m x m orthogonal matrix
    while len(Q) < m:
        Q.append(orthogonal_complement_vector(Q, m))

    return transpose(Q), R

def qr_modified_gram_schmidt(A, tol=1e-10):
    """Full QR via modified Gram-Schmidt.

    A is an m x n matrix stored as a list of rows.
    Returns (Q, R), both as lists of rows:
      Q - m x m orthogonal matrix
      R - m x n upper triangular matrix
    """
    m, n = len(A), len(A[0])

    V = [[A[t][j] for t in range(m)] for j in range(n)]
    scales = [dot(v, v) ** 0.5 for v in V]
    Q = []
    R = [[0.0] * n for _ in range(m)]

    for i in range(min(m, n)):
        rii = dot(V[i], V[i]) ** 0.5

        if scales[i] > 0 and rii > tol * scales[i]:
            qi = scalar_multiply(1 / rii, V[i])
            R[i][i] = rii
        else:
            qi = orthogonal_complement_vector(Q, m)
        Q.append(qi)

        for j in range(i + 1, n):
            R[i][j] = dot(qi, V[j])
            V[j] = add(V[j], scalar_multiply(-R[i][j], qi))

    # Complete Q to a full m x m orthogonal matrix if n < m
    while len(Q) < m:
        Q.append(orthogonal_complement_vector(Q, m))

    return transpose(Q), R


def qr_householder_transform(A, tol=1e-10):
    """Full QR via Householder reflections.

    A is an m x n matrix stored as a list of rows.
    Returns (Q, R), both as lists of rows:
      Q - m x m orthogonal matrix
      R - m x n upper triangular matrix
    """
    m, n = len(A), len(A[0])

    R = [[float(a) for a in row] for row in A]
    Q = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]

    scale = max((abs(a) for row in R for a in row), default=0.0) or 1.0

    for k in range(min(m - 1, n)):
        x = [R[t][k] for t in range(k, m)]     # column k, from the diagonal down
        xnorm = dot(x, x) ** 0.5

        # Column already (numerically) zero below the diagonal!
        if xnorm <= tol * scale:
            continue

        alpha = xnorm if x[0] >= 0 else -xnorm
        v = list(x)
        v[0] += alpha
        v = scalar_multiply(1 / dot(v, v) ** 0.5, v)

        for j in range(k, n):
            w = sum(v[i] * R[k + i][j] for i in range(len(v)))
            for i in range(len(v)):
                R[k + i][j] -= 2 * v[i] * w

        for r in range(m):
            w = sum(Q[r][k + i] * v[i] for i in range(len(v)))
            for i in range(len(v)):
                Q[r][k + i] -= 2 * w * v[i]

    # Below-diagonal entries are rounding noise (or exact zeros); clean them up.
    for i in range(m):
        for j in range(min(i, n)):
            R[i][j] = 0.0

    # Normalize signs so that diag(R) >= 0.
    # A = Q R = (Q D)(D R) with D = diag(±1), so flip row i of R and column i of Q.
    for i in range(min(m, n)):
        if R[i][i] < 0:
            for j in range(i, n):
                R[i][j] = -R[i][j]
            for r in range(m):
                Q[r][i] = -Q[r][i]

    return Q, R

def tall_upper_triangular_solver(U, b, tol=1e-10):
    """Solve Ux = b by back-substitution, U an m x n upper triangular matrix, m >= n.

    U - m x n list of lists (entries below the diagonal assumed zero)
    b - unsqueezed m x 1 column vector, i.e. [[b1], [b2], ..., [bm]]
    Returns x as an n x 1 column vector, i.e. [[x1], ..., [xn]].
    Raises ValueError if U is not tall or the system is inconsistent.
    """
    m, n = len(U), len(U[0])
    if m < n:
        raise ValueError("U must be a tall matrix (m >= n)")

    # Rows n..m-1 of U are zero, so b must vanish there
    if any(abs(b[i][0]) > tol for i in range(n, m)):
        raise ValueError("System is inconsistent, no solution exists.")

    x = [[0.0] for _ in range(n)]
    for k in range(n - 1, -1, -1):
        residual = b[k][0] - sum(U[k][i] * x[i][0] for i in range(k + 1, n))
        if abs(U[k][k]) < tol:
            if abs(residual) > tol:
                raise ValueError("System is inconsistent, no solution exists.")

        else:
            x[k][0] = residual / U[k][k]

    return x

def wide_lower_triangular_solver(L, b, tol=1e-10):
    """Solve Lx = b by forward substitution, L an m x n lower triangular matrix, n >= m.

    L - m x n list of lists (entries above the diagonal assumed zero)
    b - m x 1 column vector, i.e. [[b1], [b2], ..., [bm]]
    Returns x as an n x 1 column vector, i.e. [[x1], ..., [xn]].
    Raises ValueError if L is not wide or the system is inconsistent.
    """
    m, n = len(L), len(L[0])
    if n < m:
        raise ValueError("L must be a wide matrix (n >= m)")

    x = [[0.0] for _ in range(n)]
    for k in range(m):
        residual = b[k][0] - sum(L[k][i] * x[i][0] for i in range(k))
        if abs(L[k][k]) < tol:
            if abs(residual) > tol:
                raise ValueError("System is inconsistent, no solution exists.")

        else:
            x[k][0] = residual / L[k][k]

    return x


def solve_tridiagonal(T, b, tol=1e-10):
    """Solve the system Tx = b where T is assumed to be a square tridiagonal matrix

    T - nxn list of lists
    b - nx1 column vectoe, i.e. [[b1], [b2], ..., [bn]]
    Returns x as a nx1 column vector
    Raises ValueError if system is inconsistent
    """