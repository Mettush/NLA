### IMPORTS ###
from fractions import Fraction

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

    # C11: sum k : A[0][k] * B[k][0] : A[0][k] is row 1 of A and B[k][0] is the first element of row k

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


### MAIN INTERFACE ###
 
ALGORITHMS = {
    "CGS": ("Classical Gram-Schmidt", qr_classical_gram_schmidt),
    "MGS": ("Modified Gram-Schmidt", qr_modified_gram_schmidt),
    "HH":  ("Householder Reflections", qr_householder_transform),
}
 
EXAMPLES = {
    "1": ("Well-conditioned 3 x 2", [[1, 1], [1, 0], [0, 1]]),
    "2": ("Square 3 x 3", [[12, -51, 4], [6, 167, -68], [-4, 24, -41]]),
    "3": ("Rank-deficient 3 x 2", [[1, 2], [1, 2], [0, 0]]),
    "4": ("Wide 2 x 3", [[1, 2, 3], [4, 5, 6]]),
    "5": ("Hilbert 5 x 5 (ill-conditioned)",
          [[1 / (i + j + 1) for j in range(5)] for i in range(5)]),
}
 
WIDTH = 60
 
 
def banner(text):
    print("\n" + "=" * WIDTH)
    print(text.center(WIDTH))
    print("=" * WIDTH)
 
 
def section(text):
    print("\n" + text)
    print("-" * len(text))
 
 
def parse_number(tok):
    """Parse '2', '-1.5', '1e-3' or a fraction like '3/4' into a float."""
    try:
        return float(tok)
    except ValueError:
        return float(Fraction(tok))   # raises ValueError if not a number
 
 
def read_matrix():
    """Read a matrix row by row. Blank line finishes; 'q' cancels."""
    print("\nEnter the matrix one row per line, numbers separated by spaces")
    print("or commas (fractions like 3/4 are fine).")
    print("Press Enter on an empty line when done, or type 'q' to cancel.\n")
 
    rows = []
    while True:
        line = input(f"  row {len(rows) + 1} > ").strip()
 
        if line.lower() in ("q", "quit", "cancel"):
            return None
        if not line:
            if rows:
                return rows
            print("  Please enter at least one row.")
            continue
 
        try:
            vals = [parse_number(t) for t in line.replace(",", " ").split()]
        except (ValueError, ZeroDivisionError):
            print("  Couldn't read that row. Use numbers only.")
            continue
 
        if rows and len(vals) != len(rows[0]):
            print(f"  Every row needs {len(rows[0])} entries, but you gave {len(vals)}.")
            continue
 
        rows.append(vals)
 
 
def verify(A, Q, R):
    """Return (orthogonality error, reconstruction error, triangularity error)."""
    m, n = len(A), len(A[0])
 
    QtQ = matmul_rows(transpose(Q), Q)
    orth = max(abs(QtQ[i][j] - (1.0 if i == j else 0.0))
               for i in range(m) for j in range(m))
 
    QR = matmul_rows(Q, R)
    recon = max(abs(QR[i][j] - A[i][j]) for i in range(m) for j in range(n))
 
    tri = max((abs(R[i][j]) for i in range(m) for j in range(min(i, n))),
              default=0.0)
    return orth, recon, tri
 
 
def status(err, limit=1e-8):
    return "PASS" if err < limit else "FAIL"
 
 
def run_algorithm(key, A, decimals):
    name, func = ALGORITHMS[key]
    banner(name)
 
    try:
        Q, R = func(A)
    except Exception as e:   # keep the menu alive on unexpected failures
        print(f"The algorithm raised an error: {type(e).__name__}: {e}")
        return None
 
    section(f"Q  ({len(Q)} x {len(Q[0])})")
    show(Q, decimals=decimals)
    section(f"R  ({len(R)} x {len(R[0])})")
    show(R, decimals=decimals)
 
    orth, recon, tri = verify(A, Q, R)
    section("Checks")
    print(f"  max |Q^T Q - I|        = {orth:9.2e}   {status(orth)}")
    print(f"  max |Q R - A|          = {recon:9.2e}   {status(recon)}")
    print(f"  max |below-diag of R|  = {tri:9.2e}   {status(tri)}")
    return orth, recon, tri
 
 
def compare_all(A, decimals):
    banner("Comparison of all methods")
    print(f"Matrix is {len(A)} x {len(A[0])}\n")
 
    header = f"{'Method':<26}{'|Q^TQ - I|':>13}{'|QR - A|':>13}"
    print(header)
    print("-" * len(header))
 
    for key, (name, func) in ALGORITHMS.items():
        try:
            Q, R = func(A)
            orth, recon, _ = verify(A, Q, R)
            print(f"{name:<26}{orth:>13.2e}{recon:>13.2e}")
        except Exception as e:
            print(f"{name:<26}  error: {type(e).__name__}: {e}")
 
 
def pick_example():
    section("Example matrices")
    for k, (label, M) in EXAMPLES.items():
        print(f"  {k}. {label}")
    choice = input("\nChoose an example (or Enter to cancel): ").strip()
    if choice in EXAMPLES:
        return [list(map(float, row)) for row in EXAMPLES[choice][1]]
    return None
 
 
def current_matrix_line(A):
    if A is None:
        return "Current matrix: (none loaded)"
    return f"Current matrix: {len(A)} x {len(A[0])}"
 
 
def need_matrix(A):
    if A is None:
        print("\nNo matrix loaded yet. Use option 1 or 2 first.")
        return False
    return True
 
 
def main():
    A = None
    decimals = 3
 
    banner("QR FACTORIZATION LAB  -  HW3")
 
    while True:
        print("\n" + current_matrix_line(A))
        print("""
  Matrix
    1. Enter a matrix
    2. Load an example matrix
    3. Show current matrix
 
  Factorize
    4. Classical Gram-Schmidt
    5. Modified Gram-Schmidt
    6. Householder reflections
    7. Run all and compare
 
  Other
    8. Set display precision (now: {d} decimals)
    9. Exit
""".format(d=decimals))
 
        choice = input("Enter your choice (1-9): ").strip()
 
        if choice == "1":
            M = read_matrix()
            if M is not None:
                A = M
                section("Matrix loaded")
                show(A, decimals=decimals)
            else:
                print("Cancelled.")
 
        elif choice == "2":
            M = pick_example()
            if M is not None:
                A = M
                section("Matrix loaded")
                show(A, decimals=decimals)
 
        elif choice == "3":
            if need_matrix(A):
                section(f"A  ({len(A)} x {len(A[0])})")
                show(A, decimals=decimals)
 
        elif choice in ("4", "5", "6"):
            if need_matrix(A):
                key = {"4": "CGS", "5": "MGS", "6": "HH"}[choice]
                run_algorithm(key, A, decimals)
 
        elif choice == "7":
            if need_matrix(A):
                compare_all(A, decimals)
 
        elif choice == "8":
            raw = input("Decimals to display (0-12): ").strip()
            if raw.isdigit() and 0 <= int(raw) <= 12:
                decimals = int(raw)
                print(f"Now showing {decimals} decimals.")
            else:
                print("Please enter a whole number from 0 to 12.")
 
        elif choice == "9":
            print("\nExiting the program. Goodbye!")
            break
 
        else:
            print("Invalid choice. Please enter a number from 1 to 9.")
 
        input("\nPress Enter to continue...")
 
 
if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n\nExiting the program. Goodbye!")