"""
Linear programming solver using the revised simplex algorithm.

This module implements a two-phase revised simplex method for solving linear
programming problems. It includes monitor() calls at strategic points to allow
an LLM agent to intervene and guide the optimization process.

Example:
    A = [[1, 1], [1, 0], [0, 1]]
    b = [4, 2, 3]
    c = [3, 2]
    x = simplex(A, b, c)  # Solves: max c^T x s.t. A x <= b, x >= 0
"""

import numpy as np
from mps_utils import mps_to_Abc

FEASIBILITY_TOL = 1e-8
NUMERICAL_TOL = 1e-10
DEFAULT_MAX_ITER = 10_000


class _SharedNamespace:
    """Fallback namespace when shared is not provided by agent system."""
    pass


def _get_shared():
    """
    Get the shared namespace, or create a fallback if not available.
    
    Returns:
        The 'shared' namespace if running under agent intervention system,
        otherwise returns a fallback _SharedNamespace instance.
        
    This allows the code to run both standalone and under agent monitoring.
    """
    try:
        return shared
    except NameError:
        return _SharedNamespace()


def revised_simplex_core(M, rhs, cost, basis, max_iter, tol, allowed_enter=None):
    """
    Core revised simplex algorithm for linear programming.

    Solves the equality-constrained LP:
        maximize cost^T z
        subject to M z = rhs, z >= 0

    Uses the revised simplex method with explicit basis inverse computation.
    Includes monitor() calls for agent intervention at key decision points.

    Args:
        M: Constraint matrix (m x N)
        rhs: Right-hand side vector (m,)
        cost: Cost vector (N,)
        basis: Initial basis indices giving a feasible basic feasible solution
        max_iter: Maximum number of iterations
        tol: Numerical tolerance
        allowed_enter: Boolean mask of columns allowed to enter (default: all)

    Returns:
        status: "optimal" or "unbounded"
        basis: Final basis indices
        z: Solution vector (or None if unbounded)
        value: Objective value (or np.inf if unbounded)
        
    Raises:
        RuntimeError: If basis loses feasibility or iteration limit exceeded
    """
    m, N = M.shape
    basis = basis.copy()

    if allowed_enter is None:
        allowed_enter = np.ones(N, dtype=bool)
    else:
        allowed_enter = np.asarray(allowed_enter, dtype=bool).copy()

    shared_ns = _get_shared()
    shared_ns.M = M
    shared_ns.rhs = rhs
    shared_ns.cost = cost
    shared_ns.basis = basis
    shared_ns.max_iter = max_iter
    shared_ns.tol = tol
    shared_ns.allowed_enter = allowed_enter

    for iteration in range(max_iter):
        # Main simplex iteration loop
        shared_ns.iteration = iteration
        # Extract basis matrix from constraint matrix
        shared_ns.B = shared_ns.M[:, shared_ns.basis]

        # Compute basis inverse
        try:
            shared_ns.B_inv = np.linalg.inv(shared_ns.B)
        except np.linalg.LinAlgError:
            return "unbounded", shared_ns.basis, None, np.inf

        # Compute basic feasible solution
        shared_ns.xB = shared_ns.B_inv @ shared_ns.rhs
        if np.any(shared_ns.xB < -FEASIBILITY_TOL):
            raise RuntimeError("Internal error: basis lost feasibility.")

        # Compute dual variables and reduced costs
        shared_ns.y = np.linalg.solve(shared_ns.B.T, shared_ns.cost[shared_ns.basis])
        shared_ns.reduced = shared_ns.cost - shared_ns.M.T @ shared_ns.y

        # Identify candidate columns for entering the basis
        shared_ns.candidates = shared_ns.allowed_enter.copy()
        shared_ns.candidates[shared_ns.basis] = False

        # Monitor point: after computing reduced costs
        try:
            monitor()
        except NameError:
            pass

        # Select entering variable (most positive reduced cost)
        shared_ns.entering = -1
        shared_ns.best_rc = shared_ns.tol
        for j in range(N):
            if shared_ns.candidates[j] and shared_ns.reduced[j] > shared_ns.best_rc:
                shared_ns.best_rc = shared_ns.reduced[j]
                shared_ns.entering = j

        # Monitor point: after selecting entering variable
        try:
            monitor()
        except NameError:
            pass

        # Optimality check: if no improving column found, we have optimal solution
        if shared_ns.entering == -1:
            z = np.zeros(N, dtype=float)
            z[shared_ns.basis] = shared_ns.xB
            return "optimal", shared_ns.basis, z, shared_ns.cost @ z

        # Compute direction vector for entering variable
        shared_ns.d = shared_ns.B_inv @ shared_ns.M[:, shared_ns.entering]

        # Unboundedness check: if direction is non-positive, problem is unbounded
        if np.all(shared_ns.d <= shared_ns.tol):
            return "unbounded", shared_ns.basis, None, np.inf

        # Compute step ratios for minimum ratio test
        shared_ns.ratios = np.full(m, np.inf)
        for i in range(m):
            if shared_ns.d[i] > shared_ns.tol:
                shared_ns.ratios[i] = shared_ns.xB[i] / shared_ns.d[i]

        # Monitor point: after computing step ratios
        try:
            monitor()
        except NameError:
            pass

        # Select leaving variable (minimum ratio)
        leaving_row = np.argmin(shared_ns.ratios)
        if not np.isfinite(shared_ns.ratios[leaving_row]):
            return "unbounded", shared_ns.basis, None, np.inf

        # Perform basis pivot
        shared_ns.basis[leaving_row] = shared_ns.entering

    raise RuntimeError(f"Simplex exceeded iteration limit ({max_iter}).")

def simplex(A, b, c):
    """
    Two-phase revised simplex algorithm for linear programming.

    Solves the standard LP problem:
        maximize    c^T x
        subject to  A x <= b
                    x >= 0

    Uses a two-phase approach:
    - Phase I: Find an initial feasible basic solution using artificial variables
    - Phase II: Optimize the original objective function

    Args:
        A: Constraint matrix (m x n)
        b: Right-hand side vector (m,)
        c: Cost vector (n,)

    Returns:
        x_opt: Solution vector if optimal
        np.inf: If the problem is unbounded
        -np.inf: If the problem is infeasible
        
    Raises:
        ValueError: If input dimensions are incompatible
    """
    b = b.reshape(-1)
    c = c.reshape(-1)

    m, n = A.shape
    if b.shape[0] != m or c.shape[0] != n:
        raise ValueError("Incompatible dimensions.")

    tol = NUMERICAL_TOL
    max_iter = DEFAULT_MAX_ITER

    # Phase I: Find initial feasible solution
    M, rhs, basis, artificial_cols = _build_phase1_system(A, b, n, m)

    status, basis, z, val = revised_simplex_core(M, rhs, _build_phase1_cost(M, n, m), basis, max_iter, tol)

    # Check if Phase I found a feasible solution
    if status == "unbounded" or val < -FEASIBILITY_TOL:
        return -np.inf

    # Remove artificial variables from basis if possible
    _pivot_out_artificial_variables(M, basis, n, m, tol)

    # Phase II: Optimize original objective
    N = M.shape[1]
    allowed_enter = np.ones(N, dtype=bool)
    allowed_enter[n + m:] = False

    phase2_cost = np.zeros(M.shape[1], dtype=float)
    phase2_cost[:n] = c

    status, basis, z, val = revised_simplex_core(
        M, rhs, phase2_cost, basis, max_iter, tol, allowed_enter=allowed_enter
    )

    if status == "unbounded":
        return np.inf

    # Extract solution for original variables and clean up numerical noise
    x = z[:n]
    x[np.abs(x) < tol] = 0.0

    return x


def _build_phase1_system(A, b, n, m):
    """
    Build the Phase I equality system with slack and artificial variables.
    
    Converts the inequality system A x <= b into an equality system by:
    - Adding slack variables for non-negative RHS constraints
    - Adding artificial variables for negative RHS constraints
    
    Args:
        A: Original constraint matrix (m x n)
        b: Original RHS vector (m,)
        n: Number of original variables
        m: Number of constraints
        
    Returns:
        M: Extended constraint matrix (m x (n + m + m))
        rhs: Modified RHS vector (all non-negative)
        basis: Initial basis indices (all slack/artificial variables)
        artificial_cols: Indices of artificial variable columns
    """
    M = np.zeros((m, n + m + m), dtype=float)
    rhs = np.abs(b).astype(float)
    basis = np.empty(m, dtype=int)
    artificial_cols = []

    for i in range(m):
        if b[i] >= 0:
            M[i, :n] = A[i]
            M[i, n + i] = 1.0
            basis[i] = n + i
        else:
            M[i, :n] = -A[i]
            M[i, n + i] = -1.0
            M[i, n + m + i] = 1.0
            basis[i] = n + m + i
            artificial_cols.append(n + m + i)

    return M, rhs, basis, np.array(artificial_cols, dtype=int)


def _build_phase1_cost(M, n, m):
    """
    Build the Phase I objective: minimize sum of artificial variables.
    
    Args:
        M: Extended constraint matrix (m x (n + m + m))
        n: Number of original variables
        m: Number of constraints
        
    Returns:
        phase1_cost: Cost vector with -1 for artificial variables, 0 elsewhere
        
    Note: Negative coefficients because we maximize in the solver.
    """
    phase1_cost = np.zeros(M.shape[1], dtype=float)
    phase1_cost[n + m:] = -1.0
    return phase1_cost


def _pivot_out_artificial_variables(M, basis, n, m, tol):
    """
    Attempt to pivot artificial variables out of the basis.
    
    After Phase I, artificial variables should have zero value. This function
    tries to replace them in the basis with original or slack variables to
    ensure a valid Phase II starting point.
    
    Args:
        M: Extended constraint matrix
        basis: Current basis indices (modified in-place)
        n: Number of original variables
        m: Number of constraints
        tol: Numerical tolerance for checking non-zero pivot elements
    """
    for row in range(m):
        if basis[row] >= n + m:
            B = M[:, basis]
            B_inv = np.linalg.inv(B)
            for j in range(n + m):
                if j in basis:
                    continue
                d = B_inv @ M[:, j]
                if abs(d[row]) > tol:
                    basis[row] = j
                    break

if __name__ == "__main__":
    A, b, c = mps_to_Abc("rail507.mps")
    simplex(A, b, c)
