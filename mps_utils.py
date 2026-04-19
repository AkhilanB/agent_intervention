import numpy as np
from scipy import sparse

def mps_to_Abc(filename, dense=True):
    """
    Read an MPS file and convert it to

        max c^T x
        s.t. A x <= b
             x >= 0

    Parameters
    ----------
    filename : str
        Path to the MPS file.
    dense : bool, default=False
        If True, return A as a dense numpy array.
        If False, return A as a scipy.sparse.csr_matrix.

    Returns
    -------
    A : np.ndarray, shape (m, n)
    b : np.ndarray, shape (m,)
    c : np.ndarray, shape (n,)

    Notes
    -----
    Requires:
        pip install highspy scipy numpy

    This function transforms general bounded variables into nonnegative variables.
    In particular:
      - if l <= z_j <= u with finite l, use z_j = x_j + l, x_j >= 0,
        and add x_j <= u-l if u is finite.
      - if -inf < z_j <= u and l = -inf, use z_j = u - x_j, x_j >= 0.
      - if z_j is free, use z_j = x_j^+ - x_j^- with x_j^+, x_j^- >= 0.
    """
    import highspy

    INF = 1e30  # HiGHS typically uses large finite sentinels for infinity

    def is_pos_inf(x):
        return x >= INF / 10

    def is_neg_inf(x):
        return x <= -INF / 10

    # ---------------------------
    # 1) Read model from MPS
    # ---------------------------
    highs = highspy.Highs()
    status = highs.readModel(filename)
    if status != highspy.HighsStatus.kOk:
        raise RuntimeError(f"Failed to read MPS file: {filename}")

    lp = highs.getLp()

    # Original dimensions
    m0 = lp.num_row_
    n0 = lp.num_col_

    # Objective coefficients
    c0 = np.array(lp.col_cost_, dtype=float)

    # Variable bounds
    col_lower = np.array(lp.col_lower_, dtype=float)
    col_upper = np.array(lp.col_upper_, dtype=float)

    # Row bounds: row_lower <= A0 z <= row_upper
    row_lower = np.array(lp.row_lower_, dtype=float)
    row_upper = np.array(lp.row_upper_, dtype=float)

    # Constraint matrix in CSC form
    starts = np.array(lp.a_matrix_.start_, dtype=int)
    indices = np.array(lp.a_matrix_.index_, dtype=int)
    values = np.array(lp.a_matrix_.value_, dtype=float)

    A0 = sparse.csc_matrix((values, indices, starts), shape=(m0, n0)).tocsr()

    # Objective sense: convert everything to maximization
    # In HiGHS, minimizing is the default for many MPS files.
    sense = lp.sense_
    if sense == highspy.ObjSense.kMinimize:
        c0 = -c0
    elif sense != highspy.ObjSense.kMaximize:
        raise RuntimeError(f"Unknown objective sense: {sense}")

    # ---------------------------
    # 2) Convert variables z to x >= 0
    #
    #    z = P x + s
    # ---------------------------
    # We'll build A1 = A0 P and shift rhs by A0 s.
    new_col_data = []
    new_col_rows = []
    new_col_ptrs = [0]
    c_list = []
    shift = np.zeros(n0, dtype=float)

    # Extra constraints from finite upper bounds after shifting
    ub_rows = []
    ub_vals = []
    ub_rhs = []

    new_n = 0

    A0_csc = A0.tocsc()

    for j in range(n0):
        l = col_lower[j]
        u = col_upper[j]
        col_start = A0_csc.indptr[j]
        col_end = A0_csc.indptr[j + 1]
        rows = A0_csc.indices[col_start:col_end]
        vals = A0_csc.data[col_start:col_end]
        cj = c0[j]

        if is_neg_inf(l) and is_pos_inf(u):
            # Free variable: z_j = x_j^+ - x_j^-, both >= 0
            # First column: +1
            new_col_rows.extend(rows.tolist())
            new_col_data.extend(vals.tolist())
            c_list.append(cj)
            new_n += 1
            new_col_ptrs.append(len(new_col_data))

            # Second column: -1
            new_col_rows.extend(rows.tolist())
            new_col_data.extend((-vals).tolist())
            c_list.append(-cj)
            new_n += 1
            new_col_ptrs.append(len(new_col_data))

        elif is_neg_inf(l) and not is_pos_inf(u):
            # Only upper bound finite: z_j = u - x_j, x_j >= 0
            shift[j] = u

            new_col_rows.extend(rows.tolist())
            new_col_data.extend((-vals).tolist())
            c_list.append(-cj)
            new_n += 1
            new_col_ptrs.append(len(new_col_data))

        else:
            # Lower bound finite: z_j = x_j + l, x_j >= 0
            shift[j] = l

            new_col_rows.extend(rows.tolist())
            new_col_data.extend(vals.tolist())
            c_list.append(cj)

            current_var_index = new_n
            new_n += 1
            new_col_ptrs.append(len(new_col_data))

            # If upper bound also finite, add x_j <= u - l
            if not is_pos_inf(u):
                if u < l:
                    raise ValueError(f"Inconsistent bounds on variable {j}: lower={l}, upper={u}")
                ub_rows.append(len(ub_rhs))
                ub_vals.append((current_var_index, 1.0))
                ub_rhs.append(u - l)

    c = np.array(c_list, dtype=float)

    A1 = sparse.csc_matrix(
        (np.array(new_col_data, dtype=float),
         np.array(new_col_rows, dtype=int),
         np.array(new_col_ptrs, dtype=int)),
        shape=(m0, new_n)
    ).tocsr()

    # Shift row bounds by A0 * s
    rhs_shift = A0 @ shift
    new_row_lower = row_lower - rhs_shift
    new_row_upper = row_upper - rhs_shift

    # ---------------------------
    # 3) Convert row bounds into A x <= b
    # ---------------------------
    A_rows = []
    b_list = []

    # From row_upper: A1 x <= upper
    for i in range(m0):
        u = new_row_upper[i]
        if not is_pos_inf(u):
            A_rows.append(A1.getrow(i))
            b_list.append(u)

    # From row_lower: -A1 x <= -lower
    for i in range(m0):
        l = new_row_lower[i]
        if not is_neg_inf(l):
            A_rows.append((-A1.getrow(i)).tocsr())
            b_list.append(-l)

    # From variable upper bounds x_j <= const
    if ub_rhs:
        row_idx = []
        col_idx = []
        data = []
        for r, (col, val) in enumerate(ub_vals):
            row_idx.append(r)
            col_idx.append(col)
            data.append(val)

        A_ub = sparse.csr_matrix(
            (np.array(data, dtype=float),
             (np.array(row_idx, dtype=int), np.array(col_idx, dtype=int))),
            shape=(len(ub_rhs), new_n)
        )

        for r in range(A_ub.shape[0]):
            A_rows.append(A_ub.getrow(r))
            b_list.append(ub_rhs[r])

    if A_rows:
        A = sparse.vstack(A_rows, format="csr")
        b = np.array(b_list, dtype=float)
    else:
        A = sparse.csr_matrix((0, new_n), dtype=float)
        b = np.zeros(0, dtype=float)

    if dense:
        A = A.toarray()

    return A, b, c