import math
import numpy as np
import scipy as sp
import mpmath as mp


def _update_coefficient_vector(coeff_vector, mu_t, degree, use_scale=1):
    """
    Updates 1D polynomial coefficient vector (zeta in powers of b when mu_t < 0.5,
    or phi in powers of 1 - b when mu_t > 0.5) after observing a 0.5 ballot.
    """
    next_coeffs = np.empty(degree + 2, dtype=coeff_vector.dtype)

    r = min(mu_t, 1.0 - mu_t)  # mu_t for zeta (mu_t < 0.5), 1 - mu_t for phi (mu_t > 0.5)
    shift = 1.0 - 2.0 * r  # 1 - 2*mu_t for zeta, 2*mu_t - 1 for phi
    scale = 1.0 / (2.0 * r * (1.0 - r)) if use_scale else 1.0

    next_coeffs[0] = coeff_vector[0] * r * scale
    next_coeffs[1:degree + 1] = (coeff_vector[0:degree] * shift + coeff_vector[1:degree + 1] * r) * scale
    next_coeffs[degree + 1] = coeff_vector[degree] * shift * scale

    return next_coeffs

def _update_I_Beta_curr(I_Beta_array, j_t, k_t, h_t_J,h_t_K,X_i, a1, a2, ell, emm, mu_t, mu_prod_log, log2, matrix_trunc_dim):
    """ Updates the 2D matrix of scaled upper incomplete Beta functions for WoR ternary data implementation
    of TruncMix(Beta). Updates the active submatrix for X_i in {0, 1}, or appends a row (mu_t < 0.5) / column (mu_t > 0.5)
    up to size matrix_trunc_dim for X_i == 0.5.
    """


    h_J = min(h_t_J, matrix_trunc_dim)
    h_K = min(h_t_K, matrix_trunc_dim)

    prev = I_Beta_array[:h_J+1,:h_K+1]

    l = ell[:h_J+1] # col
    m = emm[:,:h_K+1] # row


    if X_i == 1 or X_i == 0:

        # split up mu_prod_log to contribute roughly evenly to the row and column terms
        mu_prod_log_J = mu_prod_log*j_t/(j_t+k_t) if mu_prod_log else 0
        mu_prod_log_K = mu_prod_log*k_t/(j_t+k_t) if mu_prod_log else 0


        if X_i == 1:
            Exp_term = np.exp(-(j_t + a1 + l) * log2 + mu_prod_log_J) * np.exp(-(k_t + a2 + m) * log2 + mu_prod_log_K)
            I_Beta_array[:h_J+1,:h_K+1] = (prev * (j_t + a1 + l) + Exp_term) / ((j_t + k_t + l + m + a1 + a2)*mu_t)

        elif X_i == 0:
            Exp_term = np.exp(-(j_t + a1 + l) * log2 + mu_prod_log_J) * np.exp(-(k_t + a2 + m) * log2 + mu_prod_log_K)
            I_Beta_array[:h_J+1,:h_K+1]  = (prev  * (k_t + a2 + m) - Exp_term) / ((j_t + k_t + l + m + a1 + a2) *(1-mu_t) )

    else:

        # add element at the end
        if mu_t < 0.5:

            if not h_J == matrix_trunc_dim:
                # add row to the end
                I_Beta_array[h_J+1,:h_K+1] = (prev[-1,:] * (j_t + a1 + h_J) + np.exp(-(j_t + k_t + a1 + a2 + h_J + m) * log2 + mu_prod_log)) / (j_t + k_t + h_J + m + a1 + a2) # get ratio of I(a+1,b)/I(a,b)
        else:
            if not h_K == matrix_trunc_dim:
                # add col to the end
                I_Beta_array[:h_J+1,h_K+1:h_K+2] = (prev[:,-1:] * (k_t + a2 + h_K) - np.exp(-(j_t + k_t + a1 + a2 + l + h_K) * log2 + mu_prod_log)) / (j_t + k_t + l + h_K + a1 + a2) # get ratio of I(a+1,b)/I(a,b)

    return I_Beta_array


def _precompute_log_I_Beta(size, mu, a1, a2):
    """
    Precomputes the (size + 1) x (size + 1) grid of log-incomplete-beta functions log(B_{mu}(a1 + l, a2 + m)).
    Evaluates row 0 via mpmath quadrature (avoiding float64 underflow at large m), then builds subsequent rows
    via a logaddexp recurrence.
    """

    log_I_Beta = np.empty((size+1,size+1), dtype=np.float64)
    m_array = np.arange(size+1)
    log_row_0 = np.empty(size+1, dtype=np.float64)

    # Row 0 (l=0): Evaluate exactly using mp.quad to required precision

    with mp.workdps(50):
        for m in range(size+1):
            # Integrand for l=0: b^(a1-1) * (1-b)^(m+a2-1)
            integral = mp.quad(lambda x: mp.exp((a1 - 1) * mp.log(x) + (m + a2 - 1) * mp.log(1 - x)), [mu, 1.0])
            log_row_0[m] = float(mp.log(integral))

    log_I_Beta[0, :] = log_row_0

    for l in range(size):

        log_mult = np.log(l + a1) - np.log(l + m_array + a1 + a2)
        # log( exp(-(l + m + a1 + a2)*log2) / (l + m + a1 + a2) )
        log_cross = ((l + a1) * np.log(mu)) + ((m_array + a2) * np.log(1.0 - mu)) - np.log(l + m_array + a1 + a2) # general value of mu
        #log_cross = -(l + m_array + a1 + a2) * log2 - np.log(l + m_array + a1 + a2) # mu = 0.5
        log_I_Beta[l+1, :] = np.logaddexp(log_I_Beta[l, :] + log_mult, log_cross) # logaddexp to avoid underflow


    return log_I_Beta

def _update_coefficient_vector_general(row_vector, mu_t, X_t, h_t, vec_type = 'zeta'):
    """
    Updates the 1D polynomial coefficient vector (zeta in powers of b, or phi in powers of 1 - b)
    for the general TruncMix(Beta) implementation, renormalizing by its sum Z to prevent underflow.
    """

    next_vector = np.zeros(h_t + 2, dtype=row_vector.dtype)

    # For zeta: Retain weight: mu_t * (1 - X_t); Shift weight: X_t - mu_t
    if vec_type == 'zeta':
        next_vector[0] = row_vector[0] * mu_t * (1 - X_t)
        next_vector[1:h_t+1] = (row_vector[0:h_t] * (X_t - mu_t) + row_vector[1:h_t+1] * mu_t * (1 - X_t))
        next_vector[h_t+1] = row_vector[h_t] * (X_t - mu_t)
    elif vec_type == 'phi':
        next_vector[0] = row_vector[0] * (1-mu_t) * X_t
        next_vector[1:h_t+1] = (row_vector[0:h_t] * (mu_t - X_t) + row_vector[1:h_t+1] * (1-mu_t) * X_t)
        next_vector[h_t+1] = row_vector[h_t] * (mu_t - X_t)

    # Empirical Z-scaling to prevent underflow
    Z = np.sum(next_vector, dtype=np.float64)
    next_vector /= Z

    next_vector = np.where(next_vector < 1e-290, 0.0, next_vector)

    return next_vector, np.log(Z)

def _get_sequential_truncation_window(log_zeta, log_phi, log_I_Beta, dps_accuracy=8, prev_window=None, use_window=True):
    """
    Finds the bounding window (l_min, l_max, m_min, m_max) of all cells within
    dps_accuracy * ln(10) + ln(h1 * h2) of the grid peak, bounding total omitted
    tail mass across the current active h1 x h2 support below 10^(-dps_accuracy).

    When use_window=True and prev_window is provided (unimodal regime), adds padding
    to prev_window of 4 indices in each dimension, and expands in any direction with
    significant mass until all elements fall below the cutoff (falling back to the full
    active grid if the box lands in -inf).
    When use_window=False or prev_window is None, scans the full active h1 x h2 grid.
    """

    h1 = len(log_zeta)
    h2 = len(log_phi)
    threshold = dps_accuracy * np.log(10) + np.log(h1 * h2)

    pad = 4
    if not use_window or prev_window is None:
        l_start, l_end, m_start, m_end = 0, h1 - 1, 0, h2 - 1
    else:
        l_min_prev, l_max_prev, m_min_prev, m_max_prev = prev_window
        l_start = max(0, l_min_prev - pad)
        l_end = min(h1 - 1, l_max_prev + pad)
        m_start = max(0, m_min_prev - pad)
        m_end = min(h2 - 1, m_max_prev + pad)

    while True:
        sub_grid = (log_zeta[l_start:l_end + 1, None] + log_phi[None, m_start:m_end + 1] + log_I_Beta[l_start:l_end + 1, m_start:m_end + 1])
        known_max = np.max(sub_grid)

        if not np.isfinite(known_max):  # box landed in clipped -inf region; scan full active grid
            if l_start == 0 and l_end == h1 - 1 and m_start == 0 and m_end == h2 - 1:
                return 0, h1 - 1, 0, h2 - 1
            l_start, l_end, m_start, m_end = 0, h1 - 1, 0, h2 - 1
            continue

        cutoff = known_max - threshold
        leak_top = (l_start > 0) and np.any(sub_grid[0, :] >= cutoff)
        leak_bottom = (l_end < h1 - 1) and np.any(sub_grid[-1, :] >= cutoff)
        leak_left = (m_start > 0) and np.any(sub_grid[:, 0] >= cutoff)
        leak_right = (m_end < h2 - 1) and np.any(sub_grid[:, -1] >= cutoff)

        if not (leak_top or leak_bottom or leak_left or leak_right):
            break

        pad *= 2
        if leak_top:
            l_start = max(0, l_start - pad)
        if leak_bottom:
            l_end = min(h1 - 1, l_end + pad)
        if leak_left:
            m_start = max(0, m_start - pad)
        if leak_right:
            m_end = min(h2 - 1, m_end + pad)

    # Find exactly which coordinates inside this box clear the threshold
    valid_2d = np.where(sub_grid >= known_max - threshold)

    l_min_new = l_start + np.min(valid_2d[0])
    l_max_new = l_start + np.max(valid_2d[0])
    m_min_new = m_start + np.min(valid_2d[1])
    m_max_new = m_start + np.max(valid_2d[1])

    return l_min_new, l_max_new, m_min_new, m_max_new



def _create_recursive_Beta_Binomial_array(N,alpha):
    """Creates an unnormalized Beta-Binomial(N, alpha[0], alpha[1]) pmf truncated to ceil(N/2) <= J <= N """


    pmf = np.zeros((N + 1))
    midpoint = math.ceil(N / 2)

    log_comb = (sp.special.gammaln(N + 1) - sp.special.gammaln(midpoint + 1) - sp.special.gammaln(N - midpoint + 1)) # calculate binomial coefficient in log-space

    pmf[midpoint] = np.exp(log_comb + sp.special.betaln(midpoint + alpha[0], N - midpoint + alpha[1]) - sp.special.betaln(alpha[0], alpha[1]))

    for J in range(midpoint,N):
        pmf[J+1] = ((N - J) / (J + 1)) * ((alpha[0] + J) / (alpha[1] + N - J - 1)) * pmf[J]

    return pmf

def _update_Beta_Binomial_array(pmf, N, indices, a1, a2, j_t, k_t, X_t):
    """
    Updates the unnormalized Beta-Binomial posterior pmf in place after observing a binary draw
    X_t in {0, 1} without replacement, returning the updated pmf and its normalizing sum C.
    """

    if X_t == 1:
        removal_var = j_t
        a_term = a1

        pmf[j_t - 1] = 0.0

        x_i_prev = indices - (removal_var - 1)

    else:
        removal_var = k_t
        a_term = a2

        pmf[N - k_t + 1] = 0.0

        x_i_prev = N - indices - (removal_var - 1)

    t = j_t + k_t
    a0 = a1+a2

    # update values vectorised
    numerator = x_i_prev * (a0 + t - 1)
    denominator = (N - (t-1)) * (a_term + (removal_var - 1))
    factor = numerator / denominator

    pmf *= factor
    C = pmf.sum()


    return pmf, C


def _calculate_RIP_null(b_posterior, j_t, k_t, N_remaining):
    """Calculates the KL-minimising (RIP) ternary null distribution for t=0.5."""

    b1,b0,b05 = b_posterior
    delta = (k_t - j_t)/N_remaining # proportion of remaining ballots needed to catch up to the null boundary

    # solve quadratic equation
    B = b1 * (1 - delta) + b0 * (1 - 3 * delta) - 2 * b05 * delta
    C = b0 * delta * (1 - delta)

    p0 = (B + math.sqrt(max(0.0, B**2 + 8 * C))) / 4.0 # floored at 0

    return np.array([p0 + delta, p0, 1.0 - 2*p0 - delta])

def _calculate_truncated_dirichlet_mean_Gauss_Legendre(a_ones, a_zeros, a_halves, mu_t, n_nodes = 15):
    """
    Approximates the posterior mean of (p_1, p_0, p_05) ~ Dirichlet(a_ones, a_zeros, a_halves)
    truncated to the alternative region p_1 + 0.5 * p_05 >= mu_t.

    By the complete neutrality of the Dirichlet distribution (Connor & Mosimann, 1969,
    JASA 64(325), Section 2.4, pp. 199-200), the permutation (p_05, p_1, p_0) factorizes
    into two independent Beta variables:
    - w = p_05 ~ Beta(a_halves, a_ones + a_zeros), the proportion of 0.5 observations, and
    - X = p_1 / (1 - w) ~ Beta(a_ones, a_zeros), the share of 1s among non-0.5 observations.

    For each fixed w, the truncation constraint reduces to X >= (mu_t - 0.5 * w) / (1 - w),
    whose inner integral over X has a closed form via the Beta survival function (betaincc).
    The remaining 1D integral over w is approximated using n_nodes-point Gauss-Legendre
    quadrature mapped to [mu_w - 8 * sigma_w, mu_w + 8 * sigma_w] clipped to [0, 1],
    where mu_w and sigma_w are the mean and standard deviation of w.
    """

    if mu_t <= 0:
        # return untruncated mean
        d = a_ones + a_zeros + a_halves
        return np.array([a_ones/d, a_zeros/d, a_halves/d])

    BASE_NODES, BASE_WEIGHTS = np.polynomial.legendre.leggauss(n_nodes)
    N_STDS = 8.0 # number of standard deviations to include in mass

    d = a_ones + a_zeros + a_halves

    # locates the probability mass concentration of w ~ Beta(a_halves, a_ones + a_zeros)
    mu_w = a_halves / d
    var_w = (mu_w * (1.0 - mu_w)) / (d + 1.0)
    sigma_w = np.sqrt(var_w)

    # find active window that ignores extreme tails of distribution
    low = max(0.0, mu_w - N_STDS * sigma_w)
    high = min(1.0, mu_w + N_STDS * sigma_w)

    if low >= high: # failsafe: full support if peak too extreme
        low, high = 0.0, 1.0

    # map Gauss Legendre nodes and weights into the active window
    scale = 0.5 * (high - low)
    W_GRID = scale * BASE_NODES + 0.5 * (low + high)
    W_WEIGHTS = scale * BASE_WEIGHTS

    W_GRID = np.clip(W_GRID, 1e-15, 1.0 - 1e-12) # Prevent absolute boundaries to avoid div-by-zero warnings

    # evaluate Beta survival functions P(X > g(w)) to obtain probability of satisfying alternative space constraint X >= g(w) for the W_grid points
    gw = np.clip((mu_t - 0.5 * W_GRID) / (1.0 - W_GRID), 0.0, 1.0) # alternative constraint

    H_w = sp.special.betaincc(a_ones, a_zeros, gw)
    H_w_plus1 = sp.special.betaincc(a_ones + 1.0, a_zeros, gw)

    # convert weights to log space for absolute numerical stability
    with np.errstate(divide='ignore'):
        log_weights = sp.special.xlogy(a_halves - 1.0, W_GRID) + sp.special.xlogy(a_ones + a_zeros - 1.0, 1.0 - W_GRID)
    max_log = np.max(log_weights)
    pdf_vals = np.exp(log_weights - max_log)

    # fast integration via weighted dot products
    C = np.sum(pdf_vals * H_w * W_WEIGHTS)

    if C < 1e-300: # resolution too small: return binary boundary point to guarantee 0 betting fraction
        mu_clamped = min(1.0, max(0.0, mu_t))
        return np.array([mu_clamped, 1.0 - mu_clamped, 0.0])

    # calculate numerators of expectations
    E_halves_unnorm = np.sum(W_GRID * pdf_vals * H_w * W_WEIGHTS)
    E_ones_unnorm = np.sum((1.0 - W_GRID) * pdf_vals * H_w_plus1 * W_WEIGHTS) * (a_ones / (a_ones + a_zeros))

    # normalise via C
    E_ones = E_ones_unnorm / C
    E_halves = E_halves_unnorm / C
    E_zeros = max(0.0, 1.0 - E_ones - E_halves)

    return np.array([E_ones, E_zeros, E_halves])

