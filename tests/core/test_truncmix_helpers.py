import sys
import numpy as np
import scipy as sp
from scipy import integrate
import pytest

from shangrla.core.truncmix_helpers import (
    _calculate_RIP_null,
    _calculate_truncated_dirichlet_mean_Gauss_Legendre,
)

##########################################################################################
class TestTruncMixHelpers:

    def test_truncated_dirichlet_mean_quadrature(self):
        """Test Gauss-Legendre Dirichlet mean accuracy on reachable default-prior states and underflow fallback."""
        # mu_t <= 0 returns exact untruncated Dirichlet mean
        b_untrunc = _calculate_truncated_dirichlet_mean_Gauss_Legendre(0.1, 15.9, 4.0, 0.0)
        np.testing.assert_allclose(b_untrunc, np.array([0.1, 15.9, 4.0]) / 20.0, rtol=1e-12)

        # Reachable states for N=20, t=0.5: initial (mu_t=0.5), ahead (mu_t=0.25 with kink at w=0.5), behind (mu_t=10/17)
        dirichlet_states = [
            (0.1, 15.9, 4.0, 0.5),
            (5.1, 15.9, 9.0, 0.25),
            (0.1, 18.9, 4.0, 10.0 / 17.0),
        ]
        for a1_s, a0_s, ah_s, mu_val in dirichlet_states:
            w_hi = min(1.0, 2.0 * (1.0 - mu_val)) if mu_val > 0.5 else 1.0
            pts = [2.0 * mu_val] if mu_val < 0.5 else None  # split at exact gw == 0 kink
            gw = lambda w, m=mu_val: np.clip((m - 0.5 * w) / (1.0 - w), 0.0, 1.0)
            pw = lambda w, ah=ah_s, a1=a1_s, a0=a0_s: sp.stats.beta.pdf(w, ah, a1 + a0)
            C_1d, _ = integrate.quad(lambda w: pw(w) * sp.special.betaincc(a1_s, a0_s, gw(w)), 0.0, w_hi, points=pts, epsabs=0, epsrel=1e-9)
            Eh_1d, _ = integrate.quad(lambda w: w * pw(w) * sp.special.betaincc(a1_s, a0_s, gw(w)), 0.0, w_hi, points=pts, epsabs=0, epsrel=1e-9)
            E1_1d, _ = integrate.quad(lambda w: (1.0 - w) * pw(w) * sp.special.betaincc(a1_s + 1.0, a0_s, gw(w)), 0.0, w_hi, points=pts, epsabs=0, epsrel=1e-9)
            E1_1d *= a1_s / (a1_s + a0_s)
            b_exact = np.array([E1_1d / C_1d, 1.0 - (E1_1d + Eh_1d) / C_1d, Eh_1d / C_1d])

            b_15 = _calculate_truncated_dirichlet_mean_Gauss_Legendre(a1_s, a0_s, ah_s, mu_val, n_nodes=15)
            b_40 = _calculate_truncated_dirichlet_mean_Gauss_Legendre(a1_s, a0_s, ah_s, mu_val, n_nodes=40)
            for b_approx in (b_15, b_40):
                assert np.all(b_approx >= 0.0)
                np.testing.assert_almost_equal(np.sum(b_approx), 1.0, decimal=12)
                assert b_approx[0] + 0.5 * b_approx[2] >= mu_val - 1e-12
            np.testing.assert_allclose(b_40, b_exact, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(b_15, b_exact, rtol=1e-2, atol=1e-3)

        # Numerical edge case: losing-tail underflow (C < 1e-300) returns boundary mean -> safe 0.0 bet
        b_under = _calculate_truncated_dirichlet_mean_Gauss_Legendre(1.0, 2000.0, 4.0, 0.6)
        np.testing.assert_allclose(b_under, [0.6, 0.4, 0.0], atol=1e-12)
        mu_under = _calculate_RIP_null(b_under, 0, 200, 1000)  # delta=0.2 -> t_adj=0.6
        np.testing.assert_almost_equal((b_under[0] / mu_under[0]) - (b_under[1] / mu_under[1]), 0.0, decimal=12)


##########################################################################################
if __name__ == "__main__":
    sys.exit(pytest.main(["-qq"], plugins=None))