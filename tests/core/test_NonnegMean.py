import math
import numpy as np
import scipy as sp
from scipy import integrate, optimize
import sys
import pytest

from shangrla.core.NonnegMean import NonnegMean


##########################################################################################
class TestNonnegMean:

    def test_alpha_mart(self):
        eps = 0.0001  # Generic small value

        # When all the items are 1/2, estimated p for a mean of 1/2 should be 1.
        s = np.ones(5)/2
        test = NonnegMean(N=int(10**6))
        np.testing.assert_almost_equal(test.alpha_mart(s)[0],1.0)
        test.t = eps
        np.testing.assert_array_less(test.alpha_mart(s)[1][1:],[eps]*(len(s)-1))

        s = [0.6,0.8,1.0,1.2,1.4]
        test.u=2
        np.testing.assert_array_less(test.alpha_mart(s)[1][1:],[eps]*(len(s)-1))

        s1 = [1, 0, 1, 1, 0, 0, 1]
        test.u=1
        test.N = 7
        test.t = 3/7
        alpha_mart1 = test.alpha_mart(s1)[1]
        # p-values should be big until the last, which should be 0
        print(f'{alpha_mart1=}')
        assert(not any(np.isnan(alpha_mart1)))
        assert(alpha_mart1[-1] == 0)

        s2 = [1, 0, 1, 1, 0, 0, 0]
        alpha_mart2 = test.alpha_mart(s2)[1]
        # Since s1 and s2 only differ in the last observation,
        # the resulting martingales should be identical up to the next-to-last.
        # Final entry in alpha_mart2 should be 1
        assert(all(np.equal(alpha_mart2[0:(len(alpha_mart2)-1)],
                            alpha_mart1[0:(len(alpha_mart1)-1)])))
        print(f'{alpha_mart2=}')

    def test_shrink_trunc(self):
        epsj = lambda c, d, j: c/math.sqrt(d+j-1)
        Sj = lambda x, j: 0 if j==1 else np.sum(x[0:j-1])
        tj = lambda N, t, x, j: (N*t - Sj(x, j))/(N-j+1) if np.isfinite(N) else t
        etas = [.51, .55, .6]  # alternative means
        t = 1/2
        u = 1
        d = 10
        f = 0
        vrand =  sp.stats.bernoulli.rvs(1/2, size=20)
        v = [
            np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
            np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0]),
            vrand
        ]
        test_inf = NonnegMean(N=np.inf, t=t, u=u, d=d, f=f)
        test_fin = NonnegMean(          t=t, u=u, d=d, f=f)
        for eta in etas:
            c = (eta-t)/2
            test_inf.c = c
            test_inf.eta = eta
            test_fin.c=c
            test_fin.eta=eta
            for x in v:
                N = len(x)
                test_fin.N = N
                xinf = test_inf.shrink_trunc(x)
                xfin = test_fin.shrink_trunc(x)
                yinf = np.zeros(N)
                yfin = np.zeros(N)
                for j in range(1,N+1):
                    est = (d*eta + Sj(x,j))/(d+j-1)
                    most = u*(1-np.finfo(float).eps)-epsj(c,d,j)
                    yinf[j-1] = np.minimum(np.maximum(t+epsj(c,d,j), est), most)
                    yfin[j-1] = np.minimum(np.maximum(tj(N,t,x,j)+epsj(c,d,j), est), most)
                np.testing.assert_allclose(xinf, yinf)
                np.testing.assert_allclose(xfin, yfin)

    def test_kaplan_markov(self):
        s = np.ones(5)
        test = NonnegMean(u=1, N=np.inf, t=1/2)
        np.testing.assert_almost_equal(test.kaplan_markov(s)[0], 2**-5)
        s = np.array([1, 1, 1, 1, 1, 0])
        test.g=0.1
        np.testing.assert_almost_equal(test.kaplan_markov(s)[0],(1.1/.6)**-5)
        test.random_order = False
        np.testing.assert_almost_equal(test.kaplan_markov(s)[0],(1.1/.6)**-5 * .6/.1)
        s = np.array([1, -1])
        try:
            test.kaplan_markov(s)
        except ValueError:
            pass
        else:
            raise AssertionError

    def test_kaplan_wald(self):
        s = np.ones(5)
        test = NonnegMean()
        np.testing.assert_almost_equal(test.kaplan_wald(s)[0], 2**-5)
        s = np.array([1, 1, 1, 1, 1, 0])
        test.g = 0.1
        np.testing.assert_almost_equal(test.kaplan_wald(s)[0], (1.9)**-5)
        test.random_order = False
        np.testing.assert_almost_equal(test.kaplan_wald(s)[0], (1.9)**-5 * 10)
        s = np.array([1, -1])
        try:
            test.kaplan_wald(s)
        except ValueError:
            pass
        else:
            raise AssertionError

    def test_sample_size(self):
        eta = 0.75
        u = 1
        N = 1000
        t = 1/2
        alpha = 0.05
        prefix = True
        quantile = 0.5
        reps=None
        prefix=False

        test = NonnegMean(test=NonnegMean.alpha_mart,
                              estim=NonnegMean.fixed_alternative_mean,
                              u=u, N=N, t=t, eta=eta)

        x = np.ones(math.floor(N/200))
        sam_size = test.sample_size(x=x, alpha=alpha, reps=reps, prefix=prefix, quantile=quantile)
        np.testing.assert_equal(sam_size, 8) # ((.75/.5)*1+(.25/.5)*0)**8 = 25 > 1/alpha, so sam_size=8
    #
        reps=100
        sam_size = test.sample_size(x=x, alpha=alpha, reps=reps, prefix=prefix, quantile=quantile)
        np.testing.assert_equal(sam_size, 8) # all simulations should give the same answer
    #
        x = 0.75*np.ones(math.floor(N/200))
        sam_size = test.sample_size(x=x, alpha=alpha, reps=reps, prefix=prefix, quantile=quantile)
        np.testing.assert_equal(sam_size, 14) # ((.75/.5)*.75+(.25/.5)*.25)**14 = 22.7 > 1/alpha, so sam_size=14
    #
        g = 0.1
        x = np.ones(math.floor(N/200))

        test = NonnegMean(test=NonnegMean.kaplan_wald,
                              estim=NonnegMean.fixed_alternative_mean,
                              u=u, N=N, t=t, eta=eta, g=g)
        sam_size = test.sample_size(x=x, alpha=alpha, reps=None, prefix=prefix, quantile=quantile)
    #   p-value is \prod ((1-g)*x/t + g), so
        kw_size = math.ceil(math.log(1/alpha)/math.log((1-g)/t + g))
        np.testing.assert_equal(sam_size, kw_size)

        x = 0.75*np.ones(math.floor(N/200))
        sam_size = test.sample_size(x=x, alpha=alpha, reps=None, prefix=prefix, quantile=quantile)
    #   p-value is \prod ((1-g)*x/t + g), so
        kw_size = math.ceil(math.log(1/alpha)/math.log(0.75*(1-g)/t + g))
        np.testing.assert_equal(sam_size, kw_size)

    def test_lam_to_eta_to_lam(self):
        N = 100
        u = 1
        test = NonnegMean(N=N, u=u)
        for lam in [0.5, 1, 2]:
            for mu in [0.5, 0.7, 0.9]:
                eta = mu*(1+lam*(u-mu))
                np.testing.assert_almost_equal(test.lam_to_eta(lam, mu), eta)
                np.testing.assert_almost_equal(test.eta_to_lam(test.lam_to_eta(lam, mu), mu), lam)
        lam = np.array([0.5, 0.6, 0.7])
        mu = np.array([0.6, 0.65, 0.55])
        eta = np.array(list(mu[i]*(1+lam[i]*(u-mu[i])) for i in range(len(lam))))
        np.testing.assert_almost_equal(test.lam_to_eta(lam, mu), eta)
        np.testing.assert_almost_equal(test.eta_to_lam(test.lam_to_eta(lam, mu), mu), lam)

    def test_agrapa(self):
        t = 0.5
        c_g_0 = 0.5
        c_g_m = 0.99
        c_g_g = 0
        N = np.inf
        u = 1
        n=10
        # test for sampling with replacement, constant c
        for val in [0.6, 0.7]:
            for lam in [0.2, 0.5]:
                test = NonnegMean(N=N, u=u, bet=NonnegMean.fixed_bet,
                                  c_grapa_0=c_g_0, c_grapa_m=c_g_m, c_grapa_grow=c_g_g,
                                  lam=lam)
                x = val*np.ones(n)
                lam_0 = test.agrapa(x)
                term = max(0, min(c_g_0/t, (val-t)/(val-t)**2))
                lam_t = term*np.ones_like(x)
                lam_t[0] = lam
                np.testing.assert_almost_equal(lam_0, lam_t)
        # test for sampling without replacement, growing c, but zero sample variance
        N = 10
        n = 5
        t = 0.5
        c_g_0 = 0.6
        c_g_m = 0.9
        c_g_g = 2
        for val in [0.75, 0.9]:
            for lam in [0.25, 0.5]:
                test = NonnegMean(N=N, u=u, bet=NonnegMean.agrapa,
                                  c_grapa_0=c_g_0, c_grapa_max=c_g_m, c_grapa_grow=c_g_g,
                                  lam=lam)
                x = val*np.ones(n)
                lam_0 = test.agrapa(x)
                t_adj = np.array([(N*t - i*val)/(N-i) for i in range(n)])
                mj = val
                lam_t = (mj-t_adj)/(mj-t_adj)**2
                lam_t = np.insert(lam_t, 0, lam)[0:-1]
                j = np.arange(n)
                cj = c_g_0 + (c_g_m-c_g_0)*(1-1/(1+c_g_g*np.sqrt(j)))
                lam_t = np.minimum(cj/t_adj, lam_t)
                np.testing.assert_almost_equal(lam_0, lam_t)

    def test_betting_mart(self):
        N = np.inf
        n = 20
        t = 0.5
        u = 1
        for val in [0.75, 0.9]:
            for lam in [0.25, 0.5]:
                test = NonnegMean(N=N, u=u, bet=NonnegMean.fixed_bet, lam=lam)
                x = val*np.ones(n)
                np.testing.assert_almost_equal(test.betting_mart(x)[0], 1/(1+lam*(val-t))**n)

    def test_mix_betting_mart(self):
        N = np.inf
        n = 20
        t = 0.5
        u = 1
        lams = np.linspace(0,1/t,100)
        for val in [0.55, 0.7, 0.9]:
                test = NonnegMean(N=N, u=u, t=t)
                x = val*np.ones(n)
                assert len(test.mix_betting_mart(x=x, lam=lams)[1]) == len(x)
                assert test.mix_betting_mart(x=x, lam=lams)[0] < 0.5 # check that the P-value is always small by the end


    def test_kelly_optimal(self):
        N = np.inf
        n = 20
        t = 0.5
        u = 1
        test = NonnegMean(N=N, u=u, bet=NonnegMean.kelly_optimal)
        x = np.append(np.ones(int(n/2)), 0.1 * np.ones(int(n/2)))
        assert np.all(0 < test.kelly_optimal(x)) and np.all(test.kelly_optimal(x) < 1/t)
        x = np.append(np.ones(int(n/2)), np.ones(int(n/2)))
        assert  np.all(test.kelly_optimal(x) == 1/t)
        x = 0.3 * np.ones(n)
        assert np.all(test.kelly_optimal(x) == 0)
        test = NonnegMean(N=N, u=u, bet=NonnegMean.kelly_optimal, pop=x)
        assert np.all(test.kelly_optimal(np.ones(3)) == 0)


    def test_sjm(self):
        # test_sjm_with_replacement:
        test = NonnegMean()
        S, Stot, j, m = test.sjm(np.inf, 0.52, np.array([1, 0, 0.5, 4, 0.5]))
        np.testing.assert_array_equal(S, np.array([0, 1, 1, 1.5, 5.5]))
        assert Stot == 6
        np.testing.assert_array_equal(j, np.array([1, 2, 3, 4, 5]))
        np.testing.assert_array_equal(m, np.array([0.52, 0.52, 0.52, 0.52, 0.52]))

        # test_sjm_without_replacement:
        test = NonnegMean()
        S, Stot, j, m = test.sjm(5, 1.53, np.array([1, 2, 0.5, 1, 4]))
        np.testing.assert_array_equal(S, np.array([0, 1, 3, 3.5, 4.5]))
        assert Stot == 8.5
        np.testing.assert_array_equal(j, np.array([1, 2, 3, 4, 5]))
        np.testing.assert_array_almost_equal(m, np.array([1.53, 1.6625, 1.55, 2.075, 3.15]))

        # test_sjm_with_sample_larger_than_population:
        test = NonnegMean()
        with pytest.raises(AssertionError):
            test.sjm(4, 0.55, np.array([1, 2, 3, 4, 5]))

        # test_sjm_with_non_integer_population:
        test = NonnegMean()
        with pytest.raises(AssertionError):
            test.sjm(4.5, 0.56, np.array([1, 2, 3, 4, 5]))


    def test_trunc_mix_beta(self):
        """Test TruncMix(Beta) across WR ternary, WoR ternary, and general [0, u] paths."""

        def _exact_beta_bets(x, N, u, t, a1, a2):
            """Independent quadrature oracle for TruncMix(Beta) bets."""
            x = np.asarray(x, dtype=float)
            scaled_t = t / u
            scaled_x = x / u
            n = len(x)
            expected = np.zeros(n)
            scaled_m = [((N * t - np.sum(x[:j])) / (N - j)) / u if np.isfinite(N) else scaled_t for j in range(n)]
            for j in range(n):
                t_adj = scaled_m[j]
                if t_adj <= 0.0 or t_adj >= 1.0:
                    break

                def unnorm_post(b, stop=j):
                    # direct posterior integrand in b
                    val = (b ** (a1 - 1.0)) * ((1.0 - b) ** (a2 - 1.0))
                    for i in range(stop):
                        mi = scaled_m[i]
                        xi = scaled_x[i]
                        val *= mi * (1.0 - xi) + (xi - mi) * b
                    return val

                denom, _ = integrate.quad(unnorm_post, scaled_t, 1.0, epsabs=0, epsrel=1e-10)
                numer, _ = integrate.quad(lambda b: b * unnorm_post(b), scaled_t, 1.0, epsabs=0, epsrel=1e-10)
                eta_j = numer / denom
                lam_j = (eta_j - t_adj) / (t_adj * (1.0 - t_adj)) if eta_j > t_adj else 0.0
                expected[j] = lam_j / u
            return expected

        # Exact verification (WR ternary): match quadrature evaluation and cross-check against short ternary trajectory
        x_wr = np.array([1.0, 0.0, 1.0, 0.5, 1.0, 0.5])
        for prior in [(1.0, 1.0), (0.1, 17.9)]:
            est_fast = NonnegMean(t=0.5, u=1.0, N=np.inf, prior=prior)
            est_gen = NonnegMean(t=0.5, u=1.0, N=np.inf, prior=prior, force_general=True)
            bets_fast = est_fast.trunc_mix_beta(x_wr)
            bets_gen = est_gen.trunc_mix_beta(x_wr)
            expected = _exact_beta_bets(x_wr, np.inf, 1.0, 0.5, *prior)
            np.testing.assert_allclose(bets_fast, expected, rtol=1e-7, atol=1e-9)
            np.testing.assert_allclose(bets_gen, expected, rtol=1e-7, atol=1e-9)

        # Exact verification (WoR ternary): sequence hits t_adj > 0.5 (phi expansion), < 0.5 (zeta expansion), and == 0.5
        x_wor = np.array([0.0, 0.5, 1.0, 1.0, 0.5, 0.0, 0.5])
        for N_wor in [20, 5000, 50000]:
            for prior in [(1.0, 1.0), (0.1, 17.9)]:
                est_fast = NonnegMean(t=0.5, u=1.0, N=N_wor, prior=prior)
                bets_fast = est_fast.trunc_mix_beta(x_wor)
                expected = _exact_beta_bets(x_wor, N_wor, 1.0, 0.5, *prior)
                np.testing.assert_allclose(bets_fast, expected, rtol=1e-7, atol=1e-9)
                if N_wor == 20:  # cross-check WoR ternary implementation against general implementation
                    est_gen = NonnegMean(t=0.5, u=1.0, N=N_wor, prior=prior, force_general=True)
                    np.testing.assert_allclose(est_gen.trunc_mix_beta(x_wor), expected, rtol=1e-7, atol=1e-9)

        # Exact verification (general [0, u]): continuous WR/WoR, list input, x[0] == t, and fallback to summation over full grid
        general_cases = [
            (np.inf, 2.0, 0.5, (0.1, 17.9), [0.5, 1.4, 0.2, 1.8, 0.9, 0.0]),      # u != 1, x[0] == t, list input
            (30, 1.5, 0.75, (1.0, 1.0), np.array([0.9, 0.3, 1.2, 0.75, 1.5, 0.6])),  # WoR continuous
            (np.inf, 10.0, 1.0, (0.1, 17.9), np.array([1.0, 2.5, 0.0, 4.0, 1.5])),   # scaled_t=0.1<0.1875 threshold for default a1,a2 -> use_window=False
            (np.inf, 1.0, 0.5, (0.5, 0.5), np.array([0.7, 0.2, 0.8, 0.4, 0.9])),     # a2 < 1 -> use_window=False
        ]
        for N_val, u_val, t_val, prior, x_val in general_cases:
            est = NonnegMean(t=t_val, u=u_val, N=N_val, prior=prior)
            bets = est.trunc_mix_beta(x_val)
            expected = _exact_beta_bets(x_val, N_val, u_val, t_val, *prior)
            np.testing.assert_allclose(bets, expected, rtol=1e-6, atol=1e-8)

        # Structural invariant: rescaling (x, u, t) -> (x/u, 1, t/u) preserves scaled bets and p-values, and consistency with betting_mart
        u_scale, t_scale = 3.5, 1.4
        x_scale = np.array([1.5, 0.7, 2.8, 3.1, 0.0, 2.0, 1.4, 2.5])
        test_u = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta, N=50, u=u_scale, t=t_scale)
        test_1 = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta, N=50, u=1.0, t=t_scale / u_scale)
        np.testing.assert_allclose(test_u.trunc_mix_beta(x_scale) * u_scale, test_1.trunc_mix_beta(x_scale / u_scale), rtol=1e-7, atol=1e-9)
        p_u, hist_u = test_u.betting_mart(x_scale)
        p_1, hist_1 = test_1.betting_mart(x_scale / u_scale)
        np.testing.assert_allclose(p_u, p_1, rtol=1e-7)
        np.testing.assert_allclose(hist_u, hist_1, rtol=1e-7)

        # Stress test (WR ternary): admissibility and rejection power across 0%-100% half-votes (0 <= p < = 1)
        rng = np.random.default_rng(42)
        for p in [0.0, 0.2, 0.8, 1.0]:
            p_rem = 1.0 - p
            x_stress = rng.choice([0.0, 0.5, 1.0], size=200, p=[0.3 * p_rem, p, 0.7 * p_rem])
            test = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta, N=np.inf, u=1.0, t=0.5)
            bets = test.trunc_mix_beta(x_stress)
            assert np.all(np.isfinite(bets))
            assert np.all((bets >= 0.0) & (bets <= 2.0 + 1e-12))
            p_val, p_hist = test.betting_mart(x_stress)
            assert np.all(np.isfinite(p_hist))
            if p == 1.0:
                np.testing.assert_allclose(bets, bets[0])
                np.testing.assert_almost_equal(p_val, 1.0)
            elif p <= 0.2:
                assert p_val < 0.05

        # Stress test (WoR ternary): active matrix_trunc_dim cap, admissibility, and predictability
        x_trunc = rng.choice([0.0, 0.5, 1.0], size=40, p=[0.2, 0.5, 0.3])
        est_cap = NonnegMean(t=0.5, u=1.0, N=100, matrix_trunc_dim=5)
        bets_cap = est_cap.trunc_mix_beta(x_trunc)
        _, _, _, m_cap = est_cap.sjm(100, 0.5, x_trunc)
        assert np.all(np.isfinite(bets_cap))
        assert np.all((bets_cap >= 0.0) & (bets_cap <= 1.0 / m_cap + 1e-12))

        # Predictability: altering only final draw must leave all earlier bets identical
        x_alt = x_trunc.copy()
        x_alt[-1] = 1.0 if x_alt[-1] != 1.0 else 0.0
        np.testing.assert_array_equal(bets_cap[:-1], est_cap.trunc_mix_beta(x_alt)[:-1])

        # Boundary termination (WoR): bets zero out cleanly once t_adj reaches 0 or 1
        test_end = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta, N=6, u=1.0, t=0.5)
        x_hi = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        bets_hi = test_end.trunc_mix_beta(x_hi)
        np.testing.assert_array_equal(bets_hi[3:], 0.0)
        assert test_end.betting_mart(x_hi)[1][-1] == 0.0

        x_lo = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        bets_lo = test_end.trunc_mix_beta(x_lo)
        np.testing.assert_array_equal(bets_lo[3:], 0.0)
        np.testing.assert_almost_equal(test_end.betting_mart(x_lo)[0], 1.0)

        # Stress test (general [0, u]): comparison-audit outlier spike triggers adaptive window expansion
        x_spike = np.concatenate([np.full(30, 0.525), [0.0], np.full(10, 0.525)])
        est_dps8 = NonnegMean(t=0.5, u=1.05, N=500, dps_accuracy=8)
        est_dps12 = NonnegMean(t=0.5, u=1.05, N=500, dps_accuracy=12)
        bets_dps8 = est_dps8.trunc_mix_beta(x_spike)
        bets_dps12 = est_dps12.trunc_mix_beta(x_spike)
        _, _, _, m_spike = est_dps8.sjm(500, 0.5, x_spike)
        assert np.all(np.isfinite(bets_dps8))
        assert np.all((bets_dps8 >= 0.0) & (bets_dps8 <= 1.0 / m_spike + 1e-12))
        np.testing.assert_allclose(bets_dps8, bets_dps12, rtol=1e-6, atol=1e-8)

        # Input validation and guards
        assert len(NonnegMean(N=10).trunc_mix_beta(np.array([]))) == 0
        with pytest.raises(ValueError):
            NonnegMean(prior=(0.0, 1.0)).trunc_mix_beta(np.array([1.0, 0.0]))
        with pytest.raises(ValueError):
            NonnegMean(prior=(1.0, -2.0)).trunc_mix_beta(np.array([1.0, 0.0]))
        with pytest.raises(AssertionError):
            NonnegMean(N=3).trunc_mix_beta(np.array([1.0, 0.0, 1.0, 0.0]))
        with pytest.raises(AssertionError):
            NonnegMean(N=4.5).trunc_mix_beta(np.array([1.0, 0.0]))
        with pytest.raises(MemoryError):
            NonnegMean(u=2.0, t=0.5, max_safe_dim=4).trunc_mix_beta(np.array([0.5, 1.0, 1.5, 0.5, 1.0]))

    def test_trunc_mix_beta_binomial(self):
        """Test TruncMix(Beta-Binomial) against exact posterior."""

        def _exact_bb_bets(x, N, a1, a2):
            """Independent exact oracle using scipy.stats.betabinom and hypergeom."""
            x = np.asarray(x, dtype=float)
            J = np.arange(N + 1)
            prior_pmf = sp.stats.betabinom.pmf(J, N, a1, a2)
            prior_pmf[J < math.ceil(N / 2)] = 0.0
            expected = np.zeros(len(x))
            j_t = 0
            for j, x_val in enumerate(x):
                t_adj = (N * 0.5 - j_t) / (N - j)
                if t_adj <= 0.0 or t_adj >= 1.0:
                    break
                post = prior_pmf * sp.stats.hypergeom.pmf(j_t, N, J, j)
                C = post.sum()
                eta_j = np.dot((J - j_t) / (N - j), post) / C if C > 0 else t_adj
                expected[j] = (eta_j - t_adj) / (t_adj * (1.0 - t_adj)) if eta_j > t_adj else 0.0
                j_t += int(x_val == 1.0)
            return expected

        # Exact verification: even N (full population, list input) and odd N against hypergeometric oracle
        cases = [
            (10, [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]),  # even N, list input, n == N
            (15, np.array([0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])),  # odd N
        ]
        for N_val, x_val in cases:
            for prior in [(1.0, 1.0), (0.1, 17.9)]:
                est = NonnegMean(N=N_val, u=1.0, t=0.5, prior=prior)
                bets = est.trunc_mix_beta_binomial(x_val)
                expected = _exact_bb_bets(x_val, N_val, *prior)
                np.testing.assert_allclose(bets, expected, rtol=1e-9, atol=1e-11)

        # Odd N must truncate at ceil(N/2), guaranteeing initial betting fraction is strictly positive
        assert NonnegMean(N=15, u=1.0, t=0.5, prior=(0.1, 17.9)).trunc_mix_beta_binomial([1.0])[0] > 0.0

        # Stress test and invariants: admissibility, rejection power, and predictability on larger WoR draw
        rng = np.random.default_rng(42)
        x_big = rng.choice([0.0, 1.0], size=200, p=[0.35, 0.65])
        test_big = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta_binomial, N=500, u=1.0, t=0.5)
        bets_big = test_big.trunc_mix_beta_binomial(x_big)
        _, _, _, m_big = test_big.sjm(500, 0.5, x_big)
        assert np.all(np.isfinite(bets_big))
        assert np.all((bets_big >= 0.0) & (bets_big <= 1.0 / m_big + 1e-12))
        p_big, p_hist = test_big.betting_mart(x_big)
        assert np.all(np.isfinite(p_hist)) and p_big < 0.05

        x_alt = x_big.copy()
        x_alt[-1] = 1.0 - x_alt[-1]
        np.testing.assert_array_equal(bets_big[:-1], test_big.trunc_mix_beta_binomial(x_alt)[:-1])

        # Boundary termination (WoR): all-1s and all-0s zero out bets once t_adj hits 0 or 1
        test_end = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta_binomial, N=10, u=1.0, t=0.5)
        bets_ones = test_end.trunc_mix_beta_binomial(np.ones(10))
        np.testing.assert_array_equal(bets_ones[5:], 0.0)
        assert test_end.betting_mart(np.ones(10))[1][-1] == 0.0

        bets_zeros = test_end.trunc_mix_beta_binomial(np.zeros(10))
        np.testing.assert_array_equal(bets_zeros[5:], 0.0)
        np.testing.assert_almost_equal(test_end.betting_mart(np.zeros(10))[0], 1.0)

        # Input validation and guards
        assert len(NonnegMean(N=10).trunc_mix_beta_binomial(np.array([]))) == 0
        with pytest.raises(ValueError):
            NonnegMean(N=np.inf).trunc_mix_beta_binomial(np.array([1.0, 0.0]))
        with pytest.raises(ValueError):
            NonnegMean(N=10).trunc_mix_beta_binomial(np.array([1.0, 0.5, 0.0]))
        with pytest.raises(ValueError):
            NonnegMean(N=10, u=2.0).trunc_mix_beta_binomial(np.array([1.0, 0.0]))
        with pytest.raises(ValueError):
            NonnegMean(N=10, t=0.4).trunc_mix_beta_binomial(np.array([1.0, 0.0]))
        with pytest.raises(ValueError):
            NonnegMean(N=10, prior=(0.0, 1.0)).trunc_mix_beta_binomial(np.array([1.0, 0.0]))
        with pytest.raises(AssertionError):
            NonnegMean(N=3).trunc_mix_beta_binomial(np.array([1.0, 0.0, 1.0, 0.0]))
        with pytest.raises(AssertionError):
            NonnegMean(N=4.5).trunc_mix_beta_binomial(np.array([1.0, 0.0]))

    def test_trunc_mix_dirichlet(self):
        """Test TruncMix(Dirichlet) against closed-form initial bet, 2D quadrature oracle, and WoR stress tests."""

        # Exact verification (initial draw, t_adj == 0.5): closed-form bet and (a_ones, a_zeros, a_halves) ordering
        init_bets = {}
        for prior in [(0.1, 15.9, 4.0), (2.0, 3.0, 2.0), (2.0, 8.0, 1.0), (2.0, 1.0, 8.0)]:
            a1, a0, ah = prior
            d = a1 + a0 + ah
            b_half = ah / d
            b_one = (a1 / d) * sp.special.betaincc(a1 + 1.0, a0, 0.5) / sp.special.betaincc(a1, a0, 0.5)
            b_zero = 1.0 - b_one - b_half
            expected_lam0 = max(0.0, 2.0 * (b_one - b_zero) / (b_one + b_zero))
            est = NonnegMean(N=100, u=1.0, t=0.5, prior=prior)
            bet0 = est.trunc_mix_dirichlet([1.0])[0]  # also checks Python list input
            np.testing.assert_allclose(bet0, expected_lam0, rtol=1e-6, atol=1e-8)
            init_bets[prior] = bet0
        # Swapping prior weight from 0.5s to 0s must strictly lower the initial bet
        assert init_bets[(2.0, 8.0, 1.0)] < init_bets[(2.0, 1.0, 8.0)]

        # Exact verification (multi-step): 2D simplex quadrature with numerical KL-minimising null
        N_small = 20
        prior_smooth = (2.0, 3.0, 2.0)
        x_small = np.array([1.0, 0.5, 0.0, 1.0, 0.5])
        est_quad = NonnegMean(N=N_small, u=1.0, t=0.5, prior=prior_smooth, n_nodes=40)
        est_def = NonnegMean(N=N_small, u=1.0, t=0.5, prior=prior_smooth, n_nodes=15)
        bets_quad = est_quad.trunc_mix_dirichlet(x_small)
        bets_def = est_def.trunc_mix_dirichlet(x_small)

        expected_small = np.zeros(len(x_small))
        j_t, k_t, u_t = 0, 0, 0
        _, _, _, m_small = est_quad.sjm(N_small, 0.5, x_small)
        for j, x_val in enumerate(x_small):
            a1, a0, ah = prior_smooth[0] + j_t, prior_smooth[1] + k_t, prior_smooth[2] + u_t
            t_adj = m_small[j]
            w_max = min(1.0, 2.0 * (1.0 - t_adj))
            lo_p1 = lambda w, ta=t_adj: max(0.0, ta - 0.5 * w)
            hi_p1 = lambda w: 1.0 - w
            dens = lambda p1, w, a1=a1, a0=a0, ah=ah: (p1 ** (a1 - 1)) * ((1 - w - p1) ** (a0 - 1)) * (w ** (ah - 1))
            C_ex, _ = integrate.dblquad(dens, 0.0, w_max, lo_p1, hi_p1, epsabs=1e-6, epsrel=1e-6)
            E1_ex, _ = integrate.dblquad(lambda p1, w: p1 * dens(p1, w), 0.0, w_max, lo_p1, hi_p1, epsabs=1e-6, epsrel=1e-6)
            Eh_ex, _ = integrate.dblquad(lambda p1, w: w * dens(p1, w), 0.0, w_max, lo_p1, hi_p1, epsabs=1e-6, epsrel=1e-6)
            b_ex = np.array([E1_ex / C_ex, 1.0 - (E1_ex + Eh_ex) / C_ex, Eh_ex / C_ex])

            # Minimize D_KL(b_ex || mu) over ternary null distributions mu = (p0 + delta, p0, 1 - delta - 2*p0)
            delta = (k_t - j_t) / (N_small - j)
            res = optimize.minimize_scalar(
                lambda p0, b=b_ex, d=delta: -(b[0] * np.log(p0 + d) + b[1] * np.log(p0) + b[2] * np.log(1.0 - d - 2.0 * p0)),
                bounds=(max(0.0, -delta), (1.0 - delta) / 2.0),
                method="bounded",
                options={"xatol": 1e-12},
            )
            p0_star = res.x
            mu_null = np.array([p0_star + delta, p0_star, 1.0 - 2.0 * p0_star - delta])
            expected_small[j] = max(0.0, (b_ex[0] / mu_null[0]) - (b_ex[1] / mu_null[1]))
            j_t += int(x_val == 1.0)
            k_t += int(x_val == 0.0)
            u_t += int(x_val == 0.5)

        np.testing.assert_allclose(bets_quad, expected_small, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(bets_def, expected_small, rtol=5e-3, atol=5e-3)

        # Near-binary prior (a_halves -> 0, mu_null[2] == 0) must still yield a positive bet
        bet_near_bin = NonnegMean(N=100, u=1.0, t=0.5, prior=(2.0, 2.0, 1e-15)).trunc_mix_dirichlet(np.array([1.0, 1.0]))
        assert np.all(bet_near_bin > 0.0)

        # Stress test and invariants: admissibility, rejection power, and predictability across 0%-100% half-votes (0<=p<=1)
        rng = np.random.default_rng(42)
        for N_val, p in [(200, 1.0), (500, 0.0), (1000, 0.75), (500, 0.25)]:
            p_rem = 1.0 - p
            x_stress = rng.choice([0.0, 0.5, 1.0], size=150, p=[0.25 * p_rem, p, 0.75 * p_rem])
            test = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_dirichlet, N=N_val, u=1.0, t=0.5)
            bets = test.trunc_mix_dirichlet(x_stress)
            _, _, _, m_stress = test.sjm(N_val, 0.5, x_stress)
            assert np.all(np.isfinite(bets))
            assert np.all((bets >= 0.0) & (bets <= 1.0 / m_stress + 1e-12))
            p_val, p_hist = test.betting_mart(x_stress)
            assert np.all(np.isfinite(p_hist))
            if p == 1.0:
                np.testing.assert_almost_equal(p_val, 1.0)
            elif p <= 0.25:
                assert p_val < 0.05

        # Predictability check on the final mixed sequence (p=0.25)
        x_alt = x_stress.copy()
        x_alt[-1] = 1.0 if x_alt[-1] != 1.0 else 0.0
        np.testing.assert_array_equal(bets[:-1], test.trunc_mix_dirichlet(x_alt)[:-1])

        # Boundary termination (WoR): bets zero out cleanly once t_adj reaches 0 or 1
        test_end = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_dirichlet, N=10, u=1.0, t=0.5)
        x_hi = np.array([1.0] * 6 + [0.0] * 4)
        bets_hi = test_end.trunc_mix_dirichlet(x_hi)
        np.testing.assert_array_equal(bets_hi[5:], 0.0)
        assert test_end.betting_mart(x_hi)[1][-1] == 0.0

        x_lo = np.array([0.0] * 6 + [1.0] * 4)
        bets_lo = test_end.trunc_mix_dirichlet(x_lo)
        np.testing.assert_array_equal(bets_lo[5:], 0.0)
        np.testing.assert_almost_equal(test_end.betting_mart(x_lo)[0], 1.0)

        # Input validation and guards
        assert len(NonnegMean(N=10).trunc_mix_dirichlet(np.array([]))) == 0
        with pytest.raises(ValueError):
            NonnegMean(N=np.inf).trunc_mix_dirichlet(np.array([1.0, 0.5, 0.0]))
        with pytest.raises(ValueError):
            NonnegMean(N=10).trunc_mix_dirichlet(np.array([1.0, 0.3, 0.0]))
        with pytest.raises(ValueError):
            NonnegMean(N=10, u=2.0).trunc_mix_dirichlet(np.array([1.0, 0.5, 0.0]))
        with pytest.raises(ValueError):
            NonnegMean(N=10, t=0.4).trunc_mix_dirichlet(np.array([1.0, 0.5, 0.0]))
        with pytest.raises(ValueError):
            NonnegMean(N=10, prior=(0.1, 0.0, 4.0)).trunc_mix_dirichlet(np.array([1.0, 0.5, 0.0]))
        with pytest.raises(AssertionError):
            NonnegMean(N=3).trunc_mix_dirichlet(np.array([1.0, 0.5, 0.0, 1.0]))
        with pytest.raises(AssertionError):
            NonnegMean(N=4.5).trunc_mix_dirichlet(np.array([1.0, 0.5]))
    
##########################################################################################
if __name__ == "__main__":
    sys.exit(pytest.main(["-qq"], plugins=None))
