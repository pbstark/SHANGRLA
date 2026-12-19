"""Minimal two-candidate polling-audit example using ALPHA with shrink_trunc.

Run with ``python examples/alpha_shrink_trunc_audit.py`` from an environment
where SHANGRLA is installed.

The synthetic population has 1,000 ballots, of which 700 support the reported
winner. Replace the generated sample with a uniformly random sample drawn
without replacement, encoded as 1 for a vote for the reported winner and 0
otherwise, to adapt this example to an actual audit.
"""

import numpy as np

from shangrla.core.NonnegMean import NonnegMean


def main():
    population_size = 1_000
    winner_votes = 700
    sample_size = 250
    risk_limit = 0.05

    population = np.concatenate(
        (
            np.ones(winner_votes, dtype=float),
            np.zeros(population_size - winner_votes, dtype=float),
        )
    )
    sample = np.random.default_rng(2026).permutation(population)[:sample_size]

    test = NonnegMean(
        test=NonnegMean.alpha_mart,
        estim=NonnegMean.shrink_trunc,
        N=population_size,
        u=1.0,
        t=0.5,
        d=200,
        eta=0.51,
    )
    p_value, p_history = test.alpha_mart(sample)

    crossings = np.flatnonzero(p_history <= risk_limit)
    if crossings.size:
        stopping_sample_size = crossings[0] + 1
        print(
            f"Reject the null at risk limit {risk_limit:.1%} "
            f"after {stopping_sample_size} ballots (p-value {p_history[crossings[0]]:.4g})."
        )
    else:
        print(
            f"Do not reject the null after {sample_size} ballots "
            f"(p-value {p_value:.4g}); continue the audit or conduct a full hand count."
        )


if __name__ == "__main__":
    main()
