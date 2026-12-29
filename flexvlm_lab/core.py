"""Exact toy models around FlexVLMs headline numbers (arXiv:2612.40807).

Only the abstract was read. Nothing here reproduces the paper's models,
data, or measurements; it formalises the arithmetic around the reported
rates with exact fractions so every claim can be checked.
"""
from fractions import Fraction as F
import math

# Headline rates from the abstract (exact decimals).
R_LO, R_HI = F(7406, 10000), F(7981, 10000)      # timely reorientation
C_LO, C_HI = F(9343, 10000), F(9533, 10000)      # appropriate continuation
BASELINE_CEIL = F(10, 100)                        # all 10 baselines < 10%
OOD_FLEX, OOD_BASE = F(2455, 10000), F(898, 10000)
SIZES_B = (4, 9, 27)


def youden(r, c):
    """J = R + C - 1. Always-reorient and never-reorient both give J = 0."""
    return r + c - 1


def balanced(r, c):
    return (r + c) / 2


def accuracy(pi, r, c):
    """Overall accuracy when a fraction pi of checkpoints have a real event."""
    return pi * r + (1 - pi) * c


def reorient_precision(pi, r, c):
    """Share of reorientations that were warranted, at event prevalence pi."""
    tp = pi * r
    fp = (1 - pi) * (1 - c)
    return tp / (tp + fp)


def pi_beat_never(r, c):
    """Prevalence above which Flex beats always-continue on raw accuracy."""
    return (1 - c) / (r + 1 - c)


def pi_beat_always(r, c):
    """Prevalence below which Flex beats always-reorient on raw accuracy."""
    return c / (c + 1 - r)


def at_least_one_miss(r, m):
    """P(miss >= 1 of m events in one long turn), independent checkpoints."""
    return 1 - r ** m


def at_least_one_false(c, n):
    """P(false reorientation >= 1 over n pre-event controls)."""
    return 1 - c ** n


def hazard(rate, k):
    """Per-tick detection hazard h with 1-(1-h)^k = rate (float)."""
    return 1 - (1 - float(rate)) ** (1 / k)


def timely(h, k):
    """P(detect within k ticks) at per-tick hazard h (exact for Fraction h)."""
    return 1 - (1 - h) ** k


def pp_per_doubling(lo, hi, size_lo=4, size_hi=27):
    """Percentage points gained per parameter doubling (float, endpoints)."""
    return float(hi - lo) * 100 / math.log2(size_hi / size_lo)


def params_for_target_pp(current_pp, target_pp, pp_per_dbl, current_b=27):
    """Toy log-linear extrapolation: billions of params to reach target."""
    return current_b * 2 ** ((target_pp - current_pp) / pp_per_dbl)


def ood_retention(ood, main):
    return ood / main


def controller_combined(a, r_if_flagged):
    """External controller flags event w.p. a; VLM reorients w.p. r if flagged."""
    return a * r_if_flagged


def controller_breakeven(target_r, r_if_flagged):
    """Controller recall needed to match target reorientation rate."""
    return target_r / r_if_flagged


def se_binomial(p, n):
    return math.sqrt(float(p) * (1 - float(p)) / n)


def census_prevalence(r=F(77, 100), c=F(94, 100)):
    """Rows: prevalence, accuracy, never-acc, always-acc, precision."""
    rows = []
    for pi in [F(1, 100), F(1, 20), F(1, 10), F(1, 4), F(1, 2), F(3, 4)]:
        rows.append((pi, accuracy(pi, r, c), 1 - pi, pi,
                     reorient_precision(pi, r, c)))
    return rows


def census_long_turn(r=F(77, 100), c=F(94, 100)):
    return [(m, at_least_one_miss(r, m), at_least_one_false(c, m))
            for m in (1, 2, 3, 5, 10, 20)]


def census_check_interval(h=F(1, 4), window=4):
    """Check every k ticks: timely if a check lands in window & detects.

    Toy: event uniform in interval, checks at multiples of k; number of
    checks inside a `window`-tick timely window is window//k (floor).
    """
    rows = []
    for k in (1, 2, 3, 4, 6, 8):
        checks = window // k
        rows.append((k, checks, timely(h, checks) if checks else F(0),
                     F(1, k)))  # relative compute cost
    return rows
