import sys, unittest
from fractions import Fraction as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flexvlm_lab.core import *  # noqa: F403


class TestFlex(unittest.TestCase):
    def test_youden_range(self):
        self.assertEqual(youden(R_LO, C_LO), F(6749, 10000))
        self.assertEqual(youden(R_HI, C_HI), F(7514, 10000))

    def test_trivial_strategies_zero_j(self):
        self.assertEqual(youden(F(1), F(0)), 0)   # always reorient
        self.assertEqual(youden(F(0), F(1)), 0)   # never reorient

    def test_balanced(self):
        self.assertAlmostEqual(float(balanced(R_LO, C_LO)), 0.83745)
        self.assertAlmostEqual(float(balanced(R_HI, C_HI)), 0.8757)

    def test_miss_and_false(self):
        self.assertEqual(1 - R_HI, F(2019, 10000))
        self.assertEqual(1 - C_LO, F(657, 10000))

    def test_accuracy_midpoint(self):
        self.assertEqual(accuracy(F(1, 2), F(77, 100), F(94, 100)), F(171, 200))

    def test_precision_rare_events(self):
        p = reorient_precision(F(1, 20), F(77, 100), F(94, 100))
        self.assertAlmostEqual(float(p), 0.4031, places=3)
        p2 = reorient_precision(F(1, 2), F(77, 100), F(94, 100))
        self.assertAlmostEqual(float(p2), 0.9277, places=3)

    def test_pi_beat_never(self):
        self.assertAlmostEqual(float(pi_beat_never(R_LO, C_LO)), 0.0815, places=3)
        self.assertAlmostEqual(float(pi_beat_never(R_HI, C_HI)), 0.0553, places=3)

    def test_pi_beat_always(self):
        self.assertAlmostEqual(float(pi_beat_always(R_LO, C_LO)), 0.7827, places=3)

    def test_never_wins_when_events_rare(self):
        pi = F(1, 20)
        self.assertLess(accuracy(pi, F(77, 100), F(94, 100)), 1 - pi)

    def test_long_turn_miss(self):
        self.assertAlmostEqual(float(at_least_one_miss(F(77, 100), 3)), 0.5435, places=3)
        self.assertAlmostEqual(float(at_least_one_miss(F(77, 100), 10)), 0.9267, places=3)

    def test_long_turn_false(self):
        self.assertAlmostEqual(float(at_least_one_false(F(94, 100), 10)), 0.4614, places=3)

    def test_hazard_inverts_timely(self):
        h = hazard(R_LO, 4)
        self.assertAlmostEqual(1 - (1 - h) ** 4, float(R_LO), places=9)

    def test_timely_exact(self):
        self.assertEqual(timely(F(1, 2), 2), F(3, 4))
        self.assertEqual(timely(F(1, 4), 4), 1 - F(81, 256))

    def test_baseline_hazard_small(self):
        self.assertLess(hazard(BASELINE_CEIL, 4), 0.027)
        self.assertGreater(hazard(R_LO, 4), 0.28)

    def test_pp_per_doubling(self):
        self.assertAlmostEqual(pp_per_doubling(R_LO, R_HI), 2.087, places=2)
        self.assertAlmostEqual(pp_per_doubling(C_LO, C_HI), 0.690, places=2)

    def test_params_extrapolation_huge(self):
        b = params_for_target_pp(79.81, 90, pp_per_doubling(R_LO, R_HI))
        self.assertGreater(b, 700)
        self.assertLess(b, 900)

    def test_ood(self):
        self.assertAlmostEqual(float(OOD_FLEX / OOD_BASE), 2.734, places=2)
        self.assertAlmostEqual(float(ood_retention(OOD_FLEX, R_HI)), 0.3076, places=3)
        self.assertEqual(OOD_FLEX - OOD_BASE, F(1557, 10000))

    def test_controller(self):
        self.assertEqual(controller_combined(F(9, 10), F(9, 10)), F(81, 100))
        a = controller_breakeven(F(77, 100), F(9, 10))
        self.assertAlmostEqual(float(a), 0.8556, places=3)

    def test_controller_cap(self):
        # Controller recall a caps reorientation no matter the VLM.
        self.assertLessEqual(controller_combined(F(1, 2), F(1)), F(1, 2))

    def test_se(self):
        self.assertAlmostEqual(se_binomial(F(77, 100), 1644), 0.01038, places=4)

    def test_census_prevalence_shape(self):
        rows = census_prevalence()
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(0 < float(r[4]) < 1 for r in rows))

    def test_census_long_turn_monotone(self):
        rows = census_long_turn()
        misses = [float(r[1]) for r in rows]
        self.assertEqual(misses, sorted(misses))

    def test_check_interval(self):
        rows = census_check_interval()
        self.assertEqual(rows[0][1], 4)          # k=1: 4 checks in window
        self.assertEqual(rows[-1][2], 0)         # k=8 > window: never timely
        self.assertGreater(rows[0][2], rows[2][2])

    def test_sizes(self):
        self.assertEqual(SIZES_B, (4, 9, 27))
        self.assertAlmostEqual(27 / 4, 6.75)


if __name__ == "__main__":
    unittest.main()
