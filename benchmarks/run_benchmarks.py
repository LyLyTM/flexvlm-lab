import sys
from fractions import Fraction as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flexvlm_lab.core import *  # noqa: F403

def pct(x): return f"{float(x)*100:.2f}%"

print("== 1. Headline pair (R, C) ==")
for r, c in [(R_LO, C_LO), (R_HI, C_HI)]:
    print(f"R={pct(r)} C={pct(c)} J={float(youden(r,c)):.4f} "
          f"balanced={pct(balanced(r,c))} miss={pct(1-r)} false={pct(1-c)}")
print("always-reorient J=0, never-reorient J=0 (trivial strategies)")

print("\n== 2. Prevalence census (R=77%, C=94%) ==")
for pi, acc, never, always, prec in census_prevalence():
    print(f"pi={float(pi):.2f} acc={pct(acc)} never={pct(never)} "
          f"always={pct(always)} reorient-precision={pct(prec)}")

print("\n== 3. Break-even prevalence ==")
for r, c in [(R_LO, C_LO), (R_HI, C_HI)]:
    print(f"R={pct(r)} C={pct(c)}: beat never if pi>{pct(pi_beat_never(r,c))}, "
          f"beat always if pi<{pct(pi_beat_always(r,c))}")

print("\n== 4. Long turn: >=1 miss / >=1 false (R=77%, C=94%) ==")
for m, miss, false in census_long_turn():
    print(f"m={m:2d} P(miss>=1)={pct(miss)} P(false>=1)={pct(false)}")

print("\n== 5. Per-tick hazard implied by timely rate ==")
for name, rate in [("baseline ceil", BASELINE_CEIL), ("OOD base", OOD_BASE),
                   ("OOD flex", OOD_FLEX), ("main lo", R_LO), ("main hi", R_HI)]:
    print(name, pct(rate), "h(k=1,2,4)=",
          [round(hazard(rate, k), 4) for k in (1, 2, 4)])

print("\n== 6. Scaling 4B->27B (endpoints, pairing unknown) ==")
print(f"R +5.75pp = {pp_per_doubling(R_LO,R_HI):.2f} pp/doubling; "
      f"C +1.90pp = {pp_per_doubling(C_LO,C_HI):.2f} pp/doubling")
b = params_for_target_pp(79.81, 90, pp_per_doubling(R_LO, R_HI))
print(f"log-linear toy: 90% R needs ~{b:.0f}B params (do not trust)")

print("\n== 7. Out-of-domain ==")
print(f"OOD {pct(OOD_FLEX)} vs base {pct(OOD_BASE)}: "
      f"x{float(OOD_FLEX/OOD_BASE):.2f}, +{float(OOD_FLEX-OOD_BASE)*100:.2f}pp, "
      f"retention vs main {pct(ood_retention(OOD_FLEX,R_HI))}-{pct(ood_retention(OOD_FLEX,R_LO))}")

print("\n== 8. External controller (capability inversion) ==")
for a in [F(1,2), F(3,4), F(9,10), F(1)]:
    print(f"controller recall {pct(a)} x VLM 90% -> R={pct(controller_combined(a, F(9,10)))}")
print(f"to match R=77% with VLM 90%: controller recall >= "
      f"{pct(controller_breakeven(F(77,100), F(9,10)))}")

print("\n== 9. Check interval vs timely window=4 ticks, h=1/4 ==")
for k, checks, timely_p, cost in census_check_interval():
    print(f"k={k} checks={checks} timely={pct(timely_p)} rel.cost={float(cost):.3f}")

print("\n== 10. Binomial SE at n=1644 (test size via search) ==")
print(f"SE(R=77%)={se_binomial(F(77,100),1644)*100:.2f}pp "
      f"SE(C=94%)={se_binomial(F(94,100),1644)*100:.2f}pp")
