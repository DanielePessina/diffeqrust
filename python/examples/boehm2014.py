"""How STAT5A and STAT5B pair up and enter the nucleus after a dose of Epo.

M. E. Boehm et al., Journal of Proteome Research 13 (2014), 5685: https://doi.org/10.1021/pr5006923.
The numbers are those of the problem Boehm_JProteomeRes2014 in the PEtab benchmark collection. Times are in minutes.
"""
import numpy as np

from diffeqrust import Model

CYTOPLASM, NUCLEUS = 1.4, 0.45  # Volumes.
PARAMETERS = {
    "Epo_degradation": 0.026982514033029,
    "k_phos": 15766.5070195731,
    "k_imp_homo": 97749.3794024716,
    "k_imp_hetero": 0.0163679184468,
    "k_exp_homo": 0.006170228086381,
    "k_exp_hetero": 1.00067973851508e-05,
    "ratio": 0.693,  # The part of STAT5 that is STAT5A.
}


def rhs(t, y, p):
    epo = 1.25e-7 * np.exp(-p.Epo_degradation * t)
    # Two molecules get phosphate and form a pair. Amounts per minute.
    pair_AA = CYTOPLASM * p.k_phos * epo * y.STAT5A**2
    pair_AB = CYTOPLASM * p.k_phos * epo * y.STAT5A * y.STAT5B
    pair_BB = CYTOPLASM * p.k_phos * epo * y.STAT5B**2
    # Pairs enter the nucleus.
    enter_AA = CYTOPLASM * p.k_imp_homo * y.pApA
    enter_AB = CYTOPLASM * p.k_imp_hetero * y.pApB
    enter_BB = CYTOPLASM * p.k_imp_homo * y.pBpB
    # They fall apart, lose the phosphate and leave it.
    leave_AA = NUCLEUS * p.k_exp_homo * y.nucpApA
    leave_AB = NUCLEUS * p.k_exp_hetero * y.nucpApB
    leave_BB = NUCLEUS * p.k_exp_homo * y.nucpBpB
    # The states are concentrations: amounts divided by the volume.
    return {
        "STAT5A": (-2 * pair_AA - pair_AB + 2 * leave_AA + leave_AB) / CYTOPLASM,
        "STAT5B": (-2 * pair_BB - pair_AB + 2 * leave_BB + leave_AB) / CYTOPLASM,
        "pApB": (pair_AB - enter_AB) / CYTOPLASM,
        "pApA": (pair_AA - enter_AA) / CYTOPLASM,
        "pBpB": (pair_BB - enter_BB) / CYTOPLASM,
        "nucpApA": (enter_AA - leave_AA) / NUCLEUS,
        "nucpApB": (enter_AB - leave_AB) / NUCLEUS,
        "nucpBpB": (enter_BB - leave_BB) / NUCLEUS,
    }


def start(p):
    pairs = dict.fromkeys(["pApB", "pApA", "pBpB", "nucpApA", "nucpApB", "nucpBpB"], 0.0)
    return {"STAT5A": 207.6 * p.ratio, "STAT5B": 207.6 * (1 - p.ratio), **pairs}


def measured(t, y, p):
    """What the instrument sees, in percent: STAT5A with phosphate, STAT5B with phosphate, and STAT5A among all STAT5."""
    a, b = 0.107, 1 - 0.107  # How well it sees each kind.
    seen_A = y.STAT5A * a + 2 * y.pApA * a + y.pApB
    seen_B = y.STAT5B * b + 2 * y.pBpB * b + y.pApB
    return {
        "pSTAT5A": 100 * (2 * y.pApA * a + y.pApB) / seen_A,
        "pSTAT5B": 100 * (2 * y.pBpB * b + y.pApB) / seen_B,
        "rSTAT5A": 100 * seen_A / (seen_A + seen_B),
    }


if __name__ == "__main__":
    model = Model(rhs, start, PARAMETERS, outputs=measured)
    result = model.solve(np.linspace(0, 240, 9))
    print("minutes  pSTAT5A %  pSTAT5B %  STAT5A %")
    for t, *row in zip(result.t, *result.outputs.values()):
        print(f"{t:7.0f}  {row[0]:9.2f}  {row[1]:9.2f}  {row[2]:8.2f}")
