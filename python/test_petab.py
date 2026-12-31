"""Models and tables from PEtab files. `workflows/test_fit_petab.py` compares the likelihoods with the published ones."""
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

libsbml = pytest.importorskip("libsbml")
pytest.importorskip("petab")
sys.path.insert(0, str(Path(__file__).parent / "examples"))
import boehm2014
from diffeqrust import BDF
from diffeqrust.petab import read
from diffeqrust.sbml import Network
from tables import end, table

FILES = Path(__file__).parent / "petab_problems"


@pytest.fixture(scope="module")
def problems():
    return {name: read(FILES / name / "problem.yaml") for name in ("boehm", "fujita")}


def test_boehm_is_the_model_written_by_hand(problems):
    model = problems["boehm"].model
    p = {**model.parameters, **{
        "Epo_degradation_BaF3": 0.03, "k_phos": 1.5e4, "k_imp_homo": 9e4, "k_imp_hetero": 0.02, "k_exp_homo": 0.006, "k_exp_hetero": 1e-5}}
    hand = boehm2014.Model(boehm2014.rhs, boehm2014.start, boehm2014.PARAMETERS)
    q = [p[n] for n in ("Epo_degradation_BaF3", "k_phos", "k_imp_homo", "k_imp_hetero", "k_exp_homo", "k_exp_hetero", "ratio")]
    y = np.arange(1.0, 9.0)
    mine = dict(zip(model._states, model.f(7.0, [dict(zip(hand._states, y))[s] for s in model._states], p)))
    np.testing.assert_allclose([mine[s] for s in hand._states], hand.f(7.0, y, q), rtol=1e-12)


def test_conditions_of_fujita(problems):
    p = problems["fujita"]
    assert len(p.experiments) == 6 and len(p.measurements) == 144 and len(p.unknown) == len(p.nominal) == 19
    assert [e.parameters["EGF_0"] for e in p.experiments] == [0.1, 0.3, 1.0, 3.0, 10.0, 30.0] and p.experiments[0].name and len(p.experiments[0].t) == 8
    # A scale and the noise only hold for a measurement. The equations do not have them, so the solver does not either.
    m = p.measurements[0]
    assert m["noise"] == 0.01 and m["observable"] == "pEGFR_tot" and m["experiment"] == 0 and set(m["parameters"]) <= set(p.model.parameters)
    assert not any(p.model._matters[p.model._parameters[name]] for name in m["parameters"])


def test_a_pulse_in_fujita_ends_at_its_instant(problems):
    # The table has pulses of 60 seconds. One solve has to equal two, of which the second one has no EGF.
    model = problems["fujita"].model
    p = {"EGF_0": 30.0, "EGF_rate": 0.0, "EGF_end": 60.0}
    options = dict(solver=BDF(rtol=1e-10, atol=1e-8))
    whole = model.solve([0, 60, 61, 600], p, **options)
    first = model.solve([0, 60], {**p, "EGF_end": 1e4}, **options)
    second = model.solve([60, 61, 600], {**p, "EGF_0": 0.0}, start=end(first), **options)
    np.testing.assert_allclose(table(whole)[1:], table(second), rtol=1e-6, atol=1e-6)
    assert whole.stats["condition_changes"] == 1


HEAD = '<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4"><model id="m">'
TIME = '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time"> t </csymbol>'
MATH = '<math xmlns="http://www.w3.org/1998/Math/MathML">'
FUNCTIONS = f'<listOfFunctionDefinitions><functionDefinition id="double">{MATH}<lambda><bvar><ci>a</ci></bvar><ci>a</ci></lambda></math></functionDefinition></listOfFunctionDefinitions>'


def network(rate=f"<piecewise><piece><ci>k</ci><apply><leq/>{TIME}<ci>stop</ci></apply></piece><otherwise><cn>0</cn></otherwise></piecewise>",
            volume=2, species="", functions="", rules="", after=""):
    """x is made at the given rate, from nothing."""
    text = f'''{HEAD}{functions}<listOfCompartments><compartment id="v" size="{volume}"/></listOfCompartments>
        <listOfSpecies><species id="x" compartment="v" initialConcentration="1" {species}/></listOfSpecies>
        <listOfParameters><parameter id="k" value="3"/><parameter id="stop" value="2.3"/><parameter id="r" value="0" constant="false"/></listOfParameters>
        {rules}<listOfReactions><reaction id="make" reversible="false"><listOfProducts><speciesReference species="x"/></listOfProducts>
        <kineticLaw>{MATH}{rate}</math></kineticLaw></reaction></listOfReactions>{after}</model></sbml>'''
    document = libsbml.readSBMLFromString(text)
    assert document.getNumErrors(libsbml.LIBSBML_SEV_ERROR) == 0, document.getErrorLog().toString()
    found = Network(document.getModel())
    found.document = document  # libSBML frees the model with it.
    return found


@pytest.mark.parametrize("stop", [2.3, np.pi, 1e-3])
def test_a_step_in_time_is_met_exactly(stop):
    # The amount grows by 3 per time until then. Straight lines are solved without error, so only a missed instant would show.
    r = network().model().solve([0, 5], {"stop": stop}, solver=BDF(rtol=1e-6, atol=1e-6))
    np.testing.assert_allclose(r.y["x"][-1], 1 + 3 * stop / 2, rtol=1e-13)


def test_what_is_not_supported_is_named():
    rule = lambda kind, attribute="": f"<listOfRules><{kind} {attribute}>{MATH}<cn>1</cn></math></{kind}></listOfRules>"
    event = f"<listOfEvents><event><trigger>{MATH}<apply><gt/>{TIME}<cn>1</cn></apply></math></trigger><listOfEventAssignments><eventAssignment variable=\"r\">{MATH}<cn>1</cn></math></eventAssignment></listOfEventAssignments></event></listOfEvents>"
    for change, message in [
        (dict(after=event), "event"),
        (dict(rules=rule("rateRule", 'variable="r"')), "rateRule"),
        (dict(functions=FUNCTIONS), "functionDefinition"),
        (dict(species='boundaryCondition="true"'), "reactions do not change.*'x'"),
        (dict(species='hasOnlySubstanceUnits="true"'), "amount instead of a concentration.*'x'"),
        (dict(rate="<apply><sin/><ci>k</ci></apply>"), "sin"),
        (dict(rate=f"<piecewise><piece><ci>k</ci><apply><leq/>{TIME}<ci>stop</ci></apply></piece></piecewise>"), "without `otherwise`"),
    ]:
        with pytest.raises(NotImplementedError, match=message):
            network(**change).model()


def test_an_unknown_of_one_condition(tmp_path):
    # `EGF_0` is unknown in the first condition, and called `dose` there.
    shutil.copytree(FILES / "fujita", tmp_path / "f")
    for file, old, new in [("conditions.tsv", "ng/mL\t0.1\t", "ng/mL\tdose\t"), ("parameters.tsv", "EGFR_turnover\t", "dose\t\tlog10\t0.01\t10\t0.1\t1\t\t\t\nEGFR_turnover\t")]:
        text = (tmp_path / "f" / file).read_text()
        assert old in text
        (tmp_path / "f" / file).write_text(text.replace(old, new, 1))
    p = read(tmp_path / "f" / "problem.yaml")
    assert "dose" in p.unknown and [e.parameters["EGF_0"] for e in p.experiments] == ["dose", 0.3, 1.0, 3.0, 10.0, 30.0]


def test_what_the_tables_have_too_much_is_named(tmp_path):
    def changed(name, file, old, new):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        shutil.copytree(FILES / name, folder)
        text = (folder / file).read_text()
        assert old in text
        (folder / file).write_text(text.replace(old, new, 1))
        return folder / "problem.yaml"

    for change, message in [
        (("boehm", "observables.tsv", "lin\tnormal", "log10\tnormal"), "observableTransformation 'log10'"),
        (("boehm", "observables.tsv", "lin\tnormal", "lin\tlaplace"), "noiseDistribution 'laplace'"),
        (("boehm", "measurements.tsv", "pSTAT5A_rel\t\tmodel1_data1", "pSTAT5A_rel\tmodel1_data1\tmodel1_data1"), "'preequilibrationConditionId'"),
        (("boehm", "measurements.tsv", "\t240.0\t", "\tinf\t"), "infinite time"),
    ]:
        with pytest.raises(NotImplementedError, match=message):
            read(changed(*change))
