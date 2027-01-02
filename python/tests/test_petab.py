"""Models and tables from PEtab files. `workflows/test_fit_petab.py` compares the likelihoods with the published ones."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

libsbml = pytest.importorskip("libsbml")
pytest.importorskip("petab")
sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import boehm2014
from diffeqrust import BDF
from diffeqrust.petab import Prior, read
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
# double(a) = 2 a
FUNCTIONS = f'<listOfFunctionDefinitions><functionDefinition id="double">{MATH}<lambda><bvar><ci>a</ci></bvar><apply><times/><cn>2</cn><ci>a</ci></apply></lambda></math></functionDefinition></listOfFunctionDefinitions>'


def network(rate=f"<piecewise><piece><ci>k</ci><apply><leq/>{TIME}<ci>stop</ci></apply></piece><otherwise><cn>0</cn></otherwise></piecewise>",
            volume=2, species='initialConcentration="1"', functions="", rules="", after="", product="x"):
    """x is made at the given rate, from nothing."""
    text = f'''{HEAD}{functions}<listOfCompartments><compartment id="v" size="{volume}"/></listOfCompartments>
        <listOfSpecies><species id="x" compartment="v" {species}/></listOfSpecies>
        <listOfParameters><parameter id="k" value="3"/><parameter id="stop" value="2.3"/><parameter id="r" value="0" constant="false"/></listOfParameters>
        {rules}<listOfReactions><reaction id="make" reversible="false"><listOfProducts><speciesReference species="{product}"/></listOfProducts>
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


def test_pieces_that_leave_nothing_out_need_no_otherwise():
    piece = lambda value, comparison: f"<piece><cn>{value}</cn><apply><{comparison}/>{TIME}<ci>stop</ci></apply></piece>"
    r = network(rate=f"<piecewise>{piece(3, 'leq')}{piece(0, 'gt')}</piecewise>").model().solve([0, 5], {"stop": 2.0}, solver=BDF(rtol=1e-6, atol=1e-6))
    np.testing.assert_allclose(r.y["x"][-1], 1 + 3 * 2 / 2, rtol=1e-13)


@pytest.mark.parametrize("first, start", [('initialConcentration="1"', 1.0), ('initialAmount="2"', 1.0)])
def test_a_species_as_an_amount(first, start):
    # It goes away at a rate that reads it. As an amount it is twice the concentration, as the volume is 2, and so is what the rate reads.
    rate = "<apply><times/><cn>-0.5</cn><ci>x</ci></apply>"
    options = dict(solver=BDF(rtol=1e-10, atol=1e-12))
    amount = network(rate=rate, species=f'{first} hasOnlySubstanceUnits="true"').model().solve([0, 2], **options)
    np.testing.assert_allclose(amount.y["x"], 2 * start * np.exp([0, -0.5 * 2]), rtol=1e-8)
    concentration = network(rate=rate, species=first).model().solve([0, 2], **options)
    np.testing.assert_allclose(concentration.y["x"], start * np.exp([0, -0.5 * 2 / 2]), rtol=1e-8)


@pytest.mark.parametrize("name, value", [("sin", np.sin(3)), ("cos", np.cos(3)), ("tan", np.tan(3)), ("ln", np.log(3)), ("exp", np.exp(3))])
def test_functions_and_pi(name, value):
    rate = f"<apply><times/><pi/><apply><{name}/><ci>k</ci></apply></apply>"
    np.testing.assert_allclose(network(rate=rate).model().f(0.0, [1.0], {"k": 3.0, "stop": 0.0}), [np.pi * value / 2], rtol=1e-14)


def test_functions_of_the_file():
    rate = "<apply><ci>double</ci><apply><ci>double</ci><ci>k</ci></apply></apply>"
    np.testing.assert_allclose(network(rate=rate, functions=FUNCTIONS).model().f(0.0, [1.0], {"k": 3.0, "stop": 0.0}), [4 * 3 / 2], rtol=1e-14)


def test_a_parameter_worked_out_at_the_start():
    # r = 2 k + x + t at the start, and it stays that when x and t go on.
    start = f"<apply><plus/><apply><times/><cn>2</cn><ci>k</ci></apply><ci>x</ci>{TIME}</apply>"
    model = network(rate="<ci>r</ci>", rules=f'<listOfInitialAssignments><initialAssignment symbol="r">{MATH}{start}</math></initialAssignment></listOfInitialAssignments>').model()
    assert "r" not in model.parameters
    r = model.solve([0, 5], {"k": 4.0}, sensitivities=["k"])
    np.testing.assert_allclose([r.y["x"][-1], r.sensitivities.y["x"]["k"][-1]], [1 + 5 * 9 / 2, 5 * 2 / 2], rtol=1e-10)


def event(trigger, changes, more=""):
    """An event of SBML. `changes` has pairs of a name and a formula."""
    new = "".join(f'<eventAssignment variable="{name}">{MATH}{formula}</math></eventAssignment>' for name, formula in changes)
    return f"<listOfEvents><event id=\"e\"><trigger>{MATH}{trigger}</math></trigger>{more}<listOfEventAssignments>{new}</listOfEventAssignments></event></listOfEvents>"


LATE = f"<apply><geq/>{TIME}<ci>stop</ci></apply>"


def test_an_event_changes_a_species_and_a_parameter():
    # Until 2.3, x grows by 3 / 2. Then it is halved and r, which was 0, becomes its old value: the rate is then r.
    old = 1 + 3 * 2.3 / 2
    after = event(LATE, [("x", "<apply><divide/><ci>x</ci><cn>2</cn></apply>"), ("r", "<ci>x</ci>")])
    rate = f"<piecewise><piece><ci>k</ci><apply><lt/>{TIME}<ci>stop</ci></apply></piece><otherwise><ci>r</ci></otherwise></piecewise>"
    r = network(rate=rate, after=after).model().solve([0, 2, 5])
    np.testing.assert_allclose(r.y["x"], [1, 4, old / 2 + old * 2.7 / 2], rtol=1e-6)
    np.testing.assert_allclose(r.y["r"], [0, 0, old], rtol=1e-6)
    np.testing.assert_allclose(r.event_times["e"], [2.3], rtol=1e-12)


def test_an_event_where_a_state_falls_below_a_limit():
    # It happens once for each time that the comparison begins to hold, and not at the start, where it holds already.
    after = event("<apply><lt/><ci>x</ci><cn>2</cn></apply>", [("x", "<cn>4</cn>")])
    r = network(rate="<apply><minus/><ci>k</ci></apply>", species='initialConcentration="1"', after=after).model().solve([0, 1])
    assert r.event_times["e"].size == 0
    r = network(rate="<apply><minus/><ci>k</ci></apply>", species='initialConcentration="3"', after=after).model().solve([0, 3])
    np.testing.assert_allclose(r.event_times["e"], [2 / 3, 2 / 3 + 4 / 3], rtol=1e-6)


def test_the_rate_of_a_parameter():
    rule = f'<listOfRules><rateRule variable="r">{MATH}<apply><minus/><ci>x</ci></apply></math></rateRule></listOfRules>'
    model = network(rate="<cn>0</cn>", rules=rule).model()
    r = model.solve([0, 5])
    assert "r" not in model.parameters
    np.testing.assert_allclose(r.y["r"], [0, -5], rtol=1e-8)


@pytest.mark.parametrize("after, message", [
    (event(LATE, [("x", "<cn>0</cn>")], more=f"<delay>{MATH}<cn>1</cn></math></delay>"), "delay"),
    (event(f"<apply><and/>{LATE}<apply><lt/><ci>x</ci><cn>1</cn></apply></apply>", [("x", "<cn>0</cn>")]), "a trigger that is not one comparison"),
])
def test_events_that_are_not_supported(after, message):
    with pytest.raises(NotImplementedError, match=message):
        network(after=after)


def test_a_condition_gives_a_parameter_that_the_file_works_out():
    # And an empty entry for a state leaves its start to the model.
    p = read(FILES / "liu" / "problem.yaml")
    assert p.model.parameters["u_2"] and [e.parameters["u_2"] for e in p.experiments] == [1e9, 0.0]
    assert [p.model.solve([0.0, 1.0], e.parameters).y["V"][0] for e in p.experiments] == [1e9, 0.0]


def test_an_empty_entry_for_a_state(changed):
    first = (FILES / "armistead" / "conditions.tsv").read_text()
    assert "0.988" in first
    p = read(changed("armistead", "conditions.tsv", "0.988", ""))
    assert "initial_Cer" not in p.experiments[0].parameters and "initial_Cer" in p.experiments[1].parameters
    assert np.isfinite(p.model.parameters["initial_Cer"])


def test_a_species_that_reactions_do_not_change():
    r = network(species='initialConcentration="1" boundaryCondition="true"').model().solve([0, 5])
    assert r.y["x"].tolist() == [1.0, 1.0]


def test_a_species_from_a_rule():
    # x = k + time is no state, and the observable and the rate of `other` read it.
    rule = f'<listOfRules><assignmentRule variable="x">{MATH}<apply><plus/><ci>k</ci>{TIME}</apply></math></assignmentRule></listOfRules>'
    found = network(rate="<ci>x</ci>", rules=rule, species='boundaryCondition="true"/><species id="other" compartment="v" initialConcentration="0"', product="other")
    model = found.model(outputs=lambda t, y, p: {"seen": found.values(t, y, p)["x"]})
    r = model.solve([0, 2], solver=BDF(rtol=1e-10, atol=1e-12))
    assert list(model._states) == ["other"]
    np.testing.assert_allclose(r.outputs["seen"], [3, 5], rtol=1e-14)
    np.testing.assert_allclose(r.y["other"][-1], (3 * 2 + 2**2 / 2) / 2, rtol=1e-8)


def test_and_or_in_a_piecewise():
    # On from 1 to 2 and from 4 on.
    from_to = f"<apply><and/><apply><gt/>{TIME}<cn>1</cn></apply><apply><leq/>{TIME}<cn>2</cn></apply></apply>"
    rate = f"<piecewise><piece><ci>k</ci><apply><or/>{from_to}<apply><gt/>{TIME}<cn>4</cn></apply></apply></piece><otherwise><cn>0</cn></otherwise></piecewise>"
    r = network(rate=rate).model().solve([0, 1.5, 3, 5], solver=BDF(rtol=1e-6, atol=1e-6))
    np.testing.assert_allclose(r.y["x"], [1, 1 + 3 * 0.5 / 2, 1 + 3 / 2, 1 + 3], rtol=1e-12)


def test_what_is_not_supported_is_named():
    rule = lambda kind, attribute="": f"<listOfRules><{kind} {attribute}>{MATH}<cn>1</cn></math></{kind}></listOfRules>"
    for change, message in [
        (dict(rules=rule("algebraicRule")), "algebraicRule"),
        (dict(species=''), "without an initial value.*'x'"),
        (dict(rate="<apply><arcsinh/><ci>k</ci></apply>"), "asinh"),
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


@pytest.fixture
def changed(tmp_path):
    """A copy of a problem with something else in one of its files."""
    def change(name, file, old, new):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        shutil.copytree(FILES / name, folder)
        text = (folder / file).read_text()
        assert old in text
        (folder / file).write_text(text.replace(old, new, 1))
        return folder / "problem.yaml"

    return change


def test_cells_at_rest_before_each_experiment():
    p = read(FILES / "brannmark" / "problem.yaml")
    assert all(e.start.parameters["insulin_dose_1"] == 0 and e.name.endswith(" after Dose_0") for e in p.experiments)
    assert "insulin_dose_1" in p.experiments[0].parameters and len({e.parameters["insulin_dose_1"] for e in p.experiments}) > 1


def test_species_that_a_condition_sets(changed):
    p = read(FILES / "armistead" / "problem.yaml")
    assert [e.parameters["initial_Cer"] for e in p.experiments] == [0.988, 0.822] and "Cer" not in p.model.parameters
    r = p.model.solve([0.0, 1.0], p.experiments[1].parameters)
    assert r.y["Cer"][0] == 0.822 and r.y["S1P"][0] == 2.07
    # Cells at rest before would keep what the run to rest gave, or begin again: the reader does not know that yet.
    path = changed("brannmark", "conditions.tsv", "insulin_time_2", "IR")
    with pytest.raises(NotImplementedError, match="the start of 'IR'.*begins at rest"):
        read(path)


def test_noise_of_logarithms():
    p = read(FILES / "borghans" / "problem.yaml")
    assert {m["transformation"] for m in p.measurements} == {"log10"}
    assert {m["transformation"] for m in read(FILES / "boehm" / "problem.yaml").measurements} == {"lin"}


def test_priors(changed):
    head, rate = "nominalValue\testimate", "0.026982514033029\t1"
    path = changed("boehm", "parameters.tsv", head, head + "\tobjectivePriorType\tobjectivePriorParameters")
    table = path.with_name("parameters.tsv")
    plain = table.read_text()
    assert read(path).priors == [None] * 9
    for kind, scale, prior in [("parameterScaleNormal", "log10", (-1.5, 0.2)), ("laplace", "log10", (-1.5, 0.2)),
                               ("parameterScaleNormal", "log", (-1.5 / np.log(10), 0.2 / np.log(10))), ("normal", "log", (-1.5, 0.2))]:
        # A logarithm to base e becomes one to base 10.
        table.write_text(plain.replace(rate, f"{rate}\t{kind}\t-1.5; 0.2").replace("\tlog10\t", f"\t{scale}\t", 1))
        p = read(path)
        assert p.priors == [Prior(kind, prior)] + [None] * 8 and p.log10[0] == p.unknown[0]


def test_a_first_guess_that_is_not_from_the_bounds_is_named(changed):
    head, rate = "nominalValue\testimate", "0.026982514033029\t1"
    path = changed("boehm", "parameters.tsv", head, head + "\tinitializationPriorType\tinitializationPriorParameters")
    table = path.with_name("parameters.tsv")
    table.write_text(table.read_text().replace(rate, rate + "\tnormal\t0;1"))
    with pytest.raises(NotImplementedError, match="initializationPriorType 'normal'"):
        read(path)


def test_a_column_that_petab_does_not_have(changed):
    with pytest.warns(UserWarning, match="ignored: 'weather' in the table of parameters"):
        read(changed("boehm", "parameters.tsv", "parameterName", "weather"))


def test_what_the_tables_have_too_much_is_named(changed):
    for change, message in [
        (("boehm", "observables.tsv", "lin\tnormal", "lin\tlaplace"), "noiseDistribution 'laplace'"),
        (("bertozzi", "parameters.tsv", "\n", "\nbeta_N\tlin\t0\t1\t1\t0\n"), "'beta_N', which the model works out"),
    ]:
        with pytest.raises(NotImplementedError, match=message):
            read(changed(*change))


def test_the_code_is_saved_in_a_folder(tmp_path):
    read(FILES / "boehm" / "problem.yaml", compilation_cache=tmp_path).model.f.code
    assert list(tmp_path.iterdir())
