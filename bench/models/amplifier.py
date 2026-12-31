"""An amplifier with two transistors: five capacitors, and three points where the currents balance at every time. Seconds and volts."""
import numpy as np

from diffeqrust import Model, balance

from .case import Case
from .formulas import c_code, diffsl_code, python_code

PARAMETERS = {"supply": 6.0, "source": 1000.0, "resistor": 9000.0, "thermal": 0.026, "current": 1e-6, "gain": 0.99, "signal": 0.1}


def rhs(t, y, p):
    """The states are the voltages over the capacitors, and those at the points behind the first, third and fifth."""
    y1, y4, y7 = y.over1 + y.y2, y.over3 + y.y5, y.over5 + y.y8
    transistor = lambda volts: p.current * (np.exp(volts / p.thermal) - 1)
    first, second = transistor(y.y2 - y.y3), transistor(y.y5 - y.y6)
    # The currents that flow into each capacitor from its two sides.
    into1, from2 = (p.signal * np.sin(200 * np.pi * t) - y1) / p.source, (p.supply - 2 * y.y2) / p.resistor - (1 - p.gain) * first
    into4, from5 = (p.supply - y4) / p.resistor - p.gain * first, (p.supply - 2 * y.y5) / p.resistor - (1 - p.gain) * second
    into7, from8 = (p.supply - y7) / p.resistor - p.gain * second, -y.y8 / p.resistor
    return {
        "over1": into1 / 1e-6,
        "y2": balance(into1 + from2, 0.0),
        "y3": (first - y.y3 / p.resistor) / 2e-6,
        "over3": into4 / 3e-6,
        "y5": balance(into4 + from5, 0.0),
        "y6": (second - y.y6 / p.resistor) / 4e-6,
        "over5": into7 / 5e-6,
        "y8": balance(into7 + from8, 0.0),
    }


def original(y):
    """The eight voltages of the paper."""
    over1, y2, y3, over3, y5, y6, over5, y8 = y
    return np.array([over1 + y2, y2, y3, over3 + y5, y5, y6, over5 + y8, y8])


def case():
    start = {"over1": -3.0, "y2": 3.0, "y3": 3.0, "over3": 3.0, "y5": 3.0, "y6": 3.0, "over5": 6.0, "y8": 0.0}
    model = Model(rhs, start, PARAMETERS)
    return Case(name="amplifier", model=model, parameters=PARAMETERS, times=np.linspace(0.01, 0.2, 20), size=1.0, c=c_code(model), diffsl=lambda: diffsl_code(model), python=lambda: python_code(model))
