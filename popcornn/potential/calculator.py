"""Finding the potential that runs your own ASE calculator's PyTorch model.

:func:`~popcornn.potential.get_potential` calls ``_native_name`` to find
the potential that runs a calculator's model; the checks on the calculator are in
:mod:`popcornn.potential.checks`.
"""

from __future__ import annotations

from . import checks

# The ASE calculators whose PyTorch model popcornn runs itself, by the name of
# the calculator class and of the package that defines it (matched against the
# calculator's class and its base classes, so that these packages are imported
# only when such a calculator is passed), with the name of the potential that
# takes it.
_NATIVE_CALCULATORS = {
    ("fairchem", "FAIRChemCalculator"): "uma",
    ("mace", "MACECalculator"): "mace",
    ("newtonnet", "MLAseCalculator"): "newtonnet",
}


# The calculator methods through which a subclass could change the energy or
# forces; popcornn does not take a subclass that overrides any of them, since
# running the model natively would bypass the override.
_CALCULATOR_METHODS = (
    "calculate",
    "get_property",
    "get_potential_energy",
    "get_forces",
)


def _native_name(calculator):  # noqa: RET503 (the last line always raises)
    """Return the name of the potential that runs ``calculator``'s model natively.

    popcornn's losses differentiate the forces with respect to the positions, which it does exactly by running the calculator's PyTorch model itself. So the calculator's class, or a base class, must be one of ``_NATIVE_CALCULATORS``, and neither a subclass nor the calculator object itself may override how the energy and forces are computed: a restraint added that way, for example, would be bypassed.

    Raises
    ------
    TypeError
        For any other calculator, or such an override.
    """
    for cls in type(calculator).__mro__:
        key = (cls.__module__.split(".")[0], cls.__name__)
        if key not in _NATIVE_CALCULATORS:
            continue
        overridden = [
            method
            for method in _CALCULATOR_METHODS
            if getattr(type(calculator), method, None) is not getattr(cls, method, None)
            or method in getattr(calculator, "__dict__", {})
        ]
        checks.native_overrides(calculator, cls, overridden)
        return _NATIVE_CALCULATORS[key]
    checks.unsupported_calculator(calculator)
