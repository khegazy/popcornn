"""The registration of your own potential, path, loss, envelope and scheduler.

``register_potential``, ``register_path``, ``register_loss``,
``register_envelope`` and ``register_scheduler`` are one decorator
(``popcornn.tools.registry``) bound to five registries, so one set of tests,
parametrized over the kinds, checks all of them. Each ``KINDS`` row holds what differs between the kinds: the
registration function, the registry, the built-in names, whether names fold
case, and a few values to register. Tests of one kind alone (a registered
class running in a ``Popcornn`` stage) are in the tests of that kind, except
the import of a potential when it is first used, which is at the end of this
file.
"""

from __future__ import annotations

import importlib
import logging
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
import torch
from torch.optim import lr_scheduler

from popcornn import potential
from popcornn.integrator.envelopes import (
    BUILTIN_ENVELOPES,
    ENVELOPES,
    register_envelope,
    sine_envelope,
)
from popcornn.loss import (
    BUILTIN_LOSSES,
    LOSSES,
    BaseLoss,
    pVRE,
    pVREMag,
    register_loss,
)
from popcornn.optimization import (
    BUILTIN_SCHEDULERS,
    SCHEDULERS,
    register_scheduler,
)
from popcornn.path import (
    BUILTIN_PATHS,
    PATHS,
    BasePath,
    Linear,
    PathOutput,
    get_path,
    register_path,
)
from popcornn.potential import (
    BUILTIN_POTENTIALS,
    POTENTIALS,
    BasePotential,
    PotentialOutput,
    get_potential,
    register_potential,
)
from popcornn.potential.morse import Morse
from popcornn.tools import process_images
from tests import CPU, MB_ENDPOINTS

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class Kind:
    """What one kind of registrable thing contributes to the shared tests."""

    name: str
    register: Callable
    registry: dict
    builtins: dict
    expected_builtins: frozenset
    folds_case: bool
    # What a registered value must be, as the error words it.
    expected: str
    # A fresh valid value to register under a user name.
    make_value: Callable
    # A built-in name, spelled in the other case, and built-in values to
    # register under the name of another built-in, one from another module and,
    # for the kinds that have several built-ins in a module, one from the
    # same module.
    other_case: str
    foreign: tuple[tuple[str, object], ...]
    # Whether the entries of ``builtins`` are a module and a qualified class
    # name, and not a module name.
    qualified: bool
    # A built-in module that can be reloaded, as autoreload does; None for the
    # schedulers, whose module also defines the registry.
    reload_module: str | None
    # Builds one by an unknown name, for the kinds that have a lookup.
    lookup: Callable | None

    def module(self, name: str) -> str:
        """Return the module that defines the built-in ``name``."""
        entry = self.builtins[name]
        return entry.rpartition(".")[0] if self.qualified else entry


def _subclass(base):
    """Return a function that makes a new subclass of ``base``."""
    return lambda: type("UserClass", (base,), {})


def _make_envelope():
    """A new envelope function, which is the identity."""

    def user_envelope(s):
        return s

    return user_envelope


def _lookup_potential(name):
    images = process_images(MB_ENDPOINTS, device=CPU, dtype=torch.float64)
    return get_potential(name, images=images, device=CPU, dtype=torch.float64)


def _lookup_path(name):
    images = process_images(MB_ENDPOINTS, device=CPU, dtype=torch.float64)
    return get_path(name, images=images, device=CPU, dtype=torch.float64)


KINDS = [
    Kind(
        name="potential",
        register=register_potential,
        registry=POTENTIALS,
        builtins=BUILTIN_POTENTIALS,
        expected_builtins=frozenset(
            {
                "ani",
                "constant",
                "harmonic",
                "leftnet",
                "lennard_jones",
                "mace",
                "morse",
                "muller_brown",
                "newtonnet",
                "orb",
                "repel",
                "schwefel",
                "sphere",
                "uma",
                "wolfe_schlegel",
            }
        ),
        folds_case=True,
        expected="subclass of BasePotential",
        make_value=_subclass(BasePotential),
        other_case="UMA",
        foreign=(("harmonic", Morse),),
        qualified=False,
        reload_module="popcornn.potential.sphere",
        lookup=_lookup_potential,
    ),
    Kind(
        name="path",
        register=register_path,
        registry=PATHS,
        builtins=BUILTIN_PATHS,
        expected_builtins=frozenset(
            {"linear", "mlp", "planted_softmax", "soft_one_hot"}
        ),
        folds_case=True,
        expected="subclass of BasePath",
        make_value=_subclass(BasePath),
        other_case="MLP",
        foreign=(("mlp", Linear),),
        qualified=False,
        reload_module="popcornn.path.linear",
        lookup=_lookup_path,
    ),
    Kind(
        name="loss",
        register=register_loss,
        registry=LOSSES,
        builtins=BUILTIN_LOSSES,
        expected_builtins=frozenset(
            {
                "E",
                "F_mag",
                "geodesic",
                "pvre",
                "pvre_huber",
                "pvre_mag",
                "pvre_pseudo_huber",
                "pvre_squared",
                "vre",
                "vre_error",
            }
        ),
        folds_case=False,
        expected="subclass of BaseLoss",
        make_value=_subclass(BaseLoss),
        other_case="PVRE",
        foreign=(("vre", pVREMag), ("pvre_mag", pVRE)),
        qualified=True,
        reload_module="popcornn.loss.vre",
        lookup=None,
    ),
    Kind(
        name="envelope",
        register=register_envelope,
        registry=ENVELOPES,
        builtins=BUILTIN_ENVELOPES,
        expected_builtins=frozenset({"gauss", "poly", "sine", "sine_gauss"}),
        folds_case=False,
        expected="must be a Python function",
        make_value=_make_envelope,
        other_case="SINE",
        foreign=(("gauss", sine_envelope),),
        qualified=False,
        reload_module="popcornn.integrator.envelopes.sine",
        lookup=None,
    ),
    Kind(
        name="scheduler",
        register=register_scheduler,
        registry=SCHEDULERS,
        builtins=BUILTIN_SCHEDULERS,
        expected_builtins=frozenset(
            {
                "anneal",
                "chainedscheduler",
                "constantlr",
                "cosineannealinglr",
                "cosineannealingwarmrestarts",
                "cycliclr",
                "exponentiallr",
                "lambdalr",
                "linearlr",
                "multiplicativelr",
                "multisteplr",
                "onecyclelr",
                "polynomiallr",
                "sequentiallr",
                "steplr",
            }
        ),
        folds_case=True,
        expected="subclass of torch.optim.lr_scheduler.LRScheduler",
        make_value=_subclass(lr_scheduler.LRScheduler),
        other_case="STEPLR",
        foreign=(
            ("anneal", lr_scheduler.StepLR),
            ("steplr", lr_scheduler.LinearLR),
        ),
        qualified=True,
        reload_module=None,
        lookup=None,
    ),
]


BUILTIN_CASES = [
    pytest.param(kind, name, id=f"{kind.name}-{name}")
    for kind in KINDS
    for name in sorted(kind.expected_builtins)
]


FOREIGN_CASES = [
    pytest.param(kind, name, value, id=f"{kind.name}-{name}-{value.__name__}")
    for kind in KINDS
    for name, value in kind.foreign
]


@pytest.fixture(params=KINDS, ids=lambda kind: kind.name)
def kind(request):
    """Each kind in turn, with its registry restored after the test so that no
    registration outlives it."""
    request.getfixturevalue(f"{request.param.name}_registry")
    return request.param


def test_the_base_classes_are_importable_from_their_packages():
    """Each package exports the base class and the output class of its kind, the objects of the modules that define them."""
    assert BasePath is sys.modules["popcornn.path.base_path"].BasePath
    assert PathOutput is sys.modules["popcornn.path.base_path"].PathOutput
    base_potential = sys.modules["popcornn.potential.base_potential"]
    assert BasePotential is base_potential.BasePotential
    assert PotentialOutput is base_potential.PotentialOutput
    assert BaseLoss is sys.modules["popcornn.loss.base_loss"].BaseLoss


def test_the_decorator_registers_and_returns_the_value(kind):
    """The decorator stores the value under the name and returns it unchanged,
    so the class or function still works under its own name."""
    value = kind.make_value()
    assert kind.register("test_user")(value) is value
    assert kind.registry["test_user"] is value


def test_names_fold_case_as_the_kind_does(kind):
    """Potentials and paths are matched case-insensitively and stored in lower
    case, so a built-in is refused in any case. Losses and envelopes are
    matched exactly: a name that differs from a built-in's only in case is a
    different name and is accepted."""
    value = kind.make_value()
    kind.register("Test_User")(value)
    assert ("test_user" in kind.registry) == kind.folds_case
    assert ("Test_User" in kind.registry) == (not kind.folds_case)
    assert kind.other_case.lower() in kind.builtins
    if kind.folds_case:
        with pytest.raises(ValueError, match=f"built-in {kind.name}'s name"):
            kind.register(kind.other_case)(kind.make_value())
    else:
        kind.register(kind.other_case)(value)
        assert kind.registry[kind.other_case] is value


# Only the potentials import their built-ins when first used.
LAZY_CASES = [case for case in BUILTIN_CASES if case.values[0].name == "potential"]


@pytest.mark.parametrize(("kind", "name"), LAZY_CASES)
def test_a_built_in_name_is_refused_without_importing_its_module(
    kind, name, monkeypatch
):
    """A user class cannot take a built-in potential's name, also while its module
    is not imported yet, which is when only the built-in names know it; the
    refusal does not import the module."""
    module = kind.module(name)
    monkeypatch.delitem(kind.registry, name, raising=False)
    monkeypatch.delitem(sys.modules, module, raising=False)
    with pytest.raises(ValueError, match=f"built-in {kind.name}'s name"):
        kind.register(name)(kind.make_value())
    assert name not in kind.registry
    assert module not in sys.modules


@pytest.mark.parametrize(("kind", "name", "other_builtin"), FOREIGN_CASES)
def test_a_built_in_value_cannot_take_another_built_in_name(
    kind, name, other_builtin, monkeypatch
):
    """Only a built-in's own value registers under its name: another built-in's
    is refused, whether it is defined in another module or in the same one
    (``pVRE`` as ``pvre_mag``, ``LinearLR`` as ``steplr``), also, for the
    potentials, while the module of the name is not imported yet and the name
    would otherwise be free to take."""
    monkeypatch.delitem(kind.registry, name, raising=False)
    if kind.name == "potential":
        monkeypatch.delitem(sys.modules, kind.module(name), raising=False)
    with pytest.raises(ValueError, match=f"built-in {kind.name}'s name"):
        kind.register(name)(other_builtin)
    assert name not in kind.registry


def test_a_reduce_lr_on_plateau_scheduler_is_refused(scheduler_registry):
    """``ReduceLROnPlateau`` and its subclasses are ``LRScheduler`` subclasses that
    step on a measured loss, not once per iteration, so they are refused with
    that reason."""
    subclass = type("Plateau", (lr_scheduler.ReduceLROnPlateau,), {})
    for plateau in (lr_scheduler.ReduceLROnPlateau, subclass):
        with pytest.raises(TypeError, match="not ReduceLROnPlateau"):
            register_scheduler("mine")(plateau)
    assert "mine" not in SCHEDULERS


def test_registering_a_user_name_again_replaces_it_with_a_warning(kind, caplog):
    """Registering a user name again (a notebook cell run twice) replaces the
    value and warns."""
    first, replacement = kind.make_value(), kind.make_value()
    kind.register("test_user")(first)
    with caplog.at_level(logging.WARNING, logger="popcornn"):
        kind.register("test_user")(replacement)
    assert kind.registry["test_user"] is replacement
    expected = (
        f"register_{kind.name}: 'test_user' named {first.__name__}; "
        f"it now names {replacement.__name__}."
    )
    # Each kind's warning comes from the logger of the module that defines its
    # registration function.
    assert caplog.record_tuples == [
        (kind.register.__module__, logging.WARNING, expected)
    ]


def test_bad_input_raises_a_type_error(kind):
    """A name that is not a str, the decorator written without its name, and a
    value of the wrong kind raise ``TypeError`` and register nothing."""
    with pytest.raises(TypeError, match="name must be a str"):
        kind.register(3)(kind.make_value())
    with pytest.raises(TypeError, match=rf"@register_{kind.name}\('name'\)"):
        kind.register(kind.make_value())
    for not_valid in (object, int, "a string"):
        with pytest.raises(TypeError, match=kind.expected):
            kind.register("test_bad")(not_valid)
    assert "test_bad" not in kind.registry


@pytest.mark.parametrize("kind_name", [k.name for k in KINDS if k.lookup])
def test_an_unknown_name_raises_and_lists_the_available_ones(kind_name):
    """A name popcornn does not provide raises a clear ``ValueError`` that lists
    the available names and points to the decorator."""
    kind = next(k for k in KINDS if k.name == kind_name)
    with pytest.raises(ValueError, match=f"Unknown {kind.name} 'not_a_name'") as error:
        kind.lookup("not_a_name")
    assert sorted(kind.builtins)[0] in str(error.value)
    assert f"register_{kind.name}" in str(error.value)


def test_the_built_in_names_are_the_expected_ones(kind):
    """The built-in names are exactly the expected ones, which is what a new
    built-in must be added to."""
    assert set(kind.builtins) == kind.expected_builtins


@pytest.mark.parametrize(("kind", "name"), BUILTIN_CASES)
def test_each_built_in_is_registered_by_its_own_module(kind, name):
    """Importing the module of a built-in registers the value that the entry of
    ``builtins`` names (its module, or its module and qualified name) under
    the built-in's name; a module that needs a package that is not installed
    is skipped."""
    try:
        importlib.import_module(kind.module(name))
    except ImportError as error:
        pytest.skip(f"{name}: {error}")
    value = kind.registry[name]
    assert kind.builtins[name] in (
        value.__module__,
        f"{value.__module__}.{value.__qualname__}",
    )


def test_reloading_a_built_in_module_registers_its_value_again(kind):
    """``importlib.reload`` of a built-in's module (as autoreload does) is not
    refused as a registration under a built-in name; the registry then holds the
    reloaded value. The module's names are put back, since other tests hold its
    original values."""
    if kind.reload_module is None:
        pytest.skip("the module also defines the registry, which a reload replaces")
    module = importlib.import_module(kind.reload_module)
    original = dict(vars(module))
    names = [n for n in kind.builtins if kind.module(n) == kind.reload_module]
    try:
        importlib.reload(module)
        for name in names:
            reloaded = kind.registry[name]
            assert reloaded is vars(module)[reloaded.__name__]
            assert reloaded is not original[reloaded.__name__]
    finally:
        vars(module).update(original)


def test_a_built_in_potential_is_imported_when_first_used(monkeypatch):
    """``get_potential`` imports the module of a built-in that is not imported yet,
    and returns the class that module registers. The module, its registration
    and its attribute of the package are put back after the test, since other
    tests hold the original class."""
    module = "popcornn.potential.sphere"
    original = importlib.import_module(module)
    monkeypatch.delitem(sys.modules, module)
    monkeypatch.delitem(POTENTIALS, "sphere")
    monkeypatch.setattr(potential, "sphere", original)
    sphere = _lookup_potential("sphere")
    assert sys.modules[module] is not original
    assert type(sphere) is sys.modules[module].Sphere
    assert POTENTIALS["sphere"] is sys.modules[module].Sphere
