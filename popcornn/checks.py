"""The input checks of ``Popcornn`` and ``find_ts``, which raise or log a warning and return None.

Each function holds a check that would otherwise sit in the middle of the
function it protects; the callers import this module and call
``checks.<name>``. A function that logs takes the caller's ``logger``, so that
the record keeps the name of the module that logs it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

import popcornn.optimization.checks
from popcornn.potential.calculator import _native_name

if TYPE_CHECKING:
    import logging

    from popcornn.optimization import PathOptimizer
    from popcornn.path import BasePath, TSResult
    from popcornn.tools import Images

# find_ts warns when the largest force on an atom of the reactant or the
# product is above this, in eV/Å (ASE's force unit). popcornn assumes the
# endpoints are minima of the potential (docs/user_guide/structures.md,
# "endpoints-must-be-minima"); the docs relax them to 0.01 eV/Å, and this
# looser value warns only about endpoints that were clearly not relaxed on
# the calculator, for example ones relaxed with DFT or another model.
_ENDPOINT_FMAX_WARNING = 0.05


def path_params_name(path_params: object) -> None:
    """Check that ``path_params`` is a dict with the path's ``name``.

    Parameters
    ----------
    path_params : object
        The ``path_params`` given to ``Popcornn``.

    Raises
    ------
    ValueError
        If it is not a mapping with a ``"name"`` key.
    """
    if not isinstance(path_params, Mapping) or "name" not in path_params:
        raise ValueError(
            "path_params must be a dict with the path's 'name', for example "
            f"{{'name': 'mlp'}}; got {path_params!r}."
        )


def ts_to_atoms_inputs(ts: TSResult, images: Images) -> None:
    """Check that there is a TS to convert and that the images are ``ase.Atoms``.

    Parameters
    ----------
    ts : TSResult
        The TS search result.
    images : Images
        The run's images.

    Raises
    ------
    ValueError
        If ``ts.found`` is False, or the images were not ``ase.Atoms``.
    """
    if not ts.found:
        raise ValueError(
            "No transition state: the path has no peak between its endpoints "
            "that is higher than both endpoints, track_ts was off in the last "
            "stage of optimize_path, or optimize_path has not run."
        )
    if not issubclass(images.image_type, Atoms):
        raise ValueError(
            "ts_to_atoms needs images that are ase.Atoms; these images are "
            "coordinates, so read the fields of the TSResult instead (for "
            "example run.path.ts.positions)."
        )


def native_calculator(calculator: object, stage_idx: int) -> None:
    """Check that popcornn can run ``calculator`` natively, noting the stage if not.

    Parameters
    ----------
    calculator : ase.calculators.calculator.Calculator
        Your own calculator.
    stage_idx : int
        The index of the stage, named in the note.

    Raises
    ------
    TypeError
        If popcornn cannot run it (see :func:`~popcornn.potential.get_potential`).
    """
    try:
        _native_name(calculator)
    except TypeError as error:
        error.add_note(f"In the potential_params of stage {stage_idx}.")
        raise


def stage_potential_params(potential_params: object, stage_idx: int) -> None:
    """Check a stage's ``potential_params`` before its potential is built.

    It must be a dict with either a ``name`` or a ``calculator`` (a key set to
    None counts as absent), and a calculator must be one popcornn can run
    natively.

    Parameters
    ----------
    potential_params : object
        The stage's ``potential_params``.
    stage_idx : int
        The index of the stage, named in the messages.

    Raises
    ------
    ValueError
        If ``potential_params`` is not such a dict.
    TypeError
        If the calculator is not one popcornn can run (see
        :func:`~popcornn.potential.get_potential`).
    """
    if not isinstance(potential_params, Mapping) or (
        (potential_params.get("name") is None)
        == (potential_params.get("calculator") is None)
    ):
        raise ValueError(
            f"Stage {stage_idx}: potential_params must be a dict with either "
            "the potential's 'name', for example {'name': 'muller_brown'}, or "
            "your ASE calculator, {'calculator': calc}; got "
            f"{potential_params!r}."
        )
    if potential_params.get("calculator") is not None:
        native_calculator(potential_params["calculator"], stage_idx)


def optimize_path_inputs(path: BasePath, optimization_params: Sequence) -> None:
    """Check the path and the stages' calculators before the first stage runs.

    A path with nothing to train fails here, before any potential is built.
    Every stage's calculator is checked before the first stage runs, so that
    one popcornn cannot run fails at once rather than after the earlier
    stages. Other mistakes are reported by the stage itself.

    Parameters
    ----------
    path : BasePath
        The path to optimize.
    optimization_params : sequence
        One dict per stage.

    Raises
    ------
    ValueError
        If there are stages and the path has no trainable parameters.
    TypeError
        If a stage's calculator is one popcornn cannot run.
    """
    if optimization_params:
        popcornn.optimization.checks.trainable(path, "optimized")
    for i, params in enumerate(optimization_params):
        potential_params = (
            params.get("potential_params") if isinstance(params, Mapping) else None
        )
        if (
            isinstance(potential_params, Mapping)
            and potential_params.get("name") is None
            and potential_params.get("calculator") is not None
        ):
            native_calculator(potential_params["calculator"], i)


def no_stages(logger: logging.Logger, optimization_params: Sequence) -> None:
    """Log a warning if ``optimize_path`` was called with no stages.

    Parameters
    ----------
    logger : logging.Logger
        The caller's logger.
    optimization_params : sequence
        One dict per stage.
    """
    if not optimization_params:
        logger.warning(
            "optimize_path was called with no stages, so the path is not "
            "optimized. Pass one dict per stage (with run.py, a YAML file "
            "key named optimization_params holding a list)."
        )


def stage_track_ts(
    logger: logging.Logger,
    track_ts: object,
    ts_search_rtol: float | None,
    ts_search_atol: float | None,
    stage_idx: int,
) -> None:
    """Check a stage's ``track_ts``, and warn if the TS search tolerances are given without it.

    Parameters
    ----------
    logger : logging.Logger
        The caller's logger.
    track_ts : object
        The stage's ``track_ts``, after the constructor's default is applied.
    ts_search_rtol, ts_search_atol : float or None
        The stage's TS search tolerances.
    stage_idx : int
        The index of the stage, named in the messages.

    Raises
    ------
    TypeError
        If ``track_ts`` is not a bool.
    """
    if not isinstance(track_ts, bool):
        raise TypeError(
            f"track_ts must be True or False, got {track_ts!r} "
            f"({type(track_ts).__name__}) in stage {stage_idx}."
        )

    if not track_ts and (ts_search_rtol is not None or ts_search_atol is not None):
        logger.warning(
            f"Stage {stage_idx}: ts_search_rtol and ts_search_atol are ignored, "
            "because track_ts is off in this stage. Turn track_ts on, or "
            "remove them."
        )


def late_convergence_check(
    logger: logging.Logger,
    optimizer: PathOptimizer,
    num_optimizer_iterations: int,
    stage_idx: int,
) -> None:
    """Log a warning if a stage's convergence check starts after its last iteration.

    A convergence check that starts after the stage's last iteration can
    never end it early. It warns, since the start may come from the schedules
    rather than from a value the user set.

    Parameters
    ----------
    logger : logging.Logger
        The caller's logger.
    optimizer : PathOptimizer
        The stage's optimizer.
    num_optimizer_iterations : int
        The number of iterations of the stage.
    stage_idx : int
        The index of the stage, named in the message.
    """
    if (
        optimizer.threshold is not None
        and optimizer.start_threshold_after >= num_optimizer_iterations
    ):
        logger.warning(
            f"Stage {stage_idx}: the convergence check starts at iteration "
            f"{optimizer.start_threshold_after} (start_threshold_after, or the "
            "step at which the schedules stop changing), but the stage runs "
            f"only {num_optimizer_iterations} iterations, so threshold="
            f"{optimizer.threshold:g} can never end it early. Lower "
            "start_threshold_after, shorten the schedules, or raise "
            "num_optimizer_iterations."
        )


def default_stages_potential_params(potential_params: object) -> None:
    """Check that the ``potential_params`` of ``default_stages`` is a dict.

    Parameters
    ----------
    potential_params : object
        The ``potential_params`` given to ``default_stages``.

    Raises
    ------
    TypeError
        If it is not a mapping.
    """
    if not isinstance(potential_params, Mapping):
        raise TypeError(
            "potential_params must be a dict, for example {'calculator': calc} or "
            f"{{'name': 'uma', ...}}; got {potential_params!r}."
        )


def find_ts_inputs(
    reactant: Atoms,
    intermediates: Sequence[Atoms],
    product: Atoms,
    popcornn_kwargs: Mapping,
) -> None:
    """Check the arguments of ``find_ts``.

    Parameters
    ----------
    reactant, product : ase.Atoms
        The endpoints.
    intermediates : sequence of ase.Atoms
        The intermediate images.
    popcornn_kwargs : Mapping
        The extra keywords passed to ``Popcornn``.

    Raises
    ------
    TypeError
        If ``popcornn_kwargs`` has ``images`` or ``track_ts``,
        ``intermediates`` is an ``ase.Atoms`` or a str, or an image is not an
        ``ase.Atoms``.
    """
    for key in ("images", "track_ts"):
        if key in popcornn_kwargs:
            raise TypeError(
                f"find_ts() does not take {key!r}: it passes the reactant, the "
                "intermediates and the product as the images, and needs the TS "
                "search. Use Popcornn with default_stages to change it."
            )
    if isinstance(intermediates, (Atoms, str)):
        raise TypeError(
            "intermediates must be a sequence of ase.Atoms, for example "
            "[atoms] or ase.io.read('neb.traj', index=':'); got a "
            f"{type(intermediates).__name__}."
        )
    images = [reactant, *intermediates, product]
    for index, image in enumerate(images):
        if not isinstance(image, Atoms):
            raise TypeError(
                "find_ts takes ase.Atoms; image "
                f"{index} (0 is the reactant) is a {type(image).__name__}."
            )


def stored_calculator(calculator: object) -> None:
    """Check that a calculator given to ``find_ts`` can compute.

    Parameters
    ----------
    calculator : ase.calculators.calculator.Calculator
        The calculator given.

    Raises
    ------
    ValueError
        If it is a ``SinglePointCalculator``, which holds stored results only.
    """
    if isinstance(calculator, SinglePointCalculator):
        raise ValueError(
            "calculator is a SinglePointCalculator, which holds stored results "
            "and cannot compute new ones; pass the calculator itself."
        )


def attached_calculators(attached: list, live: list) -> None:
    """Check that the endpoints of ``find_ts`` carry a calculator that can compute.

    Parameters
    ----------
    attached : list
        The calculators on the endpoints.
    live : list
        The ones of ``attached`` that are not ``SinglePointCalculator``.

    Raises
    ------
    ValueError
        If ``live`` is empty, or its two calculators are of different classes.
    """
    if not live:
        stored = (
            " The endpoints carry only a SinglePointCalculator, as ase.io.read "
            "attaches to structures read with their energies; it holds stored "
            "results and cannot compute new ones."
            if attached
            else ""
        )
        raise ValueError(
            "find_ts needs your ASE calculator: attach it to the reactant "
            f"(reactant.calc = calc) or pass calculator=calc.{stored}"
        )
    if len(live) == 2 and type(live[0]) is not type(live[1]):
        raise ValueError(
            "The reactant and the product carry calculators of different classes, "
            f"{type(live[0]).__name__} and {type(live[1]).__name__}; attach the "
            "same calculator to both, or pass calculator=calc."
        )


def endpoint_forces(
    logger: logging.Logger, name: str, endpoint: Atoms, calculator: object
) -> None:
    """Call the calculator on a copy of an endpoint, and warn if its largest force is large.

    An error of the calculator propagates with a note naming the endpoint.
    The force on an atom fixed by ``FixAtoms`` is zero, as ASE reports it.

    Parameters
    ----------
    logger : logging.Logger
        The caller's logger.
    name : str
        ``"reactant"`` or ``"product"``.
    endpoint : ase.Atoms
        The structure.
    calculator : ase.calculators.calculator.Calculator
        Your calculator.
    """
    probe = endpoint.copy()
    probe.calc = calculator
    try:
        probe.get_potential_energy()
        forces = probe.get_forces()
    except Exception as error:
        error.add_note(
            f"Raised by your calculator on the {name}, which find_ts evaluates "
            "before the run to check that the calculator works."
        )
        raise
    fmax = float(np.sqrt((forces**2).sum(axis=1)).max()) if len(forces) else 0.0
    if fmax > _ENDPOINT_FMAX_WARNING:
        logger.warning(
            f"The largest force on an atom of the {name} is {fmax:.3f} eV/Å on "
            "your calculator. popcornn keeps the endpoints as given and assumes "
            "they are minima of the potential; relax them on the same calculator "
            "first (for example BFGS(atoms).run(fmax=0.01)), or the run may find "
            "no TS. See 'Relax the endpoints' in the user guide."
        )


def ts_outcome(
    logger: logging.Logger,
    found: bool,
    converged: list[bool],
    ts: TSResult,
    num_optimizer_iterations: int,
) -> None:
    """Log a warning if ``find_ts`` found no TS, or its TS stage did not converge.

    Parameters
    ----------
    logger : logging.Logger
        The caller's logger.
    found : bool
        Whether the final path has a TS.
    converged : list of bool
        Whether each stage met its threshold.
    ts : TSResult
        The final path's TS.
    num_optimizer_iterations : int
        The number of iterations of each stage.
    """
    if not found:
        logger.warning(
            "No transition state: the final path has no peak between the "
            "reactant and the product that is higher than both, so find_ts "
            "returns None for the TS, and the path, whose energies show the "
            "profile. Check that the endpoints are minima of your calculator; "
            "see 'When there is no TS' in the user guide."
        )
    elif not converged[-1]:
        force = ts.metrics()["ts_force_norm"]
        logger.warning(
            f"The TS stage ran all {num_optimizer_iterations} iterations "
            "without reaching its threshold (TS force norm "
            f"{force:.4f} eV/Å; the recipe targets 0.05 eV/Å). Refine the TS "
            "with a saddle-point optimizer, or raise num_optimizer_iterations; "
            "see 'If a stage does not converge' in the user guide."
        )


def same_atoms(reactant: Atoms, image: Atoms, index: int) -> None:
    """Check that an intermediate image has the atoms of the reactant.

    Parameters
    ----------
    reactant : ase.Atoms
        The reactant.
    image : ase.Atoms
        The intermediate image.
    index : int
        The image's index, 0 being the reactant.

    Raises
    ------
    ValueError
        If the atomic numbers differ.
    """
    if not np.array_equal(image.numbers, reactant.numbers):
        raise ValueError(
            f"Image {index} (0 is the reactant) has other atoms than the reactant; "
            "every image needs the same atoms in the same order."
        )
