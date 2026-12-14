"""Find a TS from ASE structures in one call: :func:`find_ts`, and the recipe it runs, :func:`default_stages`.

``find_ts`` is a thin layer over :class:`~popcornn.Popcornn` for ASE users.
It takes the reactant and the product as ``ase.Atoms`` with your calculator
attached, runs the two stages of :func:`default_stages` on that calculator,
and returns the TS as an ``ase.Atoms`` with the same calculator attached,
together with the path. Everything it does goes through ``Popcornn``, which
is where to go to change more than its keywords allow.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from popcornn.popcornn import Popcornn
from popcornn.potential.calculator import _native_name

if TYPE_CHECKING:
    from ase.calculators.calculator import BaseCalculator

logger = logging.getLogger(__name__)

# find_ts warns when the largest force on an atom of the reactant or the
# product is above this, in eV/Å (ASE's force unit). popcornn assumes the
# endpoints are minima of the potential (docs/user_guide/structures.md,
# "endpoints-must-be-minima"); the docs relax them to 0.01 eV/Å, and this
# looser value warns only about endpoints that were clearly not relaxed on
# the calculator, for example ones relaxed with DFT or another model.
_ENDPOINT_FMAX_WARNING = 0.05


def default_stages(
    potential_params: Mapping[str, Any],
    *,
    device: str | torch.device | None = None,
    num_optimizer_iterations: int = 1000,
    max_batch: int | None = None,
) -> list[dict[str, Any]]:
    """Return the two stages of popcornn's recipe for a reaction on an MLIP.

    These are the stages of ``examples/configs/gg3.yaml`` (see
    :ref:`multi-stage-optimization`), with the potential of the second stage
    replaced by ``potential_params``:

    1. Geodesic interpolation: the ``repel`` potential with the ``geodesic``
       loss, which removes atom clashes, without a TS search (see
       :ref:`why-a-separate-repel-pre-step`).
    2. The TS stage: ``potential_params`` with the ``pvre`` loss.

    Both stages use Adam with a learning rate of 0.01, ``rtol`` 1.0 and
    ``threshold`` 0.1. In the TS stage that threshold is twice a target
    force norm of 0.05 eV/Å at the TS (see :ref:`choosing-threshold`); in
    the interpolation stage it is an empirical value. On a CPU the stages
    also get the CPU settings of :doc:`/getting_started/your_reaction`
    (see also :ref:`first-run-cpu`): ``max_batch`` 1000 in the
    interpolation stage and 20 in the TS stage (or ``max_batch``), and
    ``trade_speed_for_memory`` off in both. These change memory use, not
    the result. They follow ``device``, the device of popcornn's path, not
    that of a calculator's model: for a model on the CPU of a machine with a
    GPU, pass ``device="cpu"`` or ``max_batch``.

    Each call returns new dicts, so they can be edited before they are
    passed to :meth:`Popcornn.optimize_path <popcornn.Popcornn.optimize_path>`;
    the calculator in ``potential_params``, if any, is the same object.

    Parameters
    ----------
    potential_params : dict
        The TS stage's potential: ``{"calculator": calc}`` for your own ASE
        calculator, or a potential by name, for example
        ``{"name": "uma", "model_name": "uma-s-1p1", "task_name": "omol"}``
        (see :ref:`potential_params`).
    device : str or torch.device or None, optional
        The device of the run, which decides whether the CPU settings are
        added. None means the GPU when one is available, as for
        :class:`~popcornn.Popcornn`.
    num_optimizer_iterations : int, default 1000
        The most iterations of each stage.
    max_batch : int or None, optional
        The most points per potential call in the TS stage
        (:confval:`integrator_params.max_batch`). None leaves the default:
        20 on a CPU, and on a GPU popcornn's search for the largest call
        that fits in memory.

    Returns
    -------
    list of dict
        The two stage dicts, interpolation first.

    Raises
    ------
    TypeError
        If ``potential_params`` is not a dict.

    Examples
    --------
    The recipe with a potential by name, as in ``gg3.yaml``, run through
    ``Popcornn``, after editing a setting:

    >>> from popcornn import Popcornn, default_stages
    >>> stages = default_stages(
    ...     {"name": "uma", "model_name": "uma-s-1p1", "task_name": "omol"}
    ... )
    >>> stages[1]["optimizer_params"]["optimizer"]["lr"] = 0.001
    >>> reaction_path = Popcornn(images="my_reaction.xyz", path_params={"name": "mlp"})  # doctest: +SKIP
    >>> converged = reaction_path.optimize_path(*stages)  # doctest: +SKIP
    """
    if not isinstance(potential_params, Mapping):
        raise TypeError(
            "potential_params must be a dict, for example {'calculator': calc} or "
            f"{{'name': 'uma', ...}}; got {potential_params!r}."
        )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    on_cpu = torch.device(device).type == "cpu"

    interpolation = {
        "potential_params": {"name": "repel"},
        "integrator_params": {"loss_names": "geodesic", "rtol": 1.0},
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
        "num_optimizer_iterations": num_optimizer_iterations,
        "track_ts": False,  # no TS search in the interpolation stage
    }
    ts_stage = {
        "potential_params": dict(potential_params),
        "integrator_params": {"loss_names": "pvre", "rtol": 1.0},
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
        "num_optimizer_iterations": num_optimizer_iterations,
    }
    if on_cpu:
        interpolation["integrator_params"].update(
            max_batch=1000, trade_speed_for_memory=False
        )
        ts_stage["integrator_params"].update(
            max_batch=20 if max_batch is None else max_batch,
            trade_speed_for_memory=False,
        )
    elif max_batch is not None:
        ts_stage["integrator_params"]["max_batch"] = max_batch
    return [interpolation, ts_stage]


def find_ts(
    reactant: Atoms,
    product: Atoms,
    *,
    intermediates: Sequence[Atoms] = (),
    calculator: BaseCalculator | None = None,
    num_optimizer_iterations: int = 1000,
    max_batch: int | None = None,
    **popcornn_kwargs: Any,
) -> tuple[Atoms | None, list[Atoms]]:
    """Find the TS between a reactant and a product, on the ASE calculator attached to them.

    Runs the two stages of :func:`default_stages` (geodesic interpolation,
    then the TS stage on your calculator) through
    :class:`~popcornn.Popcornn`, and returns the TS with your calculator
    attached, ready for a saddle-point optimizer such as Sella, and the path.
    The calculator must be one of UMA, MACE or NewtonNet, whose PyTorch
    model popcornn runs and differentiates exactly (see
    :ref:`your-own-ase-calculator`); any other raises ``TypeError`` before
    anything runs.

    The calculator and the settings are checked first, then the calculator
    is called once on each endpoint, so that a calculator that cannot compute fails at once
    rather than after the interpolation stage. A warning is logged when the
    largest force on an atom of an endpoint is above 0.05 eV/Å: popcornn
    keeps the endpoints as given and assumes they are minima of the
    potential (see :ref:`relax-the-endpoints`). A warning is also logged
    when the TS stage ends without reaching its threshold, and the TS is
    returned anyway (see :ref:`if-a-stage-does-not-converge`); the TS's own
    forces, ``ts.get_forces()``, tell how close it is to a saddle point.
    These warnings go where popcornn's progress log goes, ``log_file``
    included.

    Parameters
    ----------
    reactant, product : ase.Atoms
        The endpoints, relaxed on the calculator. They need the same atoms
        in the same order, aligned, with the same cell, periodic boundary
        conditions, constraints, tags, charge and spin (see
        :doc:`/user_guide/structures`); for UMA's ``omol`` task, set
        ``info["charge"]`` and ``info["spin"]``. Their positions, ``info``
        and calculators are not changed, since popcornn works on copies; but
        the calculator itself is used, so afterwards its ``results`` are
        those of the TS (see Notes).
    intermediates : sequence of ase.Atoms, optional
        Guesses between the reactant and the product, in order, for example
        from an earlier NEB; the path is first fitted through them (see
        :ref:`intermediate-images`). Only their positions are used, so their
        ``info``, constraints, tags and calculators need not match the
        reactant's; their atoms must.
    calculator : ase calculator, optional
        The calculator to run on: fairchem's ``FAIRChemCalculator`` (UMA),
        MACE's ``MACECalculator`` or NewtonNet's ``MLAseCalculator``. If
        None, the reactant's ``calc`` is used,
        or the product's if the reactant has none. A
        ``SinglePointCalculator``, which ``ase.io.read`` attaches to
        structures read with their energies, holds stored results only and
        is never used.
    num_optimizer_iterations : int, default 1000
        The most iterations of each of the two stages.
    max_batch : int or None, optional
        The most points per call of the calculator's model in the TS stage;
        see :func:`default_stages`.
    **popcornn_kwargs
        Keywords of :class:`~popcornn.Popcornn`: ``path_params`` (default
        ``{"name": "mlp"}``), ``device``, ``dtype``, ``seed``,
        ``num_record_points``, ``unwrap_positions``, ``track_loss``,
        ``log_path``, ``log_file`` and ``quiet``. ``images`` and
        ``track_ts`` are set by ``find_ts`` and are not accepted.

    Returns
    -------
    ts : ase.Atoms or None
        The TS: a copy of the reactant (its ``info``, per-atom arrays and
        constraints) at the TS positions, with the calculator attached and
        its energy and forces computed there, and no velocities. None, with
        a warning, when the final path has no TS: no peak between the
        endpoints higher than both (see :ref:`when-there-is-no-ts`).
    path : list of ase.Atoms
        ``num_record_points`` structures (101 by default) at evenly spaced
        values of the path parameter, from the reactant to the product, each
        a copy of the reactant with its energy and forces, computed by the
        calculator, frozen in a ``SinglePointCalculator``, so that
        ``ase.io.write("path.xyz", path)`` saves the energy profile.

    Raises
    ------
    TypeError
        If an image is not an ``ase.Atoms`` (or ``intermediates`` is one
        ``Atoms`` or a file name rather than a sequence of them), if the
        calculator is not one of the three above, or if ``popcornn_kwargs``
        holds ``images``, ``track_ts`` or a key ``Popcornn`` does not take.
    ValueError
        If ``calculator`` is None and the endpoints carry no calculator,
        only a ``SinglePointCalculator``, or calculators of different
        classes; if ``calculator`` is a ``SinglePointCalculator``; if an
        intermediate has other atoms than the reactant; or if ``Popcornn``
        rejects the images or settings.
    Exception
        Whatever the calculator raises on an endpoint, with a note added.

    Notes
    -----
    An ASE calculator keeps the results of its last call only. The last
    structure ``find_ts`` evaluates is the TS, so the calculator's
    ``results`` then belong to the TS, and to ``ts`` that carries it.
    ``reactant.get_potential_energy()`` still gives the reactant's energy,
    since ASE sees that the reactant differs and computes again; but
    ``ase.io.write`` reads ``calc.results`` as they are, so writing the
    reactant, or the TS after the calculator has been used on another
    structure, writes the wrong energy and forces. Write each structure
    right after computing its results, or freeze them first with
    ``atoms.calc = SinglePointCalculator(atoms, **atoms.calc.results)``.

    Examples
    --------
    With ``reactant`` and ``product`` relaxed on your calculator ``calc``,
    and aligned:

    >>> from popcornn import find_ts
    >>> reactant.calc = calc  # doctest: +SKIP
    >>> product.calc = calc  # doctest: +SKIP
    >>> ts, path = find_ts(reactant, product)  # doctest: +SKIP
    >>> ts.calc is calc  # doctest: +SKIP
    True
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
    calculator = _choose_calculator(reactant, product, calculator)
    _native_name(calculator)  # raises TypeError for a calculator popcornn cannot run

    # Copies, which leave out the calculator; process_images also unwraps
    # periodic images on copies, so the user's structures stay as they are. An
    # intermediate is the reactant at its positions, so that its info,
    # constraints and tags match the endpoints' as process_images requires.
    popcornn_kwargs.setdefault("path_params", {"name": "mlp"})
    reaction_path = Popcornn(
        images=[
            reactant.copy(),
            *(
                _at_positions(reactant, image, index)
                for index, image in enumerate(intermediates, start=1)
            ),
            product.copy(),
        ],
        **popcornn_kwargs,
    )
    stages = default_stages(
        {"calculator": calculator},
        device=reaction_path.device,
        num_optimizer_iterations=num_optimizer_iterations,
        max_batch=max_batch,
    )
    with reaction_path._log_outputs():
        for name, endpoint in (("reactant", reactant), ("product", product)):
            _check_endpoint(name, endpoint, calculator)

    converged = reaction_path.optimize_path(*stages)
    found = reaction_path.path.ts.found
    with reaction_path._log_outputs():
        if not found:
            logger.warning(
                "No transition state: the final path has no peak between the "
                "reactant and the product that is higher than both, so find_ts "
                "returns None for the TS, and the path, whose energies show the "
                "profile. Check that the endpoints are minima of your calculator; "
                "see 'When there is no TS' in the user guide."
            )
        elif not converged[-1]:
            force = reaction_path.path.ts.metrics()["ts_force_norm"]
            logger.warning(
                f"The TS stage ran all {num_optimizer_iterations} iterations "
                "without reaching its threshold (TS force norm "
                f"{force:.4f} eV/Å; the recipe targets 0.05 eV/Å). Refine the TS "
                "with a saddle-point optimizer, or raise num_optimizer_iterations; "
                "see 'If a stage does not converge' in the user guide."
            )

    # The path first and the TS last: the calculator caches the results of its
    # last call, which then belong to the TS that carries it.
    path = _path_frames(reaction_path, calculator)
    if not found:
        return None, path
    ts = reaction_path.ts_to_atoms(reaction_path.path.ts)
    # ts_to_atoms stores dx/dt, the path's tangent, as velocities; ASE would read
    # them as physical velocities (and write them as momenta), so drop them.
    ts.set_momenta(None)
    return ts, path


def _choose_calculator(reactant, product, calculator):
    """Return the calculator ``find_ts`` runs on: the one given, else the one on the endpoints.

    A ``SinglePointCalculator`` holds stored results and cannot compute, so
    it is never chosen. Raises ``ValueError`` if no other calculator is
    found, or if the endpoints carry calculators of different classes.
    """
    if calculator is not None:
        if isinstance(calculator, SinglePointCalculator):
            raise ValueError(
                "calculator is a SinglePointCalculator, which holds stored results "
                "and cannot compute new ones; pass the calculator itself."
            )
        return calculator
    attached = [atoms.calc for atoms in (reactant, product) if atoms.calc is not None]
    live = [calc for calc in attached if not isinstance(calc, SinglePointCalculator)]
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
    return live[0]


def _check_endpoint(name, endpoint, calculator):
    """Call the calculator on a copy of an endpoint, and warn if its largest force is large.

    An error of the calculator propagates with a note naming the endpoint.
    The force on an atom fixed by ``FixAtoms`` is zero, as ASE reports it.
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


def _at_positions(reactant, image, index):
    """Return a copy of the reactant at the positions of ``image``, the intermediate image ``index``.

    Raises ``ValueError`` if ``image`` has other atoms than the reactant.
    """
    if not np.array_equal(image.numbers, reactant.numbers):
        raise ValueError(
            f"Image {index} (0 is the reactant) has other atoms than the reactant; "
            "every image needs the same atoms in the same order."
        )
    copy = reactant.copy()
    copy.positions = image.positions
    return copy


def _path_frames(reaction_path, calculator):
    """Return the path as ``ase.Atoms``, each with its energy and forces from the calculator.

    The path is evaluated at ``reaction_path.num_record_points`` evenly spaced values
    of ``t``. Each frame is a copy of ``reaction_path.images.template`` at the path's
    positions; the calculator computes its energy and forces (raw, as the
    calculator returns them), which are then frozen in a
    ``SinglePointCalculator``, so that every frame keeps its own.
    """
    n_atoms = len(reaction_path.images.template)
    positions = np.array(reaction_path.get_discrete_path(output_ase_atoms=False))
    frames = []
    for frame_positions in positions.reshape(-1, n_atoms, 3):
        frame = reaction_path.images.template.copy()
        frame.positions = frame_positions
        frame.calc = calculator
        energy = frame.get_potential_energy()
        forces = frame.get_forces(apply_constraint=False)
        frame.calc = SinglePointCalculator(frame, energy=energy, forces=forces)
        frames.append(frame)
    return frames
