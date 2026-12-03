"""Any ASE calculator as a potential: energies and forces from the calculator, second derivatives by finite differences."""

from __future__ import annotations

import itertools
import logging
import os
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from ase import Atoms

from .base_potential import BasePotential, PotentialOutput

logger = logging.getLogger(__name__)

# The live potentials, by an integer handle. The custom operator below takes
# the handle instead of the potential, since an operator's arguments must be
# tensors or plain numbers. The autograd context of every evaluation keeps
# its potential alive until the backward pass has run.
_LIVE_POTENTIALS: weakref.WeakValueDictionary[int, CalculatorPotential] = (
    weakref.WeakValueDictionary()
)
_HANDLES = itertools.count()

# Every calculator call runs on this one worker thread. The calls come from
# inside popcornn's forward and backward passes, where PyTorch's thread-local
# state is not what a calculator expects: autograd is off (in
# autograd.Function.forward, and below the dispatcher in a custom operator's
# implementation), and the backward pass may run under a vectorizing map. A
# calculator built on PyTorch, as most MLIP calculators are, then fails, for
# example when it computes its forces with torch.autograd.grad. A thread of
# its own starts from PyTorch's default state. One worker, so that the calls
# run one after the other, always on the same thread.
_WORKER: ThreadPoolExecutor | None = None
_WORKER_LOCK = threading.Lock()


def _forget_worker():
    """Drop the worker in a forked child process, which inherits the executor but not its thread."""
    global _WORKER, _WORKER_LOCK  # noqa: PLW0603
    _WORKER = None
    _WORKER_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_worker)


def _torch_thread_state():
    """Return the calling thread's current CUDA device and default device, which are per thread."""
    cuda_device = (
        torch.cuda.current_device()
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else None
    )
    return cuda_device, torch.get_default_device()


def _call_with_torch_thread_state(state, function, *args):
    """Set the caller's CUDA device and default device on this thread, then call ``function(*args)``."""
    cuda_device, default_device = state
    if cuda_device is not None and torch.cuda.current_device() != cuda_device:
        torch.cuda.set_device(cuda_device)
    if torch.get_default_device() != default_device:
        torch.set_default_device(default_device)
    return function(*args)


def _run_on_worker(function, *args):
    """Call ``function(*args)`` on the calculator worker thread and return its result.

    The caller's current CUDA device and default device, which PyTorch keeps per thread, are set on the worker first, so that a calculator that relies on them behaves as it does when called directly.
    """
    global _WORKER  # noqa: PLW0603
    if threading.current_thread().name.startswith("popcornn-calculator"):
        return function(*args)  # already on the worker: waiting would deadlock
    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="popcornn-calculator"
            )
        worker = _WORKER
    return worker.submit(
        _call_with_torch_thread_state, _torch_thread_state(), function, *args
    ).result()


@torch.library.custom_op("popcornn::calculator_force_vjp", mutates_args=())
def _force_vjp(
    positions: torch.Tensor, cotangent: torch.Tensor, handle: int, step: float
) -> torch.Tensor:
    r"""Return :math:`(\partial F / \partial x)^\top g` for each row, by central finite differences of the forces.

    For conservative forces :math:`F = -\nabla E` the Jacobian :math:`\partial F / \partial x = -H` is symmetric, so row ``i`` is :math:`|g_i| \, [F(x_i + h u_i) - F(x_i - h u_i)] / (2h)` with :math:`u_i = g_i / |g_i|`: two force evaluations per row, none for a row of ``cotangent`` that is all zero.

    This is a ``torch.library`` operator rather than plain Python because popcornn's gradient integral calls ``torch.autograd.grad`` with ``is_grads_batched=True``. That runs the backward pass under a vectorizing map, where tensors cannot be converted to NumPy; for an operator without a batching rule, the map falls back to calling the operator once per batch entry with ordinary tensors.
    """
    potential = _LIVE_POTENTIALS[handle]
    x = positions.detach().cpu().numpy().astype(np.float64)
    g = cotangent.detach().cpu().numpy().astype(np.float64)
    norms = np.linalg.norm(g, axis=-1)
    rows = np.flatnonzero(norms)
    directions = g[rows] / norms[rows, None]
    # Displaced configurations: x + h u for every row, then x - h u.
    displaced = np.concatenate(
        [x[rows] + step * directions, x[rows] - step * directions]
    )
    _, forces = potential._evaluate_batch(displaced)
    out = np.zeros_like(g)
    out[rows] = (
        norms[rows, None] * (forces[: len(rows)] - forces[len(rows) :]) / (2.0 * step)
    )
    return torch.as_tensor(out, dtype=cotangent.dtype, device=cotangent.device)


@_force_vjp.register_fake
def _(positions, cotangent, handle, step):  # noqa: ARG001
    """Shape-only version of ``_force_vjp``, for PyTorch's tracing tools."""
    return torch.empty_like(cotangent)


def _calculator_template(images, from_first_image=True):
    """Return the structure an ASE calculator is handed, with the positions still to be set.

    With ``from_first_image``, it is a copy of the first image as given (``images.template``), with its ``info`` and per-atom arrays, so that the calculator sees what it would see on your own structures. Otherwise, or for images built without a template, it has the images' atomic numbers, cell, periodic boundary conditions, tags, and charge and spin in ``info`` (0 when the images have none). It never has constraints, so that the forces are the raw ones.
    """
    if from_first_image and images.template is not None:
        template = images.template.copy()
        template.set_constraint()
    else:
        template = Atoms(
            numbers=images.atomic_numbers.detach().cpu().numpy(),
            cell=images.cell.detach().cpu().numpy(),
            pbc=images.pbc.detach().cpu().numpy(),
            tags=images.tags.detach().cpu().numpy(),
            info={"charge": images.charge.item(), "spin": images.spin.item()},
        )
    template.calc = None
    return template


class _CalculatorFunction(torch.autograd.Function):
    """Energies and forces from an ASE calculator, with a backward pass for both.

    The energy's gradient is minus the force. The force's vector-Jacobian product is a Hessian-vector product, computed by ``_force_vjp``. The backward pass itself is not differentiable, so a loss cannot be differentiated twice through it.
    """

    @staticmethod
    def forward(ctx, positions, potential):
        x = positions.detach().cpu().numpy().astype(np.float64)
        energies, forces = potential._evaluate_batch(x)
        energies = torch.as_tensor(
            energies[:, None], dtype=positions.dtype, device=positions.device
        )
        forces = torch.as_tensor(forces, dtype=positions.dtype, device=positions.device)
        ctx.save_for_backward(positions, forces)
        ctx.potential = potential  # keeps the handle valid until backward
        return energies, forces

    @staticmethod
    def backward(ctx, grad_energies, grad_forces):
        positions, forces = ctx.saved_tensors
        potential = ctx.potential
        grad = -forces * grad_energies
        grad = grad + _force_vjp(
            positions, grad_forces, potential._handle, potential.finite_difference_step
        )
        return grad, None


class CalculatorPotential(BasePotential):
    r"""Any ASE calculator as a popcornn potential, with second derivatives by finite differences.

    Each configuration is handed to the calculator as a copy of your first image with its positions replaced, keeping its ``info`` (such as ``charge`` and ``spin``) and per-atom arrays but not its constraints (the same structure that :meth:`Popcornn.get_ts <popcornn.Popcornn.get_ts>` returns, which keeps them), one configuration at a time. The energies and forces are the calculator's, in its units (eV and eV/Å for ASE calculators), without constraints applied.

    popcornn's force-based losses differentiate the forces with respect to the positions. The calculator returns plain numbers, so this potential computes that derivative, a Hessian-vector product, by central finite differences of the forces: two more force evaluations per point of the path integral, with a displacement of ``finite_difference_step`` along the vector. An optimizer iteration therefore costs about three times as many calculator calls as the path integral has points, and the calls run one after the other. The difference assumes that the forces are the negative gradient of the energy, so that the Hessian is symmetric; for a calculator whose forces are predicted directly and are not exactly conservative, it gives the Jacobian applied to the vector rather than its transpose.

    It is what :func:`~popcornn.potentials.get_potential` returns for a ``calculator`` that popcornn has no native wrapper for. For the calculators of fairchem (UMA), MACE and NewtonNet, popcornn instead runs the calculator's own PyTorch model on whole batches of configurations and differentiates it exactly, which is much faster; see :ref:`your-own-ase-calculator`. If popcornn cannot run a native calculator's model itself, it falls back to this class, with a warning.
    """

    def __init__(self, calculator, finite_difference_step=1e-3, **kwargs):
        """Keep the calculator and the structure it is handed.

        Parameters
        ----------
        calculator : ase.calculators.calculator.BaseCalculator
            The ASE calculator. It is used as it is, not copied, so it must be able to compute ``"energy"`` and ``"forces"`` for the images' atoms. Afterwards its results are those of the last configuration popcornn evaluated.
        finite_difference_step : float, default 1e-3
            The displacement :math:`h` of the central finite difference, in Å (the norm of the whole displacement vector). The error of the Hessian-vector product grows as :math:`h^2` for larger steps, and as the noise of the forces divided by :math:`h` for smaller ones; 1e-3 Å suits forces computed in single or double precision.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to :class:`~popcornn.potentials.base_potential.BasePotential`.

        Raises
        ------
        ValueError
            If the images are bare coordinates rather than ``ase.Atoms``, or if ``finite_difference_step`` is not positive.
        """
        super().__init__(**kwargs)
        if self.atomic_numbers is None:
            raise ValueError(
                "A calculator potential needs images given as ase.Atoms, not bare "
                "coordinates."
            )
        if not finite_difference_step > 0:
            raise ValueError(
                "finite_difference_step must be a positive distance in Å; got "
                f"{finite_difference_step!r}."
            )
        # Stored outside nn.Module's registry, even for a calculator that is an
        # nn.Module itself, so that its weights never join the path's parameters
        # (which the optimizer updates) or its state_dict.
        object.__setattr__(self, "calculator", calculator)
        self.finite_difference_step = float(finite_difference_step)
        self._template = _calculator_template(kwargs["images"])
        self._handle = next(_HANDLES)
        _LIVE_POTENTIALS[self._handle] = self
        logger.info(
            f"Potential: the ASE calculator {type(calculator).__name__}, called one "
            "configuration at a time, with Hessian-vector products by finite "
            f"differences (step {self.finite_difference_step:g} Å)."
        )

    def _evaluate_batch(self, x):
        """Return the calculator's energies ``[M]`` and flattened forces ``[M, D]`` at the flat positions ``x`` ``[M, D]`` (NumPy, Å).

        The calls run on the calculator worker thread, one configuration after the other.
        """
        return _run_on_worker(self._evaluate_here, x)

    def _evaluate_here(self, x):
        """``_evaluate_batch`` on the current thread."""
        energies = np.empty(len(x))
        forces = np.empty_like(x)
        for i, row in enumerate(x):
            atoms = self._template.copy()
            atoms.positions = row.reshape(-1, 3)
            atoms.calc = self.calculator
            energies[i] = atoms.get_potential_energy()
            forces[i] = np.asarray(atoms.get_forces(), dtype=np.float64).reshape(-1)
        return energies, forces

    def forward(self, positions):
        """Evaluate the energies and forces with the calculator.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]`` and ``forces`` ``[N, D]``, in the calculator's units, differentiable with respect to ``positions`` once.
        """
        shape = positions.shape
        energies, forces = _CalculatorFunction.apply(
            positions.reshape(-1, shape[-1]), self
        )
        return PotentialOutput(
            energies=energies.reshape(*shape[:-1], 1), forces=forces.reshape(shape)
        )
