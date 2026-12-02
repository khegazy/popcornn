"""Move configurations downhill on a potential with steps along accumulated gradients."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


class MinimaUpdate:
    """Move configurations downhill on a potential, with steps along accumulated gradients.

    Meant for moving a reactant or product that is not quite at a minimum
    of the potential toward one. It is not plain gradient descent: the
    gradient is never cleared, so each step moves along the sum of all
    gradients so far, which can overshoot and oscillate around a minimum
    instead of settling at it. Convergence to a minimum is not guaranteed
    or checked. Nothing in popcornn calls it.
    """

    def __init__(self, potential, n_steps=10000, step_size=1e-2):
        """Store the potential and the settings of the descent.

        Parameters
        ----------
        potential : callable
            A function of a ``[N, D]`` tensor of positions that returns
            their energies as a differentiable tensor; its sum is minimized.
        n_steps : int, default 10000
            The number of steps per configuration.
        step_size : float, default 1e-2
            The learning rate of ``torch.optim.SGD``: each step moves the
            positions by ``step_size`` times the sum of the energy gradients
            of all steps so far.
        """
        self.potential = potential
        self.step_size = step_size
        self.n_steps = n_steps

    def find_minima(self, initial_positions=()):
        """Relax each configuration in ``initial_positions`` and return the relaxed list.

        Each element is converted with ``torch.tensor`` and relaxed with
        ``find_minimum``. The list is also stored as ``self.minima``.
        """
        self.minima = [
            self.find_minimum(torch.tensor(point)) for point in initial_positions
        ]
        return self.minima

    def find_minimum(self, point):
        """Move one configuration downhill on the potential and return it.

        Runs ``n_steps`` steps of ``torch.optim.SGD`` on the potential's
        energy. The gradient is not cleared between steps, so each step
        moves along the sum of all gradients so far rather than the current
        one.

        Parameters
        ----------
        point : torch.Tensor
            The starting configuration, shape ``[D]`` or ``[1, D]``. A
            ``[D]`` tensor is given a leading dimension for the potential and
            returned without it. It is changed in place.

        Returns
        -------
        torch.Tensor
            The relaxed configuration, of the shape of ``point``.
        """
        # Give a single configuration the leading dimension the potential expects.
        unsqueeze = False
        if len(point.shape) == 1:
            point = point.unsqueeze(0)
            unsqueeze = True

        point.requires_grad = True
        optimizer = torch.optim.SGD([point], lr=self.step_size)
        logger.debug(f"computing minima ... {point}")
        for _ in range(self.n_steps):
            energy = torch.sum(self.potential(point))
            energy.backward()
            optimizer.step()
            # if step % log_frequency == 0:
            #    self.training_logger(step, self.potential(point))
        point.requires_grad = False

        if unsqueeze:
            point = point[0]
        return point
