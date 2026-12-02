"""Relax configurations to local minima of a potential by gradient descent."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


class MinimaUpdate:
    """Relax configurations toward a local minimum of a potential by gradient descent.

    Meant for moving a reactant or product that is not quite at a minimum
    of the potential onto one. Nothing in popcornn calls it.
    """

    def __init__(self, potential, n_steps=10000, step_size=1e-2):
        """Store the potential and the settings of the descent.

        Parameters
        ----------
        potential : callable
            A function of a ``[N, D]`` tensor of positions that returns
            their energies as a differentiable tensor; its sum is minimized.
        n_steps : int, default 10000
            The number of gradient-descent steps per configuration.
        step_size : float, default 1e-2
            The learning rate of ``torch.optim.SGD``: each step moves the
            positions by ``step_size`` times the gradient of the energy.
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
        """Relax one configuration toward a local minimum and return it.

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
