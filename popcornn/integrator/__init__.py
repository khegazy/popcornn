"""The path integrator, which computes a stage's loss and its gradient, and the integration envelope.

:class:`~popcornn.integrator.PathIntegrator` integrates the weighted path
losses along the path by adaptive quadrature, writes the gradient into the
path's parameters and records the energies for the TS search.
:class:`~popcornn.integrator.SamplesCache` holds those energies. The
integration envelope, a weight on the path integral that depends on ``t``, is
in :mod:`popcornn.integrator.envelopes`. The :doc:`integrator page
</reference/integration>` describes both.
"""

from __future__ import annotations

from .path_integrator import PathIntegrator, SamplesCache
