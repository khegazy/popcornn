"""Integration envelopes: a weight on the path integral that depends on the path parameter ``t``.

:class:`~popcornn.integrator.envelopes.IntegrationEnvelope` builds the weight
from the ``integration_envelope`` setting of ``integrator_params``, and
:func:`~popcornn.integrator.envelopes.register_envelope` adds an envelope function of your own. The
:ref:`integration envelope <integration-envelope>` section explains what the
weight does. The built-in envelopes are cheap to import, so importing this
package imports them all.
"""

from __future__ import annotations

from .base_envelope import (
    BUILTIN_ENVELOPES,
    ENVELOPES,
    IntegrationEnvelope,
    register_envelope,
)
from .gauss import gauss_envelope
from .poly import poly_envelope
from .sine import sine_envelope
from .sine_gauss import sine_gauss_envelope
