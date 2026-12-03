# Integration

{class}`~popcornn.tools.PathIntegrator` computes the gradient of a stage's
loss, the path integral of the weighted integrands, by adaptive quadrature
from the [padaquad](https://khegazy.github.io/padaquad/) package, and records
the energies along the path for the TS search. `Popcornn` builds one per
stage from the stage's `integrator_params`.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.tools.PathIntegrator
   ~popcornn.tools.SamplesCache
```

## Integration envelope

An optional weight on the path integral that depends on the path parameter
`t`, set with {confval}`integrator_params.integration_envelope` (see
{ref}`integration-envelope`). The envelope functions below give its shape by
name; {func}`~popcornn.tools.register_integration_envelope` adds your own
(see {ref}`custom-envelopes`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.tools.integrand.IntegrationEnvelope
   ~popcornn.tools.integrand.sine_envelope
   ~popcornn.tools.integrand.poly_envelope
   ~popcornn.tools.integrand.gauss_envelope
   ~popcornn.tools.integrand.sine_gauss_envelope
   ~popcornn.tools.register_integration_envelope
   ~popcornn.tools.integrand.INTEGRATION_ENVELOPES
   ~popcornn.tools.integrand.BUILTIN_INTEGRATION_ENVELOPES
```
