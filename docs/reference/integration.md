# Integration

{class}`~popcornn.integrator.PathIntegrator` computes the gradient of a stage's
loss, the path integral of the weighted path losses, by adaptive quadrature
from the [padaquad](https://khegazy.github.io/padaquad/) package, and records
the energies along the path for the TS search. `Popcornn` builds one per
stage from the stage's `integrator_params`.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.integrator.PathIntegrator
   ~popcornn.integrator.SamplesCache
```

## Integration envelope

An optional weight on the path integral that depends on the path parameter
`t`, set with {confval}`integrator_params.integration_envelope` (see
{ref}`integration-envelope`). Its `name` picks the envelope function below,
which is the name of its module in `popcornn/integrator/envelopes/`:

| Name | Function |
| --- | --- |
| `sine` | {func}`~popcornn.integrator.envelopes.sine_envelope` |
| `poly` | {func}`~popcornn.integrator.envelopes.poly_envelope` |
| `gauss` | {func}`~popcornn.integrator.envelopes.gauss_envelope` |
| `sine_gauss` | {func}`~popcornn.integrator.envelopes.sine_gauss_envelope` |

Decorate a function with {func}`~popcornn.integrator.envelopes.register_envelope`
to add your own (see {ref}`custom-envelopes`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.integrator.envelopes.IntegrationEnvelope
   ~popcornn.integrator.envelopes.sine_envelope
   ~popcornn.integrator.envelopes.poly_envelope
   ~popcornn.integrator.envelopes.gauss_envelope
   ~popcornn.integrator.envelopes.sine_gauss_envelope
   ~popcornn.integrator.envelopes.register_envelope
   ~popcornn.integrator.envelopes.base_envelope.ENVELOPES
   ~popcornn.integrator.envelopes.base_envelope.BUILTIN_ENVELOPES
```
