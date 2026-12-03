# Losses and integrands

An integrand is a quantity evaluated at each point of the path; the loss of a
stage is the integral over the path parameter `t` of a weighted sum of
integrands, chosen with {confval}`integrator_params.path_integrand_names`.
{ref}`loss-functions` explains when to use which.

## Built-in integrands

Each class is selected by its name in a configuration:

| Name | Class |
| --- | --- |
| `pvre` | {class}`~popcornn.tools.integrand.pVRE` |
| `pvre_pseudo_huber` | {class}`~popcornn.tools.integrand.pVREPseudoHuber` |
| `pvre_huber` | {class}`~popcornn.tools.integrand.pVREHuber` |
| `pvre_squared` | {class}`~popcornn.tools.integrand.pVRESquared` |
| `pvre_mag` | {class}`~popcornn.tools.integrand.pVREMag` |
| `vre` | {class}`~popcornn.tools.integrand.VRE` |
| `vre_error` | {class}`~popcornn.tools.integrand.VREError` |
| `geodesic` | {class}`~popcornn.tools.integrand.Geodesic` |
| `E` | {class}`~popcornn.tools.integrand.Energy` |
| `F_mag` | {class}`~popcornn.tools.integrand.ForceMagnitude` |

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.tools.integrand.pVRE
   ~popcornn.tools.integrand.pVREPseudoHuber
   ~popcornn.tools.integrand.pVREHuber
   ~popcornn.tools.integrand.pVRESquared
   ~popcornn.tools.integrand.pVREMag
   ~popcornn.tools.integrand.VRE
   ~popcornn.tools.integrand.VREError
   ~popcornn.tools.integrand.Geodesic
   ~popcornn.tools.integrand.Energy
   ~popcornn.tools.integrand.ForceMagnitude
```

## Your own integrands

Subclass {class}`~popcornn.tools.PathIntegrand` and register it with
{func}`~popcornn.tools.register_integrand` to use it by name (see
{ref}`custom-integrands`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.tools.PathIntegrand
   ~popcornn.tools.register_integrand
   ~popcornn.tools.integrand.PATH_INTEGRANDS
   ~popcornn.tools.integrand.BUILTIN_INTEGRANDS
   ~popcornn.tools.integrand.INTEGRAND_VARIABLES
```

## Weighted sums of integrands

The functions that turn the names, weights and arguments of a configuration
into weighted terms and evaluate their sum. The integrator and the TS losses
call them; call them yourself only to evaluate a loss outside a run.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.tools.build_integrand_terms
   ~popcornn.tools.integrand.IntegrandTerm
   ~popcornn.tools.evaluate_integrand_sum
```
