# Potentials

A stage's potential is built by {func}`~popcornn.potentials.get_potential`
from the stage's `potential_params`: `name` (or, in Python, `calculator`) picks the class below, and every
other key is passed to that class's constructor. The constructor's
`Parameters` section on each class's page lists those keys.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.get_potential
```

## Analytic surfaces

Two-dimensional (or, for `schwefel` and `sphere`, any-dimensional) test
surfaces, for trying popcornn and its settings in seconds. Their coordinates
and energies are unitless.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.muller_brown.MullerBrown
   ~popcornn.potentials.wolfe_schlegel.WolfeSchlegel
   ~popcornn.potentials.schwefel.Schwefel
   ~popcornn.potentials.sphere.Sphere
   ~popcornn.potentials.constant.Constant
```

## Pair potentials

Simple potentials for atoms, summed over atom pairs. `repel` is the one the
usual first stage uses to remove atom clashes.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.lennard_jones.LennardJones
   ~popcornn.potentials.morse.MorsePotential
   ~popcornn.potentials.harmonic.HarmonicPotential
   ~popcornn.potentials.repel.RepelPotential
```

## Machine-learned interatomic potentials

Wrappers of MLIPs, which need their own package installed (see
{ref}`machine-learned-interatomic-potentials`).
{class}`~popcornn.potentials.chgnet.CHGNetPotential` is an unfinished
placeholder that `get_potential` does not offer.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.uma.UMAPotential
   ~popcornn.potentials.mace.MacePotential
   ~popcornn.potentials.orb.OrbPotential
   ~popcornn.potentials.newtonnet.NewtonNetPotential
   ~popcornn.potentials.leftnet.LeftNetPotential
   ~popcornn.potentials.escaip.EScAIPPotential
   ~popcornn.potentials.ani.AniPotential
   ~popcornn.potentials.chgnet.CHGNetPotential
```

## Your own ASE calculator

The potential that {func}`~popcornn.potentials.get_potential` builds for an ASE calculator popcornn has no native wrapper for (see {ref}`your-own-ase-calculator`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.calculator.CalculatorPotential
```

## Base class

Subclass {class}`~popcornn.potentials.base_potential.BasePotential` to add a
potential of your own (see {ref}`adding-your-own-potential`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.base_potential.BasePotential
   ~popcornn.potentials.base_potential.PotentialOutput
```
