# Structures and I/O

{func}`~popcornn.tools.process_images` reads the images (the reactant, the
product and optional intermediates) into an {class}`~popcornn.tools.Images`;
`Popcornn` calls it on its `images` argument. The other functions convert
path points back to `ase.Atoms` and handle periodic cells (see
{ref}`potentials-and-the-cell`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.tools.process_images
   ~popcornn.tools.Images
   ~popcornn.tools.output_to_atoms
   ~popcornn.tools.unwrap_atoms
   ~popcornn.tools.wrap_positions
   ~popcornn.tools.radius_graph
```
