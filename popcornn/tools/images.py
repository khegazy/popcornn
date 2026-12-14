"""Reading the input structures (the images) and holding them as tensors."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import ase
import numpy as np
import torch
from ase.constraints import FixAtoms
from ase.io import read

from popcornn.tools import unwrap_atoms

logger = logging.getLogger(__name__)


@dataclass
class Images:
    """The input structures (reactant, optional intermediates, product) as tensors on one device.

    Built by :func:`~popcornn.tools.process_images`. The
    path and the potential both read from it. The fields after
    ``fix_positions`` are set only when the images were given as
    ``ase.Atoms``; for bare coordinates they are None.

    Attributes
    ----------
    image_type : type
        The type of the first input image: ``list``, ``numpy.ndarray``,
        ``torch.Tensor`` or ``ase.Atoms`` (or a subclass). Popcornn returns
        ``ase.Atoms`` from its results only when this is an ``ase.Atoms``
        type.
    positions : torch.Tensor
        The configurations of all images, shape ``[n_images, D]``, in Å for
        atoms. The first row is the reactant and the last the product.
    fix_positions : torch.Tensor
        Boolean mask of shape ``[D]``, True for each coordinate of an atom
        fixed with ASE's ``FixAtoms`` constraint; all False otherwise.
    atomic_numbers : torch.Tensor or None
        Atomic numbers, shape ``[n_atoms]``, integer.
    pbc : torch.Tensor or None
        Periodic boundary conditions along the three cell vectors, shape
        ``[3]``, boolean.
    cell : torch.Tensor or None
        Cell vectors as rows, shape ``[3, 3]``, in Å.
    tags : torch.Tensor or None
        ASE tags of the atoms, shape ``[n_atoms]``, integer.
    charge : torch.Tensor or None
        Total charge, a 0-dimensional integer tensor, from
        ``atoms.info["charge"]``; None if the images do not set it.
    spin : torch.Tensor or None
        Spin, a 0-dimensional integer tensor, from ``atoms.info["spin"]``;
        None if the images do not set it. It is passed unchanged to
        potentials that use it; for UMA's ``omol`` task it is the spin
        multiplicity :math:`2S + 1`. popcornn fills in no default: when the
        charge or the spin is None, a potential that needs it uses its own
        default (UMA uses fairchem's: for ``omol``, charge 0 and spin 1, with
        a warning). The structures popcornn returns carry the charge and the
        spin in ``info`` only when the images set them.
    template : ase.Atoms or None
        A copy of the first image as given, without its calculator: its ``info``, per-atom arrays (such as initial magnetic moments) and constraints are kept as they are, with no defaults filled in. An ASE calculator given as a stage's potential is handed copies of it with only the positions changed, and :meth:`Popcornn.ts_to_atoms <popcornn.Popcornn.ts_to_atoms>` returns the TS built from it, so that the calculator sees the structure you would give it yourself. None for bare coordinates.
    """

    image_type: type
    positions: torch.Tensor
    fix_positions: torch.Tensor
    atomic_numbers: torch.Tensor = None
    pbc: torch.Tensor = None
    cell: torch.Tensor = None
    tags: torch.Tensor = None
    charge: torch.Tensor = None
    spin: torch.Tensor = None
    template: ase.Atoms = None

    def __len__(self):
        """Return the number of images."""
        return len(self.positions)

    def to(self, device):
        """Move every tensor field to ``device``, in place, and return ``self``."""
        self.positions = self.positions.to(device)
        if self.atomic_numbers is not None:
            self.atomic_numbers = self.atomic_numbers.to(device)
        if self.pbc is not None:
            self.pbc = self.pbc.to(device)
        if self.cell is not None:
            self.cell = self.cell.to(device)
        if self.fix_positions is not None:
            self.fix_positions = self.fix_positions.to(device)
        if self.tags is not None:
            self.tags = self.tags.to(device)
        if self.charge is not None:
            self.charge = self.charge.to(device)
        if self.spin is not None:
            self.spin = self.spin.to(device)
        return self

    def charge_spin_info(self):
        """Return the charge and the spin as ``atoms.info`` entries, with only those the images set.

        Returns
        -------
        dict
            ``"charge"`` and ``"spin"`` as Python ints, each only when it is not None; empty for bare coordinates or images that set neither.
        """
        return {
            key: value.item()
            for key, value in (("charge", self.charge), ("spin", self.spin))
            if value is not None
        }


def process_images(raw_images, device, dtype, unwrap_positions=True):
    """Read the input structures into an :class:`~popcornn.tools.Images` container.

    The first image is the reactant and the last the product; any images in
    between are intermediate guesses that the path is later fitted through.
    The images can be:

    - a file name ending in ``.xyz`` or ``.traj`` (read with ASE as a list of
      ``ase.Atoms``), ``.json`` (a list of coordinate lists), ``.npy`` (an
      array of coordinates) or ``.pt`` (a tensor of coordinates);
    - a list of ``ase.Atoms``, which carries the atomic numbers, cell,
      periodic boundary conditions, tags, ``FixAtoms`` constraints, and the
      total charge and spin in ``atoms.info["charge"]`` and
      ``atoms.info["spin"]`` (left unset, None, when missing);
    - a list or array of bare coordinate vectors, or a tensor of shape
      ``[n_images, D]``, as for the two-dimensional analytic potentials.

    Parameters
    ----------
    raw_images : str, list, numpy.ndarray or torch.Tensor
        The images, in one of the forms above. At least two are needed.
    device : torch.device or str
        Device on which the tensors are stored.
    dtype : torch.dtype
        Floating-point type of the positions and cell.
    unwrap_positions : bool, default True
        For periodic ``ase.Atoms`` images: move each image's atoms, one image
        after the other, to the periodic copy closest to their position in
        the previous image (the minimum-image convention), so that no atom
        jumps across the cell between images. This assumes no atom moves more
        than half a cell between consecutive images; if one does, unwrap the
        images yourself and set this to False. The unwrapping is done on
        copies, so the given ``ase.Atoms`` are not changed.

    Returns
    -------
    Images
        The images on ``device``.

    Raises
    ------
    ValueError
        If fewer than two images are given, the file type is not supported,
        the images are of an unsupported type, the ``ase.Atoms`` images differ in number of atoms, atomic
        numbers, periodic boundary conditions, cell, constraints, tags,
        charge or spin (a charge or spin set on some images only differs),
        or a constraint other than ``FixAtoms`` is set. The
        comparison is exact, with no tolerance, and constraints are
        compared by their printed form, so ``FixAtoms`` with the same
        indices in a different order differ.
    """
    if isinstance(raw_images, str):
        if raw_images.endswith(".json"):
            with Path(raw_images).open() as f:
                raw_images = json.load(f)
        elif raw_images.endswith(".npy"):
            raw_images = np.load(raw_images)
        elif raw_images.endswith(".pt"):
            raw_images = torch.load(raw_images)
        elif raw_images.endswith((".xyz", ".traj")):
            raw_images = read(raw_images, index=":")
        else:
            raise ValueError(f"Cannot handle file type for {raw_images}.")

    if len(raw_images) < 2:
        raise ValueError(
            f"Need at least two images, the reactant and the product; got "
            f"{len(raw_images)}."
        )
    image_type = type(raw_images[0])
    if image_type in [np.ndarray, list]:
        raw_images = torch.tensor(raw_images, device=device, dtype=dtype)
        fix_positions = torch.zeros_like(raw_images[0], dtype=torch.bool)
        processed_images = Images(
            image_type=image_type,
            positions=raw_images,
            fix_positions=fix_positions,
        )
    elif image_type is torch.Tensor:
        raw_images = raw_images.to(device=device, dtype=dtype)
        fix_positions = torch.zeros_like(raw_images[0], dtype=torch.bool)
        processed_images = Images(
            image_type=image_type,
            positions=raw_images,
            fix_positions=fix_positions,
        )
    elif issubclass(image_type, ase.Atoms):
        if raw_images[0].pbc.any():
            if unwrap_positions:
                logger.warning(
                    "Unwrapping atom positions. Assuming no atoms move more than half the box length."
                )
                # On copies, since unwrap_atoms changes its images in place and
                # the caller's Atoms must keep their positions.
                raw_images = unwrap_atoms([image.copy() for image in raw_images])
            else:
                logger.warning(
                    "Not unwrapping atom positions. Assuming atoms are already unwrapped or do not travel across period boundaries."
                )

        # np.all(<generator>) treats the generator as one truthy value, so these
        # checks compare each frame with the first explicitly.
        def require_same(what, get):
            first = get(raw_images[0])
            if not all(np.array_equal(get(image), first) for image in raw_images[1:]):
                msg = f"All images must have the same {what}."
                raise ValueError(msg)

        require_same("shape", lambda image: image.get_positions().shape)
        positions = torch.tensor(
            np.array([image.get_positions().flatten() for image in raw_images]),
            device=device,
            dtype=dtype,
        )
        require_same("atomic numbers", lambda image: image.get_atomic_numbers())
        atomic_numbers = torch.tensor(
            raw_images[0].get_atomic_numbers(), device=device, dtype=torch.long
        )
        require_same("pbc", lambda image: image.get_pbc())
        pbc = torch.tensor(raw_images[0].get_pbc(), device=device, dtype=torch.bool)
        require_same("cell", lambda image: image.get_cell().array)
        cell = torch.tensor(raw_images[0].get_cell().array, device=device, dtype=dtype)
        require_same("constraints", lambda image: repr(image.constraints))
        # Per-coordinate mask: FixAtoms fixes all three coordinates of an atom.
        fix_positions = torch.zeros_like(positions[0], dtype=torch.bool)
        fix_positions = fix_positions.view(-1, 3)
        for constraint in raw_images[0].constraints:
            if isinstance(constraint, FixAtoms):
                fix_positions[constraint.index] = True
            else:
                raise ValueError(f"Cannot handle constraint type {type(constraint)}.")
        fix_positions = fix_positions.flatten()
        require_same("tags", lambda image: image.get_tags())
        tags = torch.tensor(raw_images[0].get_tags(), device=device, dtype=torch.int)
        # No default is filled in for a missing charge or spin (None), so that
        # a potential that needs them uses its own (fairchem's for UMA). A
        # value set on some images but missing on others counts as differing.
        require_same(
            "charge (atoms.info['charge'], set on all images or on none)",
            lambda image: image.info.get("charge"),
        )
        charge = raw_images[0].info.get("charge")
        if charge is not None:
            charge = torch.tensor(charge, device=device, dtype=torch.int)
        require_same(
            "spin (atoms.info['spin'], set on all images or on none)",
            lambda image: image.info.get("spin"),
        )
        spin = raw_images[0].info.get("spin")
        if spin is not None:
            spin = torch.tensor(spin, device=device, dtype=torch.int)
        processed_images = Images(
            image_type=image_type,
            positions=positions,
            fix_positions=fix_positions,
            atomic_numbers=atomic_numbers,
            pbc=pbc,
            cell=cell,
            tags=tags,
            charge=charge,
            spin=spin,
            template=raw_images[0].copy(),  # Atoms.copy leaves out the calculator
        )
    else:
        raise ValueError(
            f"Cannot handle images of type {image_type.__name__}; give ase.Atoms, "
            "lists, a numpy array or a torch tensor."
        )

    return processed_images.to(device)
