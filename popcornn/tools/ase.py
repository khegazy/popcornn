"""Helpers for atomic systems: conversion of path output to ``ase.Atoms``, periodic wrapping and unwrapping, and atom-pair lists."""

from __future__ import annotations

import math

import ase
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.geometry import find_mic

# fairchem is imported inside _radius_graph_fairchem rather than here, because
# importing it is slow and most uses of this module do not need it.


def output_to_atoms(output, ref_images):
    """Convert each point of a path evaluation into an ``ase.Atoms`` object.

    Parameters
    ----------
    output : PathOutput
        The path evaluated at ``N`` points, with ``positions`` and optionally
        ``velocities``, ``energies`` and ``forces``.
    ref_images : Images
        The images the path was built from; they must be ``ase.Atoms``-based,
        since their atomic numbers, cell, periodic boundary conditions, fixed
        atoms, tags, charge and spin are copied to every output structure;
        the charge and the spin go into ``info`` only when the images set
        them.

    Returns
    -------
    list of ase.Atoms
        One structure per point. Its energy and forces (eV and eV/Å for
        most atomistic potentials; see :ref:`Units <units>`), when
        present in ``output``, are attached through a
        ``SinglePointCalculator``. When ``output`` has velocities they are
        stored as the structure's ASE velocities; note that they are the
        derivative of the positions with respect to the path parameter, not
        physical velocities.
    """
    images = []
    n_atoms = len(ref_images.atomic_numbers)
    for i in range(len(output)):
        atoms = ase.Atoms(
            numbers=ref_images.atomic_numbers.detach().cpu().numpy(),
            positions=output.positions[i].detach().cpu().numpy().reshape(n_atoms, 3),
            velocities=output.velocities[i].detach().cpu().numpy().reshape(n_atoms, 3)
            if output.velocities is not None
            else None,
            pbc=ref_images.pbc.detach().cpu().numpy(),
            cell=ref_images.cell.detach().cpu().numpy(),
            # fix_positions is per coordinate (3N); FixAtoms wants one entry per
            # atom. process_images only accepts FixAtoms, which fixes whole rows.
            constraint=ase.constraints.FixAtoms(
                mask=ref_images.fix_positions.reshape(n_atoms, 3)
                .all(dim=1)
                .detach()
                .cpu()
                .numpy()
            ),
            tags=ref_images.tags.detach().cpu().numpy(),
            info=ref_images.charge_spin_info(),
        )
        calc = SinglePointCalculator(
            atoms,
            energy=output.energies[i].detach().cpu().numpy().item()
            if output.energies is not None
            else None,
            forces=output.forces[i].detach().cpu().numpy().reshape(n_atoms, 3)
            if output.forces is not None
            else None,
        )
        atoms.calc = calc
        images.append(atoms)
    return images


def wrap_positions(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    center: torch.Tensor = 0.5,
) -> torch.Tensor:
    """Wrap positions into the periodic cell, in PyTorch and differentiably.

    Along each periodic cell vector, the fractional coordinate (the position
    in units of that cell vector) is shifted by a whole number into the range
    ``[center - 0.5, center + 0.5)``, as ``ase.geometry.wrap_positions`` does
    (with its ``eps`` set to 0). The result is therefore always a periodic
    copy of the input. With the default ``center=0.5`` the range is
    ``[0, 1)``, which puts the atoms inside the cell. With ``center=0.0`` it
    is ``[-0.5, 0.5)``; applied to a displacement between two atoms, this
    gives the displacement to the nearest periodic copy whenever that copy
    is closer than half the cell's smallest face-to-face width (the
    distance between opposite faces), in a cell of any shape, but not
    always for a farther pair in a skewed cell. Coordinates along
    non-periodic directions are unchanged.

    Parameters
    ----------
    positions : torch.Tensor
        Positions in Å, of any shape whose total size is a multiple of 3,
        for example ``[N, D]`` or ``[n, 3]``.
    cell : torch.Tensor
        Cell vectors as rows, shape ``[3, 3]``, in Å.
    pbc : torch.Tensor or bool
        Periodic boundary conditions along the three cell vectors, shape
        ``[3]``; a single bool applies to all three.
    center : float or torch.Tensor, default 0.5
        The middle of the wrapping range, in fractional coordinates, as in
        ASE; a tensor of shape ``[3]`` gives one value per cell vector.

    Returns
    -------
    torch.Tensor
        The wrapped positions, with the shape of ``positions``.

    Raises
    ------
    AssertionError
        If a periodic direction has a zero cell vector.
    """

    if not isinstance(center, torch.Tensor):
        center = (
            torch.ones(cell.shape[0], dtype=cell.dtype, device=cell.device) * center
        )

    if not isinstance(pbc, torch.Tensor):
        pbc = torch.ones(cell.shape[0], dtype=torch.bool, device=cell.device) * pbc
    # The range starts at center - 0.5: shift that start to 0, wrap into
    # [0, 1) and shift back, so the result differs from the input only by
    # whole cell vectors.
    shift = center - 0.5

    # Don't change coordinates when pbc is False
    shift[~pbc] = 0.0

    assert cell[pbc].any(dim=1).all(), (cell, pbc)

    # Fractional coordinates f solve f @ cell = x for each row x.
    fractional = (
        torch.linalg.solve(cell.T, positions.view(-1, cell.shape[-1]).T).T - shift
    )

    fractional[:, pbc] = fractional[:, pbc] % 1.0 + shift[pbc]

    return torch.matmul(fractional, cell).view(*positions.shape)


def unwrap_atoms(
    images: list[Atoms],
) -> list[Atoms]:
    """Make the atoms move continuously from image to image in a periodic system.

    For each pair of consecutive images, every atom of the later image is
    moved to the periodic copy closest to its position in the earlier image
    (the minimum-image convention, using ``ase.geometry.find_mic``). This
    assumes no atom moves more than half a cell between consecutive images.

    Parameters
    ----------
    images : list of ase.Atoms
        The images, in path order. They are modified in place;
        :func:`~popcornn.tools.process_images` passes copies, so that your
        own structures are not changed.

    Returns
    -------
    list of ase.Atoms
        The same list, with unwrapped positions.
    """
    for i in range(len(images) - 1):
        positions_i = images[i].get_positions()
        positions_f = images[i + 1].get_positions()
        cell = images[i].get_cell()
        pbc = images[i].get_pbc()

        # Unwrap positions
        diff = find_mic(positions_f - positions_i, cell=cell, pbc=pbc)[0]
        images[i + 1].set_positions(positions_i + diff)
    return images


def radius_graph(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float | None = None,
    max_neighbors: int | None = None,
    method: str = "mic",
) -> dict[str, torch.Tensor]:
    """List the atom pairs closer than a cutoff, with their distances, for a batch of configurations.

    Parameters
    ----------
    positions : torch.Tensor
        Positions in Å, shape ``[N, n_atoms, 3]``.
    cell : torch.Tensor
        Cell vectors as rows, shape ``[3, 3]``, in Å.
    pbc : torch.Tensor
        Periodic boundary conditions along the three cell vectors, shape
        ``[3]``, boolean.
    cutoff : float or None, default None
        Pair distance in Å below which a pair is kept. With ``method="mic"``
        and ``pbc`` False along all three cell vectors, None keeps every
        pair; with ``pbc`` True along any cell vector, a cutoff is required.
    max_neighbors : int or None, default None
        Largest number of neighbors per atom, used only by
        ``method="fairchem"``; -1 means no limit.
    method : str, default "mic"
        ``"mic"`` lists each pair once. Without periodic boundary
        conditions, these are the pairs ``i < j`` of every configuration.
        With them, it is the full periodic neighbor list within
        ``cutoff``, for any cutoff and cell shape: every periodic copy of
        atom ``i`` closer than ``cutoff`` to atom ``j`` (``i < j``), and
        every periodic copy of an atom closer than ``cutoff`` to the atom
        itself, each pair of an atom with its own copy listed once
        (the copy shifted by ``+n`` cell vectors and the one shifted by
        ``-n`` are the same pair). This is the list that ASE's
        ``ase.neighborlist.neighbor_list`` returns, without its two
        directions of each pair.
        ``"fairchem"`` uses fairchem's ``generate_graph``.

    Returns
    -------
    dict
        With ``method="mic"``: ``"edge_index"`` (``[2, n_pairs]``, integer;
        atom indices run over the whole batch, configuration ``n`` owning
        indices ``n * n_atoms`` to ``(n + 1) * n_atoms - 1``, and the pairs
        are ordered by configuration), ``"edge_distance"`` (``[n_pairs]``,
        Å) and ``"edge_distance_vec"`` (``[n_pairs, 3]``, the vector from
        atom ``j`` to the periodic copy of atom ``i``, in Å; for a pair of
        an atom with its own copy, ``i`` equals ``j`` and the vector is a
        sum of whole cell vectors).
        With ``method="fairchem"``: the dictionary returned by
        ``fairchem.core.graph.compute.generate_graph``.

    Raises
    ------
    ValueError
        If ``method`` is neither ``"mic"`` nor ``"fairchem"``, or if
        ``method="mic"``, ``pbc`` is True along any cell vector and
        ``cutoff`` is None.
    """
    if method == "mic":
        return _radius_graph_mic(positions, cell, pbc, cutoff)
    elif method == "fairchem":
        return _radius_graph_fairchem(positions, cell, pbc, cutoff, max_neighbors)
    else:
        raise ValueError(f"Invalid method: {method}. Options are 'mic' and 'fairchem'.")


def _radius_graph_mic(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float | None = None,
) -> dict[str, torch.Tensor]:
    """List the atom pairs within the cutoff, with periodic copies when ``pbc`` is set.

    Used by ``radius_graph(method="mic")``; arguments and returned dictionary
    are described there. Without periodic boundary conditions, all
    ``n_atoms * (n_atoms - 1) / 2`` pairs per configuration are formed before
    the cutoff is applied, so the cost grows with the square of the number of
    atoms. With them, the pairs are formed for every cell offset that can
    hold a copy within the cutoff (see :func:`_radius_graph_periodic`).
    """
    if pbc is not None and pbc.any():
        if cutoff is None:
            raise ValueError(
                "A periodic neighbor list needs a cutoff: with periodic boundary "
                "conditions every atom has infinitely many periodic copies, so "
                "there is no finite sum over all pairs. Set the potential's cutoff."
            )
        return _radius_graph_periodic(positions, cell, pbc, cutoff)

    device = positions.device
    n_data, n_atoms, _ = positions.shape

    # All pairs i < j of one configuration, then offset by n * n_atoms for
    # configuration n, so the indices address the flattened [N * n_atoms, 3]
    # positions.
    edge_index = torch.triu_indices(n_atoms, n_atoms, offset=1, device=device)
    edge_index = (
        edge_index[:, None, :]
        + torch.arange(n_data, device=device)[None, :, None] * n_atoms
    )
    edge_index = edge_index.view(2, -1)
    positions_flat = positions.view(-1, 3)
    disp = positions_flat[edge_index[0]] - positions_flat[edge_index[1]]

    # Create graph based on cutoff distance
    dist = torch.norm(disp, dim=-1)
    if cutoff is not None:
        mask = dist < cutoff
        edge_index = edge_index[:, mask]
        edge_distance = dist[mask]
        edge_distance_vec = disp[mask]
    else:
        edge_distance = dist
        edge_distance_vec = disp

    return {
        "edge_index": edge_index,
        "edge_distance": edge_distance,
        "edge_distance_vec": edge_distance_vec,
    }


def _radius_graph_periodic(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
) -> dict[str, torch.Tensor]:
    """List every periodic copy of every atom pair within the cutoff, each pair once.

    Each displacement ``x_i - x_j`` is first wrapped into
    ``[-0.5, 0.5)`` of the cell along the periodic directions (by
    :func:`wrap_positions` with ``center=0.0``), so that the positions need
    not lie inside the cell. A copy within ``cutoff`` then differs from it by
    at most ``ceil(cutoff / w_k)`` cell vectors along periodic direction
    ``k``, where ``w_k`` is the cell's face-to-face width along that
    direction (its volume divided by the area of the opposite faces). Every
    such offset ``n`` is tried, for every pair ``i < j`` and, with ``n``
    nonzero and in one half of the offsets (its first nonzero component
    positive), for every atom with its own copy. Pairs beyond ``cutoff`` are
    then dropped. The distances are differentiable with respect to the
    positions.
    """
    device = positions.device
    dtype = positions.dtype
    n_data, n_atoms, _ = positions.shape

    # Face-to-face width along cell vector k: 1 / |column k of cell^-1|,
    # since the fractional coordinate along k is x . (column k of cell^-1).
    widths = 1.0 / torch.linalg.norm(torch.linalg.inv(cell), dim=0)
    n_max = [
        math.ceil(float(cutoff) / width) if periodic else 0
        for width, periodic in zip(widths.tolist(), pbc.tolist(), strict=True)
    ]
    offsets = torch.cartesian_prod(
        *[torch.arange(-n, n + 1, device=device) for n in n_max]
    ).view(-1, 3)
    # One of each pair n, -n of nonzero offsets: the first nonzero component
    # is positive.
    first_nonzero = torch.where(
        offsets[:, 0] != 0,
        offsets[:, 0],
        torch.where(offsets[:, 1] != 0, offsets[:, 1], offsets[:, 2]),
    )
    self_offsets = offsets[first_nonzero > 0]
    shifts = offsets.to(dtype) @ cell  # [M, 3]
    self_shifts = self_offsets.to(dtype) @ cell  # [M_self, 3]

    # Pairs i < j, each at every offset, then each atom with its own copies.
    pairs = torch.triu_indices(n_atoms, n_atoms, offset=1, device=device)
    disp = positions[:, pairs[0]] - positions[:, pairs[1]]  # [N, P, 3]
    disp = wrap_positions(disp, cell, pbc, center=0.0)
    disp = (disp[:, :, None, :] + shifts[None, None]).reshape(n_data, -1, 3)
    atoms = torch.arange(n_atoms, device=device)
    # x_i - x_i is zero but keeps the self pairs in the autograd graph.
    self_disp = positions - positions  # [N, n_atoms, 3]
    self_disp = (self_disp[:, :, None, :] + self_shifts[None, None]).reshape(
        n_data, -1, 3
    )
    disp = torch.cat([disp, self_disp], dim=1)  # [N, E, 3]
    index = torch.cat(
        [
            pairs.repeat_interleave(len(offsets), dim=1),
            atoms.repeat_interleave(len(self_offsets)).expand(2, -1),
        ],
        dim=1,
    )  # [2, E]

    # Keep the pairs within the cutoff; flattening the [N, E] mask row by row
    # keeps the pairs ordered by configuration.
    dist = torch.linalg.norm(disp, dim=-1)  # [N, E]
    mask = dist < cutoff
    config, edge = mask.nonzero(as_tuple=True)
    edge_index = index[:, edge] + config[None, :] * n_atoms

    return {
        "edge_index": edge_index,
        "edge_distance": dist[mask],
        "edge_distance_vec": disp[mask],
    }


def _radius_graph_fairchem(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
    max_neighbors: int,
) -> dict[str, torch.Tensor]:
    """Build the neighbor graph of every configuration with fairchem's ``generate_graph``.

    Used by ``radius_graph(method="fairchem")``. Each configuration becomes a
    fairchem ``AtomicData`` with placeholder atomic numbers, charge, spin and
    tags (all zero), since only the geometry matters for the graph.
    fairchem is imported here rather than at the top of the module, so that
    ``import popcornn`` stays fast.

    Returns
    -------
    dict
        fairchem's graph dictionary, with keys ``"edge_index"``,
        ``"edge_distance"``, ``"edge_distance_vec"``, ``"cell_offsets"``,
        ``"offset_distances"`` and ``"neighbors"``.
    """
    from fairchem.core.datasets import data_list_collater  # noqa: PLC0415
    from fairchem.core.datasets.atomic_data import AtomicData  # noqa: PLC0415
    from fairchem.core.graph.compute import generate_graph  # noqa: PLC0415

    device = positions.device
    dtype = positions.dtype
    _, n_atoms, _ = positions.shape

    data_list = []
    for pos in positions:
        data = AtomicData(
            pos=pos.to(dtype=dtype),
            atomic_numbers=torch.zeros(n_atoms, device=device, dtype=torch.long),
            cell=cell.unsqueeze(0).to(dtype=dtype),
            pbc=pbc.unsqueeze(0),
            natoms=torch.tensor([n_atoms], device=device, dtype=torch.long),
            edge_index=torch.empty((2, 0), device=device, dtype=torch.long),
            cell_offsets=torch.empty((0, 3), device=device, dtype=dtype),
            nedges=torch.tensor([0], device=device, dtype=torch.long),
            charge=torch.tensor([0], device=device, dtype=torch.long),
            spin=torch.tensor([0], device=device, dtype=torch.long),
            fixed=torch.zeros(n_atoms, device=device, dtype=torch.long),
            tags=torch.zeros(n_atoms, device=device, dtype=torch.long),
        )
        data_list.append(data)
    batch = data_list_collater(data_list, otf_graph=True)

    # TODO: remove this when fairchem supports torch.float64
    # batch.pos = batch.pos.to(dtype=dtype)
    # batch.cell = batch.cell.to(dtype=dtype)
    # batch.cell_offsets = batch.cell_offsets.to(dtype=dtype)

    return generate_graph(
        batch,
        cutoff=cutoff,
        max_neighbors=max_neighbors,
        enforce_max_neighbors_strictly=False,
        radius_pbc_version=2,
        pbc=batch.pbc,
    )
