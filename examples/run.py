"""Run popcornn from a YAML configuration file and save the result.

Usage: ``python run.py --config configs/muller_brown.yaml``; add
``--import my_losses.py`` (a module name or a ``.py`` file, repeatable) for a
file that registers your own losses, potentials, paths, schedulers or
envelopes, so that the YAML file can name them. The file's
``initialization_params`` are passed to ``Popcornn`` and its
``optimization_params`` (a list, one entry per stage) to
``Popcornn.optimize_path``. For atomic systems the optimized path is written
to ``popcornn_path.xyz`` and the transition state, if one was found, to
``popcornn_ts.xyz``. For two-dimensional analytic potentials the path is
drawn on the potential's contours and saved to ``popcornn_path.pdf``. Files
are written to the current directory.
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from ase import Atoms
from ase.io import write

from popcornn import Popcornn
from popcornn.tools import build_default_arg_parser, import_modules, import_run_config

if __name__ == "__main__":
    ###############################
    #####  Setup environment  #####
    ###############################

    # Import configuration files
    args = build_default_arg_parser().parse_args()
    config = import_run_config(args.config)
    import_modules(args.imports)  # registers your own components by name

    # Run the optimization
    my_path = Popcornn(
        **config.get("initialization_params", {})
    )  # Initialize Popcornn with parameter dictionary
    my_path.optimize_path(
        *config.get("optimization_params", [])
    )  # Run the optimization with a list of parameter dictionaries

    # Write the final images, or plot them on the contours of a 2D potential
    final_images = my_path.get_discrete_path()
    # get_ts raises ValueError when the final path has no peak higher than
    # both endpoints or the last stage ran with track_ts off. Its message
    # lists every possible reason, not the one that applies; see "When there
    # is no TS" in docs/user_guide/ts_search.md.
    try:
        ts_image = my_path.get_ts()
    except ValueError as error:
        warnings.warn(f"No transition state found: {error}", stacklevel=1)
        ts_image = None
    if isinstance(final_images[0], Atoms):
        write("popcornn_path.xyz", final_images)
        if ts_image is not None:
            write("popcornn_ts.xyz", ts_image)
    else:
        path = np.array(final_images)
        pad = np.ptp(path, axis=0).max() / 3
        x, y = np.meshgrid(
            *[
                np.linspace(lo - pad, hi + pad, 256)
                for lo, hi in zip(path.min(axis=0), path.max(axis=0), strict=True)
            ]
        )
        # The grid, then the drawn path's points, in one potential call.
        points = torch.tensor(
            np.concatenate([np.stack([x.ravel(), y.ravel()], axis=-1), path]),
            device=my_path.device,
            dtype=my_path.dtype,
            requires_grad=True,
        )
        point_energies = (
            my_path.path.potential(points).energies.detach().cpu().numpy()[:, 0]
        )
        energies = point_energies[: x.size].reshape(x.shape)
        # Contours are set from the TS energy, or without a TS from the
        # highest energy on the drawn path.
        ts_energy = (
            ts_image["ts_energies"][0][0]
            if ts_image is not None
            else point_energies[x.size :].max()
        )
        levels = np.arange(
            energies.min(), energies.max(), (ts_energy - energies.min()) / 5
        )  # spaced so that five levels lie below the TS energy
        plt.contour(
            x,
            y,
            energies,
            levels=levels,
            cmap="coolwarm",
            vmax=2 * ts_energy - energies.min(),
            linestyles="solid",
            linewidths=1,
        )  # vmax centers the colormap, whose middle is white, on the TS energy
        # (without a TS, on the path's highest energy)
        plt.plot(path[:, 0], path[:, 1], color="k", linewidth=2)
        if ts_image is not None:
            ts = np.array(ts_image["ts_positions"])
            plt.scatter(
                ts[:, 0], ts[:, 1], marker="x", color="tab:red", label="TS", zorder=3
            )
            plt.legend(loc="upper left")
        plt.gca().set(aspect="equal", xticks=[], yticks=[])
        plt.savefig("popcornn_path.pdf", bbox_inches="tight")
