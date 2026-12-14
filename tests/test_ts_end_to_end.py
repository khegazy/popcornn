"""End-to-end tests for the TS-finding wire-up.

``test_optimize_path_returns_ts_image`` verifies that ``Popcornn.optimize_path``
on Muller-Brown runs ``ts_search`` (each iteration and at the end of the stage,
since ``track_ts`` is on by default), populates ``path.ts.time``, and that
``ts_to_atoms`` refuses coordinates. This
is a small-iteration smoke test — convergence quality is checked manually by
running ``examples/run.py`` against the config.

The other tests check every reader of the TS fields on paths that have no TS
(the energy rises all the way): the progress log, the metrics file, ``ts_to_atoms``
and ``examples/run.py``.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest
import torch
import yaml
from ase import Atoms
from ase.io import write

from popcornn import Popcornn
from popcornn.integrator import PathIntegrator
from tests import CHEAP_TOLERANCES, NO_TS_IMAGES, NO_TS_MESSAGE, stage_metrics

RUN_SCRIPT = Path(__file__).parents[1] / "examples" / "run.py"


def _no_ts_stage(integrator_params: dict) -> dict:
    return {
        "potential_params": {"name": "sphere"},
        "integrator_params": {**integrator_params, "loss_names": "pvre"},
        "optimizer_params": {"optimizer": {"name": "adam", "lr": 1e-3}},
        "num_optimizer_iterations": 2,
    }


def test_optimize_path_returns_ts_image(cheap_integrator_params):
    reaction_path = Popcornn(
        images=[[-0.558, 1.442], [0.623, 0.028]],
        path_params={
            "name": "mlp",
            "width": 8,
            "depth": 2,
            "activation": "gelu",
        },
        device="cpu",
        dtype="float64",
    )
    reaction_path.optimize_path(
        {
            "potential_params": {"name": "muller_brown"},
            "integrator_params": {
                **cheap_integrator_params,
                "loss_names": "pvre",
            },
            "optimizer_params": {
                "optimizer": {"name": "adam", "lr": 1e-3},
            },
            "num_optimizer_iterations": 10,
        },
    )
    assert reaction_path.path.ts.found
    ts_t = float(reaction_path.path.ts.time)
    assert 0.0 < ts_t < 1.0, f"ts_time {ts_t} outside (0, 1)"
    # The saddle predicted on a barely-trained path won't be accurate, but
    # it must at least be a real Tensor with finite contents.
    assert torch.isfinite(reaction_path.path.ts.energy).all()
    assert torch.isfinite(reaction_path.path.ts.force).all()
    assert reaction_path.path.ts.positions.shape == (2,)
    assert torch.isfinite(reaction_path.path.ts.velocities).all()
    # Coordinates are not ase.Atoms, so ts_to_atoms points to the fields.
    with pytest.raises(ValueError, match="read the fields of the TSResult"):
        reaction_path.ts_to_atoms(reaction_path.path.ts)


@pytest.mark.parametrize(
    "search_tolerances",
    [{}, {"ts_search_rtol": 1e-3}, {"ts_search_atol": 1e-3}],
    ids=["stage_tolerances", "own_rtol", "own_atol"],
)
def test_stage_end_search_tolerances(
    search_tolerances, monkeypatch, cheap_integrator_params
):
    """The integral of the stage-end TS search runs at ``ts_search_rtol`` and
    ``ts_search_atol``, each defaulting to the stage's, and without the loss
    integral."""
    stage = (CHEAP_TOLERANCES["rtol"], CHEAP_TOLERANCES["atol"], False)
    search = (
        search_tolerances.get("ts_search_rtol", CHEAP_TOLERANCES["rtol"]),
        search_tolerances.get("ts_search_atol", CHEAP_TOLERANCES["atol"]),
        False,
    )
    calls = []
    integrate_path = PathIntegrator.integrate_path

    def recorded(self, *args, **kwargs):
        calls.append((self.rtol, self.atol, self.track_loss))
        return integrate_path(self, *args, **kwargs)

    monkeypatch.setattr(PathIntegrator, "integrate_path", recorded)
    reaction_path = Popcornn(
        images=[[-0.558, 1.442], [0.623, 0.028]],
        path_params={"name": "mlp", "width": 8},
        device="cpu",
        dtype="float64",
    )
    reaction_path.optimize_path(
        {
            "potential_params": {"name": "muller_brown"},
            "integrator_params": {
                **cheap_integrator_params,
                "loss_names": "pvre",
            },
            "optimizer_params": {"optimizer": {"name": "adam", "lr": 1e-3}},
            "num_optimizer_iterations": 2,
            **search_tolerances,
        },
    )
    assert calls == [stage, stage, search]
    assert reaction_path.path.ts.found


def test_run_without_ts_reports_none(tmp_path, capsys, cheap_integrator_params):
    """A run whose path has no TS completes; the stage-end line and the metrics
    file show no TS, and ``ts_to_atoms`` raises."""
    reaction_path = Popcornn(
        images=NO_TS_IMAGES,
        path_params={"name": "mlp", "width": 8, "depth": 2, "activation": "gelu"},
        track_ts=True,
        device="cpu",
        dtype="float64",
        log_path=str(tmp_path),
    )
    reaction_path.optimize_path(_no_ts_stage(cheap_integrator_params))

    screen = capsys.readouterr().out.splitlines()
    assert screen[-1].startswith("stage 0 done")
    assert screen[-1].endswith("barrier=—  ts_force_norm=—"), screen[-1]
    rows = stage_metrics(tmp_path, 0)
    assert len(rows) == 2
    for row in rows:
        assert "n_crossings" not in row
        assert row["n_peaks"] == 0
        assert row["barrier"] is None
        assert row["ts_force_norm"] is None
    with pytest.raises(ValueError, match=NO_TS_MESSAGE):
        reaction_path.ts_to_atoms(reaction_path.path.ts)


@pytest.mark.parametrize("system", ["sphere_2d", "lj_dimer"])
def test_run_script_without_ts_saves_path(
    system, tmp_path, monkeypatch, cheap_integrator_params
):
    """``examples/run.py`` on a path with no TS still saves the path, for both
    output branches: the 2-D plot and the atomistic ``.xyz`` files."""
    if system == "sphere_2d":
        images, potential = NO_TS_IMAGES, "sphere"
    else:  # an argon dimer pulled apart from the Lennard-Jones minimum: no barrier
        images, potential = str(tmp_path / "dimer.xyz"), "lennard_jones"
        write(
            images,
            [
                Atoms("Ar2", positions=[[0, 0, 0], [r, 0, 0]])
                for r in (2 ** (1 / 6), 4.0)
            ],
        )
    stage = _no_ts_stage(cheap_integrator_params)
    stage["potential_params"]["name"] = potential
    stage["integrator_params"]["initial_mesh"] = stage["integrator_params"][
        "initial_mesh"
    ].tolist()  # YAML holds lists, not tensors
    config = {
        "initialization_params": {
            "images": images,
            "path_params": {"name": "mlp", "width": 8, "depth": 2},
            "track_ts": True,
            "num_record_points": 11,
            "device": "cpu",
            "dtype": "float64",
        },
        "optimization_params": [stage],
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", "config.yaml"])

    with pytest.warns(UserWarning, match=f"No transition state found.*{NO_TS_MESSAGE}"):
        runpy.run_path(str(RUN_SCRIPT), run_name="__main__")

    if system == "sphere_2d":
        assert (tmp_path / "popcornn_path.pdf").is_file()
    else:
        assert (tmp_path / "popcornn_path.xyz").is_file()
        assert not (tmp_path / "popcornn_ts.xyz").exists()
