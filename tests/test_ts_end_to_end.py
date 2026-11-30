"""End-to-end tests for the TS-finding wire-up.

``test_optimize_path_returns_ts_image`` verifies that ``Popcornn.optimize_path``
on Muller-Brown runs ``ts_search`` (at the end of the stage, since ``track_ts``
is off), populates ``path.ts_time``, and that ``get_ts`` then returns a
non-None ``ts_image``. This
is a small-iteration smoke test — convergence quality is checked manually by
running ``examples/run.py`` against the config.

The other tests check every reader of the TS fields on paths that have no TS
(the energy rises all the way): the progress log, the metrics file, ``get_ts``
and ``examples/run.py``.
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest
import torch
import yaml
from ase import Atoms
from ase.io import write

from popcornn import Popcornn

RUN_SCRIPT = Path(__file__).parents[1] / "examples" / "run.py"
# The sphere from its minimum at the origin: E rises all the way, so no TS.
NO_TS_IMAGES = [[0.0, 0.0], [1.0, 1.0]]
NO_TS_MESSAGE = "no peak between its endpoints that is higher than both endpoints"


def _no_ts_stage(integrator_params: dict) -> dict:
    return {
        "potential_params": {"name": "sphere"},
        "integrator_params": {**integrator_params, "path_integrand_names": "pvre"},
        "optimizer_params": {"optimizer": {"name": "adam", "lr": 1e-3}},
        "num_optimizer_iterations": 2,
    }


def test_optimize_path_returns_ts_image(cheap_integrator_params):
    mep = Popcornn(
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
    mep.optimize_path(
        {
            "potential_params": {"name": "muller_brown"},
            "integrator_params": {
                **cheap_integrator_params,
                "path_integrand_names": "pvre",
            },
            "optimizer_params": {
                "optimizer": {"name": "adam", "lr": 1e-3},
            },
            "num_optimizer_iterations": 10,
        },
    )
    ts_image = mep.get_ts(output_ase_atoms=False)
    assert ts_image is not None
    assert mep.path.ts_time is not None
    ts_t = float(mep.path.ts_time)
    assert 0.0 < ts_t < 1.0, f"ts_time {ts_t} outside (0, 1)"
    # The saddle predicted on a barely-trained path won't be accurate, but
    # it must at least be a real Tensor with finite contents.
    assert torch.isfinite(mep.path.ts_energy).all()
    assert torch.isfinite(mep.path.ts_force).all()


def test_run_without_ts_reports_none(tmp_path, capsys, cheap_integrator_params):
    """A run whose path has no TS completes; the stage-end line and the metrics
    file show no TS, and ``get_ts`` raises."""
    mep = Popcornn(
        images=NO_TS_IMAGES,
        path_params={"name": "mlp", "width": 8, "depth": 2, "activation": "gelu"},
        track_ts=True,
        device="cpu",
        dtype="float64",
        log_path=str(tmp_path),
    )
    mep.optimize_path(_no_ts_stage(cheap_integrator_params))

    screen = capsys.readouterr().out.splitlines()
    assert screen[-1].startswith("stage 0 done")
    assert screen[-1].endswith("barrier=—  ts_force_norm=—"), screen[-1]
    rows = [
        json.loads(line)
        for line in (tmp_path / "stage_0_metrics.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2
    for row in rows:
        assert "n_crossings" not in row
        assert row["n_peaks"] == 0
        assert row["barrier"] is None
        assert row["ts_force_norm"] is None
    with pytest.raises(ValueError, match=NO_TS_MESSAGE):
        mep.get_ts()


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
