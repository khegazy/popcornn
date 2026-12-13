"""The ``--import`` option of ``examples/run.py``: a module name or a ``.py``
file is imported before ``Popcornn`` is built, so that a YAML file can name
the losses, potentials and paths registered in it. ``import_modules``
(``popcornn/tools/configs.py``) does the importing, and the parser collects
the option.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest
import yaml

from popcornn.loss import LOSSES
from popcornn.tools import build_default_arg_parser, import_modules
from tests import MB_ENDPOINTS, mb_stage

RUN_SCRIPT = Path(__file__).parents[1] / "examples" / "run.py"
LOSS_FILE = """\
from popcornn.loss import pVRE, register_loss


@register_loss("imported_pvre")
class ImportedPVRE(pVRE):
    pass
"""


@pytest.fixture
def forget_modules(tmp_path):
    """Remove the modules that a test imported from a file in ``tmp_path``
    from ``sys.modules`` afterwards (and only those)."""
    yield
    for name, module in list(sys.modules.items()):
        if str(getattr(module, "__file__", None)).startswith(str(tmp_path)):
            del sys.modules[name]


def test_import_defaults_to_nothing_and_collects_every_use():
    parser = build_default_arg_parser()
    assert parser.parse_args([]).imports == []
    args = parser.parse_args(["--import", "a.py", "--import", "b", "-c", "my.yaml"])
    assert args.imports == ["a.py", "b"]
    assert args.config == "my.yaml"
    # The default list is not shared between parses.
    assert build_default_arg_parser().parse_args([]).imports == []


def test_a_py_path_is_loaded_and_its_registrations_take_effect(
    tmp_path, loss_registry, forget_modules
):
    file = tmp_path / "scratch_losses.py"
    file.write_text(LOSS_FILE)
    (module,) = import_modules([str(file)])
    assert "imported_pvre" in LOSSES
    assert sys.modules["scratch_losses"] is module
    assert module.__file__ == str(file)


def test_a_module_name_is_imported(
    tmp_path, monkeypatch, loss_registry, forget_modules
):
    (tmp_path / "named_losses.py").write_text(LOSS_FILE)
    monkeypatch.syspath_prepend(tmp_path)
    (module,) = import_modules(["named_losses"])
    assert "imported_pvre" in LOSSES
    assert module.__name__ == "named_losses"


def test_nothing_to_import_is_fine():
    assert import_modules([]) == []


def test_a_missing_file_names_what_was_given(tmp_path):
    missing = str(tmp_path / "nope.py")
    with pytest.raises(FileNotFoundError, match=f"--import: no file '{missing}'"):
        import_modules([missing])


def test_a_missing_module_names_what_was_given():
    with pytest.raises(ModuleNotFoundError, match="--import 'no_such_losses_module'"):
        import_modules(["no_such_losses_module"])


def test_a_file_named_like_an_imported_module_is_refused(tmp_path):
    file = tmp_path / "json.py"
    file.write_text("")
    with pytest.raises(ImportError, match="a module named 'json' is already imported"):
        import_modules([str(file)])
    assert sys.modules["json"].__file__ != str(file)


def test_the_same_file_twice_is_imported_once(tmp_path, loss_registry, forget_modules):
    """Importing a file again (two ``--import`` options, or a script that calls
    ``import_modules`` twice) returns the module and does not register twice."""
    file = tmp_path / "twice_losses.py"
    file.write_text(LOSS_FILE)
    first, second = import_modules([str(file), file])  # a str, then a Path
    assert first is second is sys.modules["twice_losses"]
    # Another file of the same name is another module, which is refused.
    other = tmp_path / "elsewhere" / "twice_losses.py"
    other.parent.mkdir()
    other.write_text(LOSS_FILE)
    with pytest.raises(ImportError, match="'twice_losses' is already imported from"):
        import_modules([str(other)])
    assert sys.modules["twice_losses"] is first


def test_one_source_given_as_a_str_is_not_read_as_characters(
    tmp_path, loss_registry, forget_modules
):
    file = tmp_path / "single_losses.py"
    file.write_text(LOSS_FILE)
    (module,) = import_modules(str(file))
    assert module.__file__ == str(file)


def test_a_file_that_fails_is_not_left_in_sys_modules(tmp_path):
    file = tmp_path / "failing_losses.py"
    file.write_text("raise RuntimeError('broken file')")
    with pytest.raises(RuntimeError, match="broken file"):
        import_modules([str(file)])
    assert "failing_losses" not in sys.modules


def test_run_script_imports_the_file_before_building_popcornn(
    tmp_path, monkeypatch, loss_registry, forget_modules, cheap_integrator_params
):
    """A YAML file that names a loss of the imported file runs; without
    ``--import`` the same file fails with ``Unknown loss``."""
    (tmp_path / "my_losses.py").write_text(LOSS_FILE)
    stage = mb_stage(cheap_integrator_params, n_iter=2)
    stage["integrator_params"]["loss_names"] = ["imported_pvre"]
    stage["integrator_params"]["initial_mesh"] = stage["integrator_params"][
        "initial_mesh"
    ].tolist()  # YAML holds lists, not tensors
    config = {
        "initialization_params": {
            "images": MB_ENDPOINTS,
            "path_params": {"name": "mlp", "width": 8, "depth": 2},
            "num_record_points": 11,
            "device": "cpu",
            "dtype": "float64",
        },
        "optimization_params": [stage],
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(sys, "argv", ["run.py", "--config", "config.yaml"])
    with pytest.raises(ValueError, match="Unknown loss 'imported_pvre'"):
        runpy.run_path(str(RUN_SCRIPT), run_name="__main__")

    monkeypatch.setattr(
        sys, "argv", ["run.py", "--config", "config.yaml", "--import", "my_losses.py"]
    )
    runpy.run_path(str(RUN_SCRIPT), run_name="__main__")
    assert (tmp_path / "popcornn_path.pdf").is_file()
