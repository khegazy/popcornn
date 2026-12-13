# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `pip install popcornn` no longer installs `pytest` and `pytest-cov`. They were listed as requirements of the package, which never imports them; they are now only in the `dev` extra, which already listed them. `matplotlib` moves from the requirements to the `dev` extra too: only `examples/run.py` uses it (to draw the path of a 2-D potential), and the tests run that script. ASE requires `matplotlib`, so it is still installed with popcornn and the examples run as before. `torch_geometric` stays a requirement, since the `lennard_jones` and `repel` potentials and several MLIP wrappers import it.
A stage can take your own ASE calculator as its potential, and the TS comes back with that calculator attached, so one calculator object relaxes the endpoints, finds the path and refines the TS. For ASE users, `find_ts(reactant, product)` does it in one call: `ase.Atoms` with your calculator attached in, the TS with the calculator attached out.

### Added

- `register_potential(name)` in `popcornn.potential`: a decorator that makes a user-defined `BasePotential` subclass usable by name in `potential_params` and `get_potential`, without editing popcornn. Names are case-insensitive; a built-in name cannot be registered; registering a user name again replaces it with a warning. `POTENTIALS` (every potential by name) and `BUILTIN_POTENTIALS` (each built-in name with the module that defines it) are in `popcornn.potential.base_potential`. See [Your own potential](https://khegazy.github.io/popcornn/user_guide/extending.html#your-own-potential).
- `register_path(name)` in `popcornn.path`: a decorator that makes a user-defined `BasePath` subclass usable by name in `path_params` and `get_path`, without editing popcornn, with the same rules as `register_potential`: names are case-insensitive, a built-in name cannot be registered, and registering a user name again replaces it with a warning. `PATHS` (every path by name) and `BUILTIN_PATHS` (each built-in name with the module that defines it) are in `popcornn.path.base_path`. See [Your own path](https://khegazy.github.io/popcornn/user_guide/extending.html#your-own-path).
- The path classes are importable from the package: `from popcornn.path import MLP`.
- The new package `popcornn.loss` holds every loss, one file per family (`pvre.py`, `vre.py`, `geodesic.py`, `energy.py`, `force.py`, `ts_time.py`, `ts_region.py`), and importing it imports them all, so `from popcornn.loss import pVRE` works. `register_loss(name)` is a decorator that makes a user-defined `BaseLoss` subclass usable by name in `integrator_params.loss_names` and in the `names` of `ts_time_loss` and `ts_region_loss`, with the rules of `register_potential`. `LOSSES` (every loss by name) and `BUILTIN_LOSSES` (each built-in name with the module and qualified name of its class, filled when `popcornn.loss` has imported every loss) are in `popcornn.loss.base_loss`. See [Custom losses](https://khegazy.github.io/popcornn/user_guide/extending.html#custom-losses).
- The new package `popcornn.integrator` holds `PathIntegrator` and `SamplesCache`, so `from popcornn.integrator import PathIntegrator` works, and the envelopes in `popcornn.integrator.envelopes`. See the [integrator reference](https://khegazy.github.io/popcornn/reference/integration.html).
- `register_envelope(name)` in `popcornn.integrator.envelopes`: a decorator that makes an integration envelope function usable by name in `integrator_params.integration_envelope`, with the rules of `register_potential`. The built-in envelopes are one per file of the new package `popcornn/integrator/envelopes/`, named by the file (`sine.py`, `poly.py`, `gauss.py`, `sine_gauss.py`), and `ENVELOPES` (every envelope by name) and `BUILTIN_ENVELOPES` (each built-in name with its module) are in `popcornn.integrator.envelopes.base_envelope`. See [Custom envelopes](https://khegazy.github.io/popcornn/user_guide/extending.html#custom-envelopes).
- `find_ts(reactant, product, *, intermediates=(), calculator=None, num_optimizer_iterations=1000, max_batch=None, **popcornn_kwargs)` (`popcornn.recipe`, exported from `popcornn`): reads the calculator from `reactant.calc` (or `product.calc`; never a `SinglePointCalculator`), checks the settings, then the calculator on both endpoints, warning about an endpoint whose largest force is above 0.05 eV/Å, runs the two stages of `default_stages` on it through `Popcornn` on copies of the structures (of intermediate images, only the positions), and returns `(ts, path)`: the TS as a copy of the reactant with the calculator attached, its energy and forces computed there, and no velocities, and `num_record_points` structures along the path, each with its own energy and forces from the calculator in a `SinglePointCalculator`. It warns when the TS stage does not converge, and when the final path has no TS, in which case the TS is None. Its warnings go to `log_file` too. See [Your own reaction](https://khegazy.github.io/popcornn/getting_started/your_reaction.html#the-same-run-in-python).
- `default_stages(potential_params, *, device=None, num_optimizer_iterations=1000, max_batch=None)`: the two stage dicts of `examples/configs/gg3.yaml` (geodesic interpolation on `repel`, then `pvre` on the given potential), with the documented CPU settings added on a CPU; a test keeps them equal to the YAML.

- `potential_params: {calculator: calc}` (Python only): your own ASE calculator as a stage's potential, in place of `name`: fairchem's `FAIRChemCalculator` (UMA), MACE's `MACECalculator` (including `mace_mp()` and `mace_off()`) or NewtonNet's `MLAseCalculator`. popcornn runs the calculator's own PyTorch model on batches of configurations and differentiates it exactly, in the model's own precision and on its own device, without changing the calculator. Any other calculator raises `TypeError`, checked for every stage before the first one runs: popcornn does not take derivatives of a calculator's forces by finite differences, whose error depends on the step and precision (with single-precision UMA, MACE and NewtonNet, 100 to 1000 times that of autograd at a step of 1e-3 Å) and which would cost about three calculator calls per point. See the [potentials page](https://khegazy.github.io/popcornn/user_guide/potentials.html#your-own-ase-calculator).
- `BasePotential.calculator`: the ASE calculator a potential evaluates, or None for a potential built by name.
- A calculator is checked when the stage is built: popcornn calls it on the reactant through ASE and compares its own run of the model with it, energy, forces and, to 10%, one Hessian-vector product against a finite difference of the calculator's forces. If they differ, or if popcornn cannot run the model (for example after a change in the MLIP package, or with fairchem's nitro kernels, which fairchem-core 2.26 uses by default for `uma-s-1p2p1` on a GPU; use `inference_settings="batch"`), the stage raises an error. A subclass of these calculator classes that overrides how the energy or forces are computed raises `TypeError`.
- `Images.template`: a copy of the first input image as given. Calculator stages hand the calculator copies of it with only the positions changed, so it sees your `atoms.info` (charge and spin included, with no defaults filled in by popcornn) and per-atom arrays; the TS of such a stage is built from it too.
- The `mace` and `newtonnet` potentials take `calculator=` (a `MACECalculator` or a NewtonNet `MLAseCalculator`) in place of `model_path`, and `uma` takes a `FAIRChemCalculator` in place of `model_name` and `task_name`. A MACE calculator's configurations are converted as the calculator converts them, with periodic copies and without the 32-neighbor cap of `name: mace`; a committee of models is averaged, as the calculator averages it.

### Changed

- Built-in potentials register themselves with `@register_potential`, and `get_potential` finds one by the name of its module in `popcornn/potential/`, importing the module on first use as before; the `if`/`elif` chain that chose the class is gone. An unknown name raises a `ValueError` that lists the available names (it was "Cannot handle potential type ..."). Module names are unchanged.
- `get_path` finds a path by its name in `PATHS`. An unknown name raises a `ValueError` that lists the available names and points to `@register_path` (it was "Cannot get path ...").
- **Breaking:** the packages `popcornn.paths` and `popcornn.potentials` are renamed `popcornn.path` and `popcornn.potential`, to be singular like `popcornn.loss`, `popcornn.integrator` and `popcornn.optimization`. Change `from popcornn.paths import ...` to `from popcornn.path import ...`, and likewise for `popcornn.potentials`, including module imports such as `popcornn.potentials.uma`. The configuration names are unchanged.
- **Breaking:** the base class `PathLoss` is renamed `BaseLoss`, to match `BasePath` and `BasePotential`.
- Loss and integration-envelope names are now case-insensitive, like the names of potentials, paths and schedulers, so every kind follows one rule: a registry stores each name in lower case, and any case finds it. `E` and `F_mag` are still the documented spellings of the two losses, and `e` and `f_mag` work too; `LOSSES`, `BUILTIN_LOSSES` and the unknown-name error list them in lower case, so a loss class is `LOSSES["e"]`, not `LOSSES["E"]`. The keys of `loss_kwargs`, `loss_schedulers` and the TS losses' `kwargs` and `schedulers` match the names without regard to case too, and two keys that differ only in case raise `ValueError`; the term keeps the spelling of `loss_names` for its metric names, such as `path_scale_E`. No built-in name changes meaning, since the lower-cased built-in names do not collide. Your own losses or envelopes whose names differ only in case now name the same entry, so the second registration replaces the first with a warning, and a loss name written twice in different cases raises the error for a repeated loss.
- Every kind looks a name up the same way, so an unknown name of a potential, path, loss, envelope or scheduler raises one `ValueError`, `Unknown <kind> '<name>'. Available: ...`, which lists the available names and points to `@register_<kind>` and to "Your own <kind>" in the user guide. The losses raised `Unknown path loss ...; choose from ...`, the integration envelope `integration_envelope.name must be one of ...`, and the schedulers `Unknown scheduler ...; choose from ...` with a note that `ReduceLROnPlateau` is not supported (the reference page of the schedulers says so). The extending guide's sections on losses, schedulers and envelopes are renamed "Your own loss", "Your own scheduler" and "Your own envelope", with the same anchors.
- A path whose `get_positions` does not return the reactant at `t = 0` and the product at `t = 1` now raises a `ValueError` when `get_path` builds it (so when `Popcornn` is created), before optimization starts; the message names the path class and shows the expected and the actual positions. Such a path used to run and report the barrier between other endpoints. The check evaluates `get_positions` once at the two ends, without autograd, and compares to the endpoints in their dtype and on their device, to ten times the machine epsilon of the path's dtype, relative to each coordinate and absolute at that fraction of the largest endpoint coordinate (at least 1), so that the rounding of the straight line does not trip it for coordinates of any size; it checks the path with its parameters as built, once, and the four built-in paths pass it in float32 and float64 without changing a random state or parameter.
- `register_path` raises `TypeError` for a class that does not define `get_positions` (`register_path: X must define get_positions`); such a class used to fail later with "has no trainable parameters". `register_path` and `register_potential` raise `TypeError` for a class whose constructor does not accept the keywords `images`, `device` and `dtype` (for example because it takes no `**kwargs`), with a message that says to accept them, for example as a `**kwargs` passed to `super().__init__`; it used to fail at the first call with "unexpected keyword argument 'images'".
- A path that gets energies from a potential in a shape other than `[N, 1]` (for example `[N]`), or forces in a shape other than that of the positions, now raises a `ValueError` at the first request for them, with the shape they should have and, for the energies, the fix `energies.unsqueeze(-1)`. Energies of shape `[N]` or `[N, 2]` used to fail only in the TS search ("ts_search needs one energy column"), a check that is gone.
- **Breaking:** the `integrator_params` keys `path_integrand_names`, `path_integrand_scales`, `path_integrand_kwargs` and `path_integrand_schedulers` are now `loss_names`, `loss_scales`, `loss_kwargs` and `loss_schedulers`. The old keys raise `TypeError` (unexpected keyword argument), as any other unknown key of `integrator_params` does. The stage's header line in the log reads `loss:` where it read `integrand:`. See the [configuration reference](https://khegazy.github.io/popcornn/configuration.html).
- **Breaking:** the losses move from `popcornn.tools.integrand` to the package `popcornn.loss`, and the word "integrand" is gone from popcornn's names. `PathIntegrand` is `BaseLoss`, `PATH_INTEGRANDS` is `LOSSES`, `BUILTIN_INTEGRANDS` is `BUILTIN_LOSSES` (a dict from each built-in name to the module and qualified name of its class, no longer a set of names), `INTEGRAND_VARIABLES` is `LOSS_VARIABLES`, `IntegrandTerm` is `LossTerm` (its field `integrand` is `loss`), `build_integrand_terms` is `build_loss_terms` and `evaluate_integrand_sum` is `evaluate_loss_sum`. `register_integrand(name, cls)` is replaced by the decorator `@register_loss(name)`, with no function-call form. The error messages say "loss" where they said "integrand" (`Unknown path loss 'name'`, `Path loss 'name' requires ...`, `The integrator has no path losses`). The built-in names, such as `pvre` and `F_mag`, are unchanged in a configuration, where names are case-insensitive (see the entry on case below); the registries hold them in lower case. See [Custom losses](https://khegazy.github.io/popcornn/user_guide/extending.html#custom-losses).
- **Breaking:** `TSTimeLoss`, `TSRegionLoss` and `TSLossResult` move from `popcornn.optimization.ts_losses` to `popcornn.loss` (`ts_time.py`, `ts_region.py` and `terms.py`), and `PathIntegrator` and `SamplesCache` move from `popcornn.tools` to `popcornn.integrator`. `popcornn.tools` no longer exports `PathIntegrator`, `SamplesCache`, `PathIntegrand`, `PATH_INTEGRANDS`, `INTEGRAND_VARIABLES`, `build_integrand_terms`, `evaluate_integrand_sum` or `register_integrand`.
- **Breaking:** `register_scheduler(name, cls)` becomes the decorator `@register_scheduler(name)`, with no function-call form, and the schedulers move from `popcornn.tools.scheduler` to `popcornn.optimization.scheduler`; `popcornn.optimization` exports `Anneal`, `SCHEDULERS`, `BUILTIN_SCHEDULERS` (a dict from each built-in name to the module and qualified name of its class, no longer a frozenset of names), `ScheduledValue`, `build_scheduler` and `register_scheduler`, and `popcornn.tools` no longer exports `SCHEDULERS` or `register_scheduler`. The rules are unchanged (names are case-insensitive, a built-in name cannot be registered, registering a user name again replaces it with a warning), except that the error for a class that is not a scheduler now starts "register_scheduler: the decorated class must be ...". See [Custom schedulers](https://khegazy.github.io/popcornn/user_guide/extending.html#custom-schedulers).
- Registering a built-in's own class under its own name is now accepted and changes nothing, since the built-ins register themselves that way; for losses and schedulers only that exact class is accepted, and for envelopes any function defined in the envelope's own module. `register_integrand`, `register_integration_envelope` and `register_scheduler` used to raise `ValueError` for every built-in name. Any other value under a built-in name, including another built-in's class, still raises `ValueError`.
- **Breaking:** the integration envelope moves from `popcornn.tools.integrand` to `popcornn.integrator.envelopes`, which holds `IntegrationEnvelope`, `sine_envelope`, `poly_envelope`, `gauss_envelope` and `sine_gauss_envelope`; `INTEGRATION_ENVELOPES` is `ENVELOPES`, and `BUILTIN_INTEGRATION_ENVELOPES` is `BUILTIN_ENVELOPES` (a dict from each built-in name to its module, no longer a set of names). `register_integration_envelope(name, function)` is replaced by the decorator `@register_envelope(name)`, with no function-call form. `popcornn.tools` no longer exports `INTEGRATION_ENVELOPES` or `register_integration_envelope`. The configuration key `integration_envelope` and the envelope names are unchanged.
- `get_ts()` returns the TS with the last stage's calculator attached when that stage took one, with the calculator's energy and forces computed at the TS, so it can go straight to `ase.io.write` or a saddle-point optimizer such as Sella. A last stage given by `name` still returns a `SinglePointCalculator`.
- `get_potential(name=None, calculator=None, **kwargs)`: `name` is optional when `calculator` is given; giving both or neither raises `ValueError`, as does a stage's `potential_params` with both or neither (a key set to None counts as absent). With a calculator, any other key raises `TypeError`.
- `newtonnet` builds the neighbor list of each configuration separately and batches them. NewtonNet's builder considers every pair of the atoms it is given, so building it for a whole batch at once cost the square of the batch's atom count; the edges are the same.
- **Breaking:** the potential classes lose the redundant suffix of their names: `AniPotential` is `ANI`, `HarmonicPotential` is `Harmonic`, `LeftNetPotential` is `LeftNet`, `MacePotential` is `MACE`, `MorsePotential` is `Morse`, `NewtonNetPotential` is `NewtonNet`, `OrbPotential` is `Orb`, `RepelPotential` is `Repel` and `UMAPotential` is `UMA`. Their modules and configuration names are unchanged, so only code that imports a class, and error messages that print its name, change.
- **Breaking:** the path classes lose the redundant suffix of their names: `MLPpath` is `MLP`, `LinearPath` is `Linear`, `SoftOneHotPath` is `SoftOneHot` and `PlantedSoftmaxPath` is `PlantedSoftmax`. Their modules and configuration names are unchanged, so only code that imports a class, and error messages that print its name, change. A path object saved whole (`torch.save(path)`) by an earlier release no longer loads, since the pickle names the old class; its `state_dict` loads into the new class unchanged.
- **Breaking:** `wolfe_schlegel` is now the surface of Quapp, 2005, Eq. 11 ([doi:10.1063/1.1885467](https://doi.org/10.1063/1.1885467)), with $0.3x$; earlier releases used $0.2x$, whose stationary points lie up to 0.035 away. The endpoints in `examples/configs/wolfe.yaml`, `examples/configs/loss_example.yaml` and `tests/images/wolfe.json` are the minima of the new surface, `[[1.124102, -1.485274], [-1.174056, 1.477087]]`, and results on this surface differ from those of earlier releases.
- **Breaking:** the `orb` wrapper works with orb-models 0.6 and later (tested with 0.6.2 and 0.7.0); before, it could not be imported with them. It takes `model_name`, a key of `orb_models.forcefield.pretrained.ORB_PRETRAINED_MODELS`, and optionally `model_path`, weights for that model; a model pickled whole can no longer be loaded. It builds each graph with orb's own featurization, with the model's cutoff and neighbor limit, the nearest neighbors and periodic copies, so it runs periodic systems too, and it runs in float64. With `use_autograd=True` a direct-force model returns $-\partial E/\partial x$, where it returned no forces.
- **Breaking:** a charge or spin that the images do not set in `atoms.info` is left unset (`Images.charge` or `Images.spin` is None) instead of being taken as 0, so `uma` gets fairchem's defaults (see Fixed), and the structures popcornn returns carry `charge` and `spin` in `atoms.info` only when the images set them. A charge or spin set on some images but not others raises `ValueError`.
- **Breaking:** with periodic images, `lennard_jones` needs a `cutoff` and raises `ValueError` without one. `repel` without a `cutoff` uses $(1 + \ln 100/\alpha)$ times the largest sum of covalent radii in the system (3.7 $r_0$ with the default $\alpha$), where the exponential term has fallen to 1% of its value at $r_0$. Without periodic images both still count every pair, with unchanged results.
- **Breaking:** `wrap_positions(center=...)` has the meaning of ASE's `center`: it wraps into fractional coordinates `[center - 0.5, center + 0.5)`, where it used `[0.5 - center, 1.5 - center)`. The default, 0.5, is unchanged.
- `mace` and `newtonnet` loaded from `model_path`, `ani` and `leftnet` raise `ValueError` for images with periodic boundary conditions, whose periodic copies they do not see; with them, the energy jumped when an atom crossed a cell face. Your own `MACECalculator` or NewtonNet `MLAseCalculator` as the potential handles periodic images.
- `leftnet` raises `ValueError` for elements other than H, C, N and O, the ones its model was trained on; other elements were silently encoded as no element.
- `uma` raises `ValueError` when it is built for images with mixed periodic boundary conditions, such as a slab's `[True, True, False]`, on fairchem-core older than 2.21.0, which fails on them at the first evaluation; fairchem-core 2.21.0 and later run them.
- The `linear` path raises a `ValueError` that names it when it is optimized or fitted to intermediate images, in place of PyTorch's "optimizer got an empty parameter list", and `soft_one_hot` raises `ValueError` for fewer than two bumps (`n=1` divided by zero).
- The install instructions for `mace` name `pyg-lib`, which `torch_geometric` 2.8 and later needs for `radius_graph`, in place of `torch-cluster`.
- A wrong or missing key in a configuration now raises a `TypeError` that names where the key sits (`initialization_params`, `path_params`, `potential_params`, `integrator_params`, `optimizer_params`, `optimizer_params.optimizer`, `optimizer_params.lr_scheduler`, `optimizer_params.ts_time_loss`, `optimizer_params.ts_region_loss`, `integrator_params.loss_kwargs.<loss>`, `integrator_params.loss_schedulers.<loss>`, `integrator_params.integration_envelope`, or a stage, `optimization_params[<n>]`), the component (`loss 'bond_length'`, `path 'mlp'`, ...), the bad or missing key, the valid keys and, when one is close, a suggestion (`did you mean 'max_batch'?`). It used to be Python's `TypeError: PathIntegrator.__init__() got an unexpected keyword argument 'max_btach'`, which for the TS losses named the private class `_TSLoss`. The type is unchanged. The same check covers the keys of the schedulers, `torch.optim` optimizers and your own paths, potentials and losses (also when they take `**kwargs` and pass it to `super().__init__`); a key that a class consumes from its own `**kwargs` is still accepted, and a `TypeError` raised inside a constructor is unchanged. One function, `_call_with_config` in `popcornn.tools.registry`, does it for every place that passes a config to a constructor. A key that popcornn sets itself (`device`, `dtype`, `images`, `track_loss`, ...) in one of these sections is reported as such. See the [configuration reference](https://khegazy.github.io/popcornn/configuration.html).
- `PathIntegrator` raises `ValueError` when `loss_scales`, `loss_kwargs` or `loss_schedulers` is given without `loss_names`, since they were ignored. `optimize_path()` with no stages, `ts_search_rtol` or `ts_search_atol` in a stage with `track_ts` off, and `start_threshold_after` with no `threshold` now log a warning that says what to change; a run that sets none of them logs nothing new. The `ValueError` for a `loss_kwargs` or `loss_schedulers` key that is not in `loss_names` now names the key's place.
- Errors raised inside a component you wrote now name it: a loss that reads a variable outside its `requires` raises a `KeyError` that names the loss and the variable, and says to add it to `requires`; a loss that returns a tensor cut from the autograd graph (`.detach()`, `.item()`, numpy) although its variables carry one raises a `ValueError` that names the loss (it was torch's "element 0 of tensors does not require grad", or no error next to other losses); a path with a parameter that `get_positions` never uses raises a `ValueError` that names the path class and the parameters (it was torch's `allow_unused` error). `register_potential` raises `TypeError` for a class without `forward`, and `register_loss` for a class without `evaluate`, when it is registered; they were an empty `NotImplementedError` and Python's "Can't instantiate abstract class".
- **Breaking:** a potential whose energies or forces do not require gradients, while the positions do and autograd is on, raises a `ValueError` that names the potential, where it used to run and move the path along a wrong gradient. It is the check of `BasePath` that already tests the shapes. Forces that are constant because the energy is linear in the positions are accepted, and so is any output under `torch.no_grad`. The built-in `constant` potential multiplies the positions by zero to keep its outputs attached, with the same values.
- The type hints of `get_positions` of the built-in paths say `torch.Tensor` for the path parameter, where `Linear` and `MLP` said `float`. The docs list the TS losses' classes and settings in one table (the [losses reference](https://khegazy.github.io/popcornn/reference/losses.html#ts-losses)), and the error for a loss that needs a variable that is not available points to the section "The variables" of the extending guide instead of a page that no longer exists.

### Removed

- **Breaking:** `popcornn.paths.path_dict`. To add a path, decorate its class with `@register_path("name")` instead of adding it to the dictionary; `PATHS` in `popcornn.path.base_path` holds the registered paths.
- **Breaking:** the `left` name of the `leftnet` potential; use `leftnet`.
- The checks on your own ASE calculator (`_NATIVE_CALCULATORS`, `_CALCULATOR_METHODS`, `_native_name`, `_check_native`) moved from `popcornn.potentials` to the new module `popcornn.potential.calculator`. They are private names, so only code that imported them changes.
- **Breaking:** the `escaip` and `chgnet` potentials. `escaip` could not be imported with any fairchem-core 2.x, and `chgnet` was an unregistered placeholder. EScAIP now ships with fairchem-core itself.
- `tests_ongoing/`: its test plans, now carried out in `tests/`, and its old configs and NewtonNet checkpoints, which used settings from before 0.2.0 and no longer ran.

### Fixed

- `name: uma` returned energies and forces detached from the positions with fairchem-core 2.26 (whose predictor detaches its outputs unless the model is in training mode), so the force-based losses got no gradient through the forces, and nothing failed. The model is now called directly, with only the force head set to keep its graph during the call, and put back afterwards; this also works with predictors that fairchem compiled or whose experts it merged.
- `name: uma` passed spin 0 when the images did not set `atoms.info["spin"]`. For the `omol` task the spin is the multiplicity, which fairchem's own calculator takes as 1 when it is missing, and 0 is outside UMA's training: on the reactant of `examples/configs/gg3.xyz` with `uma-s-1p2`, spin 0 shifted the energy by 3.25 eV and the forces by up to 0.54 eV/Å (0.03 eV with `uma-s-1p1`), and the returned structures carried `spin=0` into any later fairchem calculation. A missing charge or spin now gets fairchem's defaults (for `omol`, charge 0 and spin 1, with fairchem's warning).
- `lennard_jones` and `repel` with periodic images counted one copy of each pair and none of an atom with its own copies, which matched a periodic sum only when `cutoff` was at most half the cell's smallest face-to-face width; on a 2 × 2 × 3 Pt(111) slab, nearest neighbors came out 4.80 Å apart instead of 2.77 Å and the Lennard-Jones energy was 40 to 46% off at every cutoff. They now sum over every periodic copy within `cutoff`, as ASE's `neighbor_list` and `LennardJones` do. A batch in which no pair falls within the cutoff no longer raises.
- `name: mace` kept at most 32 neighbors per atom (`torch_geometric`'s default), so for compact structures with more neighbors within the model's cutoff it was not the model's energy: on a 192-atom water cluster, 0.39 eV and up to 0.34 eV/Å off `MACECalculator`. It now keeps every neighbor.
- The TS force norm and largest force (`ts_force_norm`, `ts_force_mag`, the progress table's `force` column, the stage-end line and `find_ts`'s warning) included the forces on atoms fixed with `FixAtoms`; they now leave them out, as `get_ts().get_forces()` and ASE do. Convergence never depended on them.
- `process_images` (and so `Popcornn` given a list of periodic `ase.Atoms`) moved atoms of your own structures by whole cell vectors when unwrapping them; it now unwraps copies.
- `wrap_positions` with a `center` that is not a multiple of 0.5 returned positions that were not a periodic copy of the input.
- `constant` raised `AttributeError`; it returns the energy `scale` and zero forces.
- `schwefel` added its constant $418.9829$ once per coordinate in each of the $D$ terms, so its energy was offset by $418.9829\,D^2$ instead of $418.9829\,D$; forces were unaffected.
- Forces computed by autograd failed on the `linear` path unless `t` required gradients.

## [0.7.0] - 2026-12-03

The TS loss and the TS region loss move into their own classes and take their settings as one dict each. Users can now write their own integrands and use them in the path integral, the TS loss and the TS region loss. Schedulers return: the weights of the path integral, the TS loss and the TS region loss can change during a stage, driven by any `torch.optim.lr_scheduler` class, and the path integral can be weighted in time by an integration envelope. The documentation website is rebuilt with Sphinx, with a configuration reference generated from the docstrings and plain-text copies of the site for AI agents.

### Added

- Loss-weight schedulers (`popcornn.tools.scheduler`). `integrator_params.path_integrand_schedulers` and a `schedulers` key in `ts_time_loss` and `ts_region_loss` schedule each term's scale, keyed by integrand name. A scheduler is `{name: <class>, ...arguments}`, where the class is any of `torch.optim.lr_scheduler` except `ReduceLROnPlateau` (`SequentialLR` and `ChainedScheduler` take a list of scheduler dicts; a nested `SequentialLR` or `ChainedScheduler` can come only first in a `SequentialLR`, and `ChainedScheduler` cannot hold `anneal`, `OneCycleLR`, `CyclicLR`, `CosineAnnealingWarmRestarts` or `LambdaLR`, which set the value outright and would undo the others; either raises `ValueError` when the stage is built), or popcornn's `anneal`, which goes from the configured value to `end_value` in `total_iters` steps, linearly or with a cosine, then holds. A scheduled value starts from its configured scale; every scheduler steps once per iteration, after the optimizer step, and each stage restarts them. `lr_scheduler` is built the same way, so it accepts `anneal` and nested schedulers too. `ScheduledValue` holds a scheduled number. See the [advanced docs](https://khegazy.github.io/popcornn/user_guide/schedules.html#schedulers).
- `register_scheduler(name, cls)` in `popcornn.tools`: makes a user-defined subclass of `torch.optim.lr_scheduler.LRScheduler` usable by name in every scheduler dict, from Python or YAML. A built-in name cannot be registered; registering a user name again replaces it with a warning. See [Custom schedulers](https://khegazy.github.io/popcornn/user_guide/extending.html#custom-schedulers), which also gives the exact replacements for the removed `linear` and `cosine` schedulers.
- `optimizer_params.start_threshold_after`: the iteration from which the `threshold` convergence check runs. By default the check waits until every scheduled loss weight (the TS losses' included) and integration-envelope parameter has stopped changing (its finish step, read from the scheduler's settings), since until then the loss the stage minimizes is still changing. A schedule with no finish step, such as the periodic `cosineannealinglr`, needs it set when `threshold` is set. A stage whose check would start at or after its last iteration logs a warning, since its `threshold` can then never end it early. The learning-rate scheduler does not delay the check. A scheduled loss weight stops stepping at its finish step, so a top-level `onecyclelr` holds its last value instead of raising past `total_steps`.
- `register_integration_envelope(name, function)` in `popcornn.tools`: makes a user-defined integration envelope, a function `e(s, <parameter>=<default>, ...)` with `e(0) = 0` and `e(1) = 1` that returns a tensor of the shape of `s`, usable by name; its parameters can be set and scheduled like the built-ins' `order` and `variance`. The built-in envelopes are now the functions `sine_envelope`, `poly_envelope`, `gauss_envelope` and `sine_gauss_envelope`. `register_integrand`, `register_scheduler` and `register_integration_envelope` share one implementation (`popcornn.tools.registry`).
- The metrics file gains the scheduled values each iteration used, scheduled or not: `path_scale_<name>`, `ts_scale_<name>` and `tsr_scale_<name>` per integrand, and `integration_envelope_<parameter>`.
- Integration envelopes (Supplementary Note D of Hegazy et al., [arXiv:2611.22272](https://arxiv.org/abs/2611.22272)), `integrator_params.integration_envelope`: the path integral becomes the integral of `w(t) L(t)`, with `w(t) = 1 / (1 + strength * e(s))` and `s` running from 0 at the integration bounds to 1 at their midpoint, so the path's ends are weighted more than its middle until `strength` is scheduled to 0; annealing it is a curriculum analogous to the growing string method, as the docs explain. Envelope functions `e` (`name`): `sine`, `poly` (`order`), `gauss` and `sine_gauss` (`variance`). `strength`, `order` and `variance` can be scheduled. Class `IntegrationEnvelope` in `popcornn.tools.integrand`. See the [advanced docs](https://khegazy.github.io/popcornn/user_guide/schedules.html#integration-envelope).

- `register_integrand(name, cls)` in `popcornn.tools`: makes a user-defined `PathIntegrand` subclass usable by name in `path_integrand_names` and in the `names` of `ts_time_loss` and `ts_region_loss`, without editing popcornn. A built-in name cannot be registered; registering a user name again replaces it with a warning. `INTEGRAND_VARIABLES` lists the variables an integrand can read. See the new [Custom integrands](https://khegazy.github.io/popcornn/user_guide/extending.html#custom-integrands) page, which lists every variable, its shape and where it is available.
- `kwargs` for the TS loss and the TS region loss: constructor arguments per integrand name, as `path_integrand_kwargs` gives the path integral's.
- The TS loss's integrands can read `reactant_energy` and `product_energy`, the energies at `t = 0` and `t = 1` from the iteration's TS search (constants, shape `[1, 1]`), so for example `energies - reactant_energy` is a loss on the forward barrier.
- `popcornn.optimization.ts_losses`: `TSTimeLoss` and `TSRegionLoss`, which compute the two losses, and `TSLossResult`, which holds a loss's value, gradient norm and, for the region loss, window.
- The metrics file (written with `log_path`) gains the field `ts_time`, which the progress table already showed.
- `PathIntegrator.integrate_path(..., settings_from=other)` adopts the settings another integrator learned while integrating; with padaquad, the batch size of its last call, after any out-of-memory reduction. The TS region integral passes the stage's integrator, so every iteration's region integral uses the batch size that iteration's path integral used. Before, it used the batch size the path integral had found at the first iteration with a TS, and never followed a later out-of-memory reduction.
- `StepLosses.metrics()` and `BasePath.ts_metrics()` return the values of the progress table and the metrics file as Python floats, ints or `None`, under their metrics names.
- `ts_search_rtol` and `ts_search_atol`, two optional keys of a stage: the tolerances of the integral that the TS search at the end of the stage reads. They default to the stage integrator's `rtol` and `atol`, as before, and are checked when the stage is built.

### Changed

- Daniel Barter, an author of the paper, is added to the package's authors.
- The documentation website is rebuilt with Sphinx and the PyData theme, in the style of the NumPy documentation, and reorganized for readers who come back to look up options: Getting started (with a one-page quick reference), a User guide with one page per topic (stages, potentials, paths, losses, the TS search and TS losses, schedules, convergence, memory, output, troubleshooting, extending popcornn), a Configuration reference, an API reference with one page per public class and function, Examples, and the convergence-recipe derivation. The Configuration reference is generated from the docstrings of the functions that receive each configuration section, so every key is documented in exactly one place and can be linked by its full name (for example `integrator_params.rtol`); the build fails if a parameter is undocumented. For AI agents the site also serves `llms.txt`, an index of the pages, and two plain-text copies rendered from the built pages: `llms-core.txt` (getting started, the quick reference, the configuration reference and the examples) and `llms-full.txt` (every page, API reference included). It is built on every pull request and published to GitHub Pages on each release (`.github/workflows/docs.yaml`). The README is shortened for PyPI and links to the site and the paper, which is also linked from the header of every page and from the package's PyPI links. The `docs` extra now installs the Sphinx toolchain instead of MkDocs.
- **Breaking:** the TS-loss settings in a stage's `optimizer_params` are now two dicts. `ts_time_loss_names` and `ts_time_loss_scales` become `ts_time_loss: {names: ..., scales: ...}`, and `ts_region_loss_names`, `_scales`, `_window`, `_rtol` and `_atol` become `ts_region_loss: {names: ..., scales: ..., window: ..., rtol: ..., atol: ...}`. The old keys raise `TypeError`. See the [advanced docs](https://khegazy.github.io/popcornn/user_guide/ts_search.html#transition-state-losses).
- **Breaking:** `StepLosses.ts` and `StepLosses.ts_region` are renamed `ts_time_loss` and `ts_region_loss`, since they hold losses and not a transition state, and are now result objects: read `losses.ts_time_loss.value` and `losses.ts_time_loss.grad_norm`, and `losses.ts_region_loss.value`, `.grad_norm` and `.bounds`. The fields `ts_grad_norm`, `ts_region_grad_norm` and `ts_region_bounds` are gone. `losses.path` is still a tensor.
- **Breaking:** `PathOptimizer` takes the stage's integrator, `PathOptimizer(path, integrator, ...)`, and `optimization_step(path, ...)` no longer does. It no longer takes `device` or `dtype`. The TS region loss builds its integrator when the stage is built, from the stage integrator's settings, instead of at the first iteration with a TS. `PathIntegrator` stores `max_batch`. `TS_REGION_WINDOWS` is gone from `popcornn.optimization.optimizer`; the four window definitions are listed in `TSRegionLoss`'s docstring.
- **Breaking:** integrands are checked. An integrand that requires a variable that is not available where it is used, or whose `requires` is a string such as `("positions")` instead of a tuple, raises `ValueError` when the stage is built (the check reads the `requires` of the constructed integrand, so a constructor may set it); an integrand's `evaluate` receives only the variables in its `requires`, so reading another raises `KeyError`; and an output that is not of shape `[N, 1]` raises `ValueError`. Every built-in integrand passes these checks.
- **Breaking:** the scheduler classes `SchedulerBase`, `Linear` and `Cosine`, `SCHEDULER_DICT` and `get_schedulers` are gone; use `anneal` or a torch class. `path_integrand_schedulers` moves from `optimizer_params`, where the docs put it but `PathOptimizer` rejected it, to `integrator_params`, next to `path_integrand_scales`.
- **Breaking:** `IntegrandTerm.scale` is a `ScheduledValue`; read the current weight as `term.scale.value`. `PathIntegrator.update_integrand_scales`, the `integrand_scales` argument of `PathIntegrator.integrate_path` and `PathOptimizer.set_lr_scheduler` are gone: schedules now live with their terms, and `PathOptimizer` steps them.
- A stage with `track_ts` off clears an earlier stage's TS once the stage is built, instead of at its end. Its rows, stage-end line and `get_ts()` behave as before; a stage whose settings raise leaves the earlier TS in place.
- Names that only popcornn itself uses are now private (they start with `_`), so the documentation site no longer lists them: `PathOptimizer.set_optimizer`, `PathIntegrator.vector_norm` and `N_integrals`, `resolve_variables`, `IntegrationEnvelope.check_settings`, `popcornn.tools.scheduler.finish_step` (the attribute `ScheduledValue.finish_step` stays public), `popcornn.tools.registry.register`, `popcornn.optimization.initialize_path.loss_init`, the base class `TSLoss`, `TSRegionLoss.bounds`, the activations `TemperedSoftmax`, `SquaredSoftmax` and `SharpActivation`, `set_r0` of the `morse` and `harmonic` potentials, `load_model` and `data_formatter` of the machine-learned potentials, and `LinearPath.vec`.
- Every docstring is rewritten in the NumPy format for chemistry readers, with units, tensor shapes and links to the docs pages. [docs/development/docstrings.md](https://khegazy.github.io/popcornn/development/docstrings.html) gives the writing rules.
- The documentation pages are checked against the code and rewritten for chemistry readers, after four rounds of review by readers in that role. New pages: a [glossary](https://khegazy.github.io/popcornn/glossary.html) and [Input structures](https://khegazy.github.io/popcornn/user_guide/structures.html) (accepted inputs, intermediate images, periodic cells, fixed atoms, charge and spin, outputs). Corrections include: the convergence recipe is the paper's (`pvre`, `rtol: 1.0`, `threshold: 0.1`), which the example configurations use, and the `pvre_pseudo_huber` threshold rule is marked unvalidated; the force target is a norm over all coordinates, not the largest force on one atom; the converged path is not a minimum-energy path; wrong integrator defaults, the unregistered `chgnet`, the broken `constant` and `escaip`, the neighbor caps of the MACE and Orb wrappers, and each potential's handling of periodic cells are documented as the code behaves.
- **Breaking:** `PathOptimizer.optimization_step()` no longer takes a `path` argument; it steps the path the optimizer was built with. Before, a different path passed there got the gradient and the TS search while the optimizer stepped the parameters of its own path.
- The TS search (`BasePath.ts_search`) evaluates its points (both ends and every energy peak) in calls of at most `max_batch` points, a new optional argument. popcornn passes the batch size padaquad found to fit for the stage's integrals, so the TS search no longer evaluates all its points in one call.
- Importing popcornn sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` only if the variable is not already set, so a value the user set is kept.
- Type hints: `Popcornn(images=...)` accepts a file name, a list, an array or a tensor; `optimize_path(*optimization_params)` takes one `dict` per stage; `radius_graph` returns a `dict` of tensors.
- Missing or wrong settings raise a `ValueError` that names the setting, instead of an unrelated error or none:
  - `Popcornn` without `path_params` (was `TypeError`), and a stage without `potential_params` (was `TypeError`).
  - A stage without `integrator_params.path_integrand_names`, at the first `integrate_path` call (was `AttributeError: 'int' object has no attribute 'shape'`).
  - `integrate_path` with a path on another device or in another dtype than the integrator's (was PyTorch's `RuntimeError`; with `device=None` padaquad picks a GPU when one is present), or with bounds outside `0 <= t_init < t_final <= 1` (was accepted).
  - `norm` other than the string `'2'` or `'max'`, now when the integrator is built (was at the first integral).
  - `threshold` that is not None or a finite number > 0, and `patience` that is not an integer >= 1 (both were accepted).
  - A `PathIntegrator` `rtol`, `atol`, `loss_rtol` or `loss_atol` that is not a finite number >= 0, such as the string `"1e-2"` (padaquad accepted a string or a bool). The TS region loss's own check of its `rtol` and `atol` now comes from this one, so its message no longer starts with `ts_region_loss.`.
  - An optimizer name that is not an optimizer class of `torch.optim` (was `KeyError`), and an `mlp` `activation` that is not an elementwise activation of `torch.nn` (was `KeyError`, or a later `TypeError` for names such as `linear`).
  - Fewer than two images (was an `assert`, which `python -O` removes), and images of an unsupported type (the message named the dtype, not the type).
- The integral at the end of a stage with `track_ts` on no longer computes the loss, which nothing read, unless `track_loss` is on. It was also the source of padaquad's "The integral did not converge" warning at the end of a stage.

### Removed

- **Breaking:** `import_yaml`, which `import_run_config` only wrapped. `import_run_config` now loads the YAML file itself.
- **Breaking:** the `softmax` path (`SoftMaxPath`). It was the same network as `mlp` with `activation: softmax` and `depth: 2`; use that, with `kappa` equal to the old `sharpening` squared.
- **Breaking:** the `E_mean` integrand, which gave the same values as `E`.
- **Breaking:** `MinimaUpdate`, which nothing in popcornn used.
- The `find_ts` argument of `BasePath`, which nothing read; `track_ts` sets whether the TS search runs.
- The evaluation counters of the paths and potentials, which nothing read, and `MLPpath`'s list of layers, which repeated `MLPpath.mlp`.
- `popcornn/tools/tests.py` (#92), whose helpers used the API before 0.2.0, and the old scheduler and time-weighted-loss tests. `tests/test_schedulers.py` remakes them for the current code, with new stored trajectory benchmarks in `tests/benchmarks`.

### Fixed

- `import_run_config` read `1e-5`-style numbers, which have no decimal point, as strings, as PyYAML does (YAML 1.1); a setting such as `lr: 1e-3` or `eta_min: 1e-5` reached its class as a string. They are now floats, as in YAML 1.2.
- An integrand that requires `positions` received `None`; it now receives the path's positions.
- `resolve_variables`, given cached values at other times than the ones asked for, returned those stale values; it now evaluates the path at the new times. No popcornn caller passes such a cache.
- A stage closes its metrics file (`log_path`) even when a step raises an error.

## [0.6.0] - 2026-11-30

The transition-state (TS) search never reports an endpoint as the TS. The TS loss and the TS region loss return, and each stage can turn the TS search on or off with its own `track_ts`.

### Added

- The TS loss (Eq. B47 of Hegazy et al., [arXiv:2611.22272](https://arxiv.org/abs/2611.22272)): `ts_time_loss_names` and `ts_time_loss_scales` in a stage's `optimizer_params` evaluate integrands such as `F_mag` or `E` at each iteration's predicted TS time, with constant weights, and add their gradient to the Adam step. The TS time is held fixed, so no gradient flows through the search. The loss is never used for the convergence check, which still reads only the path integral's gradient norm, so a large TS weight can keep a stage from converging. On an iteration whose path has no TS, the loss is skipped; the first skip of a stage logs a warning. A TS loss in a stage with `track_ts` off raises `ValueError`. See the [advanced docs](https://github.com/khegazy/popcornn/blob/v0.6.0/docs/advanced.md#transition-state-losses).
- The TS region loss (Eq. B48 of Hegazy et al., [arXiv:2611.22272](https://arxiv.org/abs/2611.22272)): `ts_region_loss_names`, `ts_region_loss_scales`, `ts_region_loss_window`, `ts_region_loss_rtol` and `ts_region_loss_atol` in a stage's `optimizer_params` integrate integrands such as `E` or `F_mag` over a window around each iteration's predicted TS, with constant weights, and add the gradient to the Adam step. The window is required and is one of four definitions: `fixed` (a half-width in `t`), `samples` (a number of quadrature nodes on each side), `energy` (where the energy is within `delta_energy` of the TS) and `barrier_fraction` (as `energy`, with a fraction of the smaller barrier). The window is held fixed within an iteration. A second integrator, built from the stage's integrator settings and batch size, integrates the loss at its own tolerances (default `rtol` 0.01, `atol` 0). Like the TS loss, it is never used for the convergence check, it needs `track_ts`, and it is skipped on an iteration whose path has no TS; such an iteration counts one skip in `ts_loss_skips`, whichever TS losses are set. See the [advanced docs](https://github.com/khegazy/popcornn/blob/v0.6.0/docs/advanced.md#ts-region-loss).
- `track_ts` as a stage key, next to `num_optimizer_iterations`. A stage's value overrides the `Popcornn` constructor's for that stage. It must be a bool (`TypeError` otherwise).
- The progress table gains the columns `ts_loss`, `ts_grad`, `tsr_loss`, `tsr_grad`, `tsr_t_i` and `tsr_t_f`, and the metrics file (written with `log_path`) the fields `ts_loss`, `ts_grad_norm`, `ts_loss_skips` (the number of iterations of the stage so far on which the TS losses were skipped), `tsr_loss`, `tsr_grad_norm`, `tsr_t_i` and `tsr_t_f` (the TS region loss's value, gradient norm and window).
- `path.endpoint_energies`: the energies at `t = 0` and `t = 1` that `BasePath.ts_search` compared the TS with, kept when there is a TS (`None` otherwise). `BasePath.clear_ts()` sets the seven TS fields to `None`, and `PathIntegrator.vector_norm()` applies the integrator's `norm` to a flat gradient. `PathIntegrator` keeps its `runtime_checks` setting as an attribute.

### Changed

- **Breaking:** `Popcornn`'s `track_ts` now defaults to `True` (it was `False`). Runs that relied on the old default now run the TS search every iteration, which costs one batched forward pass per iteration, and record the integrand values, which overrides `record_evaluations: false`. Set `track_ts: false` in a stage, or in the constructor, to get the old behaviour. The geodesic interpolation stage of `examples/configs/gg3.yaml`, and of the same recipe in the docs, now sets `track_ts: false`. `examples/configs/wolfe.yaml` now sets `track_ts: true` (it was `false`), so that `examples/run.py` still reports its TS.
- **Breaking:** a stage with `track_ts` off no longer runs the TS search at its end. Its stage-end line prints `barrier=—  ts_force_norm=—`, it clears the path's TS fields, and `Popcornn.get_ts()` after it raises `ValueError`, whose message now names this cause. Before, every stage ended with a TS search.
- **Breaking:** `PathOptimizer.optimization_step` returns a `StepLosses` (in `popcornn.optimization.optimizer`) instead of the integrator's output. Its fields are detached 0-d tensors: `path` is the path integral of the loss (`None` unless `track_loss` is on), `path_grad_norm` the convergence signal, `ts` and `ts_grad_norm` the TS loss and the norm of its gradient, and `ts_region`, `ts_region_grad_norm` and `ts_region_bounds` the TS region loss, the norm of its gradient and its window `(t_i, t_f)` (each `None` when that loss is off); `total` sums the losses. The full integration result stays in `integrator.integral_output`.
- **Breaking:** the TS is now the highest peak of the energy strictly between the endpoints, and only if it is strictly higher than both the reactant and the product. A path with no peak, or whose highest peak is not higher than both endpoints (for example a barrierless reaction), now has no TS: `path.ts_time`, `ts_energy`, `ts_force`, `ts_force_mag` and `barrier` are `None`, `Popcornn.get_ts()` raises `ValueError`, the stage-end log line prints `barrier=—  ts_force_norm=—`, and `examples/run.py` warns and writes no `popcornn_ts.xyz`. Before, the higher endpoint was reported, with a barrier of zero or `E_P - E_R`.
- **Breaking:** `path.n_crossings` is renamed `n_peaks` and counts the peaks found, not every sign change of `dE/dt`. The metrics-file field `n_crossings` (written with `log_path`) is renamed `n_peaks`, which breaks scripts that read it, and the progress-table column `crossings` is renamed `peaks`. `BasePath.__init__` now sets all six TS fields to `None`.

### Fixed

- With `integrate_gradient: false`, `PathIntegrator.integrate_path` reported in `grad_integral` and `grad_norm` the sum of every gradient in `param.grad`, including those of earlier calls since the last `zero_grad`, instead of its own. It now sets the earlier gradients aside during the call and adds them back after it, so each call reports its own gradient and `param.grad` still ends with the sum. Calls right after `zero_grad`, such as the path integral of every optimizer step, are unchanged.
- With Gauss–Kronrod quadrature (`gk7`, the default, and `gk21`), a TS between the first two or the last two samples is now found. Before, those two segments were never scanned, so a TS close to an endpoint was missed and the endpoint was reported instead. Samples at exactly `t = 0` or `t = 1`, which Clenshaw–Curtis and the Runge–Kutta methods place there, are still not scanned, because the sign of `dE/dt` at a minimum is rounding noise. See the [advanced docs](https://github.com/khegazy/popcornn/blob/v0.6.0/docs/advanced.md#how-the-ts-is-found).
- `BasePath.ts_search` raises `ValueError` when `dE/dt` in the samples, or the energy it evaluates at `t = 0`, `t = 1` or a peak, is NaN or inf. Before, a NaN in `dE/dt` dropped the peak it touched, and a NaN energy could win the search; with the new rule either would read as "no TS". It also raises when the potential returns more than one energy column, which it never checked before.

## [0.5.0] - 2026-11-28

Removes the leftover rotation and translation flags from `BasePotential`, and the unused plotting modules `popcornn.tools.visualize` and `popcornn.tools.traceplot`; fixes the strict docs build.

### Removed

- **Breaking:** `BasePotential` no longer accepts `add_azimuthal_dof` and `add_translation_dof`, and no longer sets the attributes `point_option` and `point_arg`. The flags have had no effect since `point_transform` was removed in #59. Passing either one now raises `TypeError`, like any other unknown key (0.3.0).
- **Breaking:** `popcornn.tools.visualize`. Its contour and animation functions failed whenever they were given a potential, `animate_optimization_2d` also failed without one, and `_plot_added_rot_dof` raised `TypeError` (#102). `plot_path`, which worked, is removed with the module.
- **Breaking:** `popcornn.tools.traceplot` (added in 0.2.0). It worked, but nothing in popcornn, its tests, examples or docs imported it.

### Fixed

- `mkdocs build --strict` failed because the 0.4.0 entry below linked to `docs/memory-and-oom.md` by a path relative to the repository root. The docs site also shows this changelog, under `example_docs/about/`, where that path does not exist. The link now points to the page on GitHub, which works in both places.

## [0.4.1] - 2026-11-28

Expands the test suite (exact path-integral and gradient references, Morse and harmonic references, `initialize_path`, an atomic end-to-end run, and shared test infrastructure), adds `initial_mesh`, and fixes the bugs those tests found.

### Added

- `initial_mesh` in `integrator_params`: the starting mesh of each integral's first call (increasing times, for example `[[0.0], [0.3], [0.7], [1.0]]`, cut or extended to the integration bounds). Later calls start from the previous call's refined mesh as before. The default, `null`, keeps padaquad's random starting mesh, so a run then depends on the random seed and on how padaquad draws that mesh; a fixed mesh removes both. The test suite uses one.

### Changed

- `initialize_path`'s "Finished path initialization after N iterations" message counts the Adam steps taken; before, it showed one less than the steps taken whenever the fit took at least one step. Its DEBUG progress line no longer shows the relative change of the loss. A negative `max_steps` raises `ValueError`. The fit threshold is the module constant `popcornn.optimization.initialize_path.INIT_LOSS_THRESHOLD` (1e-8, unchanged).
- `initialize_path` raises `ValueError` when its loss is NaN or Inf (a NaN or Inf target or path output); before, it ran all `max_steps` steps and returned NaN parameters with only a warning. Targets whose shape differs from the path's predictions also raise `ValueError` instead of `AssertionError`.
- `process_images` raises `ValueError` when the frames differ in shape, atomic numbers, pbc, cell, constraints, tags, charge or spin. Its checks could never fail before (`np.all` of a generator is always true), so such input was accepted and the first frame's values were used.

### Fixed

- `MorsePotential` and `HarmonicPotential` return energies in the configured `dtype`; in float32 runs they returned float64 energies (#94).
- `initialize_path`, which `Popcornn` runs when given more than two images, no longer takes one more Adam step after its loss falls below the threshold, so it returns the path that met it. Before, that step could leave the path above the threshold (in a 60-seed sweep at the default width, 3 runs ended above 1e-8, the worst at 1.75e-8). Runs started from intermediate images therefore give slightly different paths.
- `initialize_path` logs a WARNING when it reaches `max_steps` before its loss falls below the threshold; it returned silently (#91).
- Frames returned by `get_discrete_path()` and `get_ts()` for an input with fixed atoms carry the input's `FixAtoms` indices. They were built from the per-coordinate mask, so atom i became indices 3i to 3i+2, and writing such a frame (for example to extxyz, as `examples/run.py` does) raised `IndexError`. The optimization itself was not affected.
- A stage with `num_optimizer_iterations: 0` no longer raises `ZeroDivisionError` in its stage-end log line; it runs only the stage-end diagnostic and reports `time/iter=nan`.

## [0.4.0] - 2026-11-26

Moves to padaquad 2.0.0, which no longer keeps a warm-start mesh and batch size on its solver and no longer runs a memory benchmark. popcornn now passes each solver's state from one integration to the next itself.

### Added

- padaquad's four memory options in `integrator_params`, passed to both of `PathIntegrator`'s solvers: `trade_speed_for_memory` (default `true`; padaquad's default is `false`), `evaluation_buffer` (default 5 GiB; padaquad's default is `null`), `result_device` (default `cpu`) and `record_evaluations` (default `true`). They decide where and when integrand values are held during an integral and never change the evaluated points, the mesh or the integral. With `trade_speed_for_memory: true` the GPU holds at most the buffer plus one call's values instead of a refinement pass's, which matters when the gradient is very large, as in catalysis with many atoms kept in the path. `trade_speed_for_memory` and `evaluation_buffer` apply only with `integrate_gradient: true` and are ignored otherwise. The values are always recorded while `track_ts` is on, because the transition-state samples are read from them. See [Memory & OOM](https://github.com/khegazy/popcornn/blob/v0.4.0/docs/memory-and-oom.md#memory-options).
- The README's examples table gives each example's runtime, and the README gives the time `pip install` takes (about 2.5 min).
- padaquad's `runtime_checks` in `integrator_params`, passed to both solvers, default `false` (padaquad's default is `true`). `true` raises naming the points where the integrand is NaN or Inf and checks padaquad's own bookkeeping once per call; `false` skips these checks, which saves time and temporary arrays as large as a call's output.

### Changed

- **Breaking:** requires `padaquad >= 2.0.0, < 3` (was `>= 1.4.0`). padaquad 2.0.0 removed `same_f` and `solver.previous_max_batch`, which `PathIntegrator` used, and `integrate` now returns `(result, state)`. popcornn 0.4.0 does not run on padaquad 1.x, and popcornn 0.2.0 to 0.3.0 do not run on padaquad 2.x. Their requirements (`padaquad >= 1.3.0` or `>= 1.4.0`) do not exclude 2.x, so install them with `padaquad < 2`.
- `PathIntegrator` passes the `IntegrationState` each solver returned (its refined mesh and batch size) to that solver's next call, which keeps the warm start of earlier releases. A size reduced after an out-of-memory error is still kept for the rest of the stage. The returned `IntegrationResult` no longer has `mesh_optimal` (padaquad moved it to the state).
- With `max_batch: null`, padaquad no longer measures memory. It calls the integrand on 10, 100 and 1,000 copies of one point, starts from the largest call that ran, then grows the batch by factors of 10 until a call runs out of memory and retries that call at 0.75 times its size until it fits. Expect a few "Caught OOM" warnings in the first integration of a stage. On a CPU, pin `max_batch`: an allocation that does not fit can get the process killed instead of raising an error.
- The `track_loss` integral finds its own batch size instead of starting from the gradient integral's, which needs far more memory per point (and, once reduced after an out-of-memory error, would never grow again).
- With `integrate_gradient: false`, an out-of-memory error in the integrand or in a backward pass is retried with smaller batches instead of raised. popcornn passes the path's parameters to padaquad (`parameters=`), so the retry also works when a potential uses a custom autograd function.
- **A NaN or Inf integrand value no longer raises by default.** padaquad 1.x raised a `ValueError` naming the points; with popcornn's default `runtime_checks: false` the value is accepted and reaches the gradient. Set `runtime_checks: true` to get the error.
- The Gauss–Kronrod methods evaluate only their interior nodes (padaquad 2.0.0 no longer adds a zero-weight node at each panel end): a `gk7` panel (the default) costs 7 integrand evaluations instead of 9, and `gk21` 21 instead of 23. The integrals are unchanged. The transition-state samples no longer include `t = 0`, `t = 1` or the panel boundaries.
- The per-panel arrays of padaquad's result (nodes, tracked variables) are stored on the CPU by default (`result_device: cpu`) instead of the integration device; the transition-state samples are moved back to the integration device as before.
- Seeded runs do not reproduce earlier releases' iteration counts: padaquad 2.0.0 evaluates other points and sums in another order, and with the examples' tolerances the iteration at which a run stops is very sensitive to such changes (see Known issues). The paths and barriers are the same.
- `integrate_path` bounds that differ from the previous mesh's ends cut that mesh (a bound inside it) or extend it (a bound outside it), as before, except that padaquad 2.0.0 also drops the mesh points within a few rounding steps of a new bound; no caller in popcornn changes the bounds.

### Removed

- The `rost50.yaml` example (a 71-atom reaction with UMA) and its `rost50.xyz`: a run takes several hours (about 36 s per UMA iteration on an A100, and an earlier run had not converged after 648 iterations). `gg3.yaml` remains the UMA example.

### Fixed

- `examples/configs/loss_example.yaml` failed at start-up: it used integrand schedulers and transition-state losses, which `PathOptimizer` currently disables. It now combines `pvre` and `vre` with fixed scales.
- popcornn imported `einops` without listing it as a dependency; it came with padaquad 1.x, which padaquad 2.0.0 no longer depends on, so `import popcornn` failed in a fresh environment. The two uses in `BasePath` are replaced by `torch.flatten` and `torch.unflatten`, and popcornn no longer needs `einops`.
- The `tests` CI workflow installed `tests/requirements.txt`, which no longer exists.
- `PathOptimizer`'s docstring gave `patience` a default of 5; the default is 1.

### Known issues

- With the examples' integrator tolerances (`rtol: 1.0`, `atol: 0`), the measured gradient norm that the convergence test compares with `threshold` can be off by more than the threshold, so how many iterations a run takes is largely chance. On an already converged Müller–Brown path whose accurate gradient norm is 0.070, the examples' settings measured 0.06 to 15.7 depending on the random starting mesh, below the threshold of 0.1 in half the cases; over seeds 0–9 on a CPU, Müller–Brown took 48 to 504 iterations to the same barrier. Compare iteration counts and runtimes over several seeds, not single runs. The examples also do not use the tolerances `docs/convergence.md` recommends (`atol` = threshold/2, `rtol: 0.5`), which narrow the spread but do not remove it.

## [0.3.0] - 2026-11-15

Code is linted and formatted with ruff, on every commit through a pre-commit hook and on every push in CI.

### Added

- A `lint` GitHub Actions workflow that runs the pre-commit hooks (`ruff check` and `ruff format`) on every push, on every branch.
- `pre-commit` in the `dev` extra. The hook runs `ruff check --fix` (safe fixes only) and `ruff format` on each commit; install it once per clone with `pre-commit install` (see the README).
- `.git-blame-ignore-revs`, so `git blame` skips the repository-wide formatting commit.

### Changed

- The whole repository, including the Python examples in `docs/`, is formatted with `ruff format`. Formatting only: no code changes.
- Ruff replaces black and isort: their `pyproject.toml` sections are removed, and the VS Code formatter setting points to the Ruff extension. Ruff's default keeps a bracketed list that ends in a trailing comma one item per line (black was configured to join it).
- The ruff version is set in one place, `.pre-commit-config.yaml` (0.17.4).
- `os.path` calls are replaced with `pathlib.Path`.
- `Popcornn` and `MinimaUpdate` default their dictionary and list arguments to `None` and `()` instead of mutable `{}` and `[]`.
- **Breaking:** `BasePotential.__init__` no longer accepts and ignores unknown keyword arguments; an unexpected key in a potential's configuration raises `TypeError`.
- Removed unused arguments: `log_frequency` from `MinimaUpdate.find_minimum`, and `max_neighbors` from the private `_radius_graph_mic`.

### Fixed

- `radius_graph(..., method="fairchem")` raised `NameError`: the lazy `fairchem` imports were in `radius_graph` instead of `_radius_graph_fairchem`, where the names are used.

### Known issues

- `_plot_added_rot_dof` in `popcornn/tools/visualize.py` raises `TypeError` because `_plot_path` no longer accepts `return_contour_vals` (#102).

## [0.2.2] - 2026-11-15

Progress output goes through Python's `logging` module, with new `log_file` and `quiet` options; popcornn no longer calls `print`.

### Added

- `Popcornn` constructor options `log_file` (also write the progress table to a file) and `quiet` (stop printing it to the screen).

### Changed

- Progress output (the per-iteration table and the path-initialization messages) goes through Python's `logging` module on loggers named `popcornn.*`. `Popcornn` still prints the table to stdout by default, once, even when another library has attached a handler to the root logger. The path-model summary is logged once, by `get_path`, at DEBUG, and the path-fit progress every 1000 steps is at DEBUG. A failure to write a table line (for example an encoding error or a closed pipe) no longer stops the run; `logging` reports it on stderr. Calling `initialize_path` or `randomly_initialize_path` directly no longer prints anything unless logging is configured.

### Removed

- The unused `popcornn.tools.logging` class, and leftover debug prints in `initialize_path`.

### Fixed

- The docs for the per-iteration metrics files named a nonexistent `metrics_log_path` argument; the argument is the constructor's `log_path` directory.

## [0.2.1] - 2026-11-15

Moves to padaquad 1.4.0, which fixes out-of-memory kills when padaquad picks the batch size, and therefore to Python 3.11. Also adds per-stage convergence flags and fixes the MACE, LEFTNet and Orb potentials. Pull requests #85, #86 and #87.

### Added

- `Popcornn.optimize_path()` returns one convergence flag per stage (`True` if the `threshold` check fired, `False` if the stage reached `num_optimizer_iterations` or had no `threshold`) and keeps the list as `Popcornn.converged`.

### Changed

- **Breaking:** requires Python 3.11 or newer (was 3.10). padaquad has required Python 3.11 since padaquad#61, so on Python 3.10 an installer can only resolve padaquad 1.3.0, which lacks the memory fix below. CI now tests Python 3.11 and 3.12.
- Dependencies: requires `padaquad >= 1.4.0` (was 1.3.0). padaquad 1.3.0 sized batches by assuming that the memory of one integrand call grows linearly with the number of points. With `integrate_gradient: true` (the default), popcornn computes each point's gradient in one batched backward pass, whose memory grows with the square of the number of points. A `PathIntegrator` built without `max_batch` could therefore try, or choose, a batch far larger than the available memory, and the operating system killed the process without a catchable error; this is what killed the GitHub CI runners. padaquad 1.4.0 fits the measured memory as a quadratic in the number of points.
- `examples/run.py` plots runs on 2D toy potentials as the optimized path and transition state on the potential's contours, colored by energy relative to the transition state, in `popcornn_path.pdf`. It no longer writes `popcornn_path.json` and `popcornn_ts.json`. Atomistic runs still write `popcornn_path.xyz` and `popcornn_ts.xyz`.

### Fixed

- `MacePotential`, `LeftNetPotential` and `OrbPotential` could not be built: `process_images` stored atomic numbers as int32, which `one_hot` rejects. Atomic numbers are now int64.
- `MacePotential`, `LeftNetPotential` and `OrbPotential` run in the configured `dtype` instead of always float64, and the MACE and Orb models are moved to `device` after loading.

## [0.2.0] - 2026-11-10

Path integration now runs on [padaquad](https://github.com/khegazy/padaquad), and the optimizer integrates the gradient of the loss along the path, stops on the norm of that integrated gradient, and finds the transition state from the integrator's own samples. Pull requests #79, #80, #82 and #83.

### Added

- `PathIntegrator` (`popcornn/tools/integrator.py`), built on padaquad >= 1.3.0, replaces `ODEintegrator`. Settings in `integrator_params`: `method` (default `gk7`), `integrate_gradient` (integrate the per-point gradient, the default, or backpropagate through the loss integral), `rtol`/`atol`, `norm` (`'2'` or `'max'`), `max_batch`, `max_iter` (per-panel refinement cap), `track_loss`, `track_ts`. The mesh and batch size carry over between optimizer steps; a batch size reduced after an out-of-memory error is kept for the rest of the stage.
- Convergence check: a stage stops when the norm of the integrated gradient stays below `optimizer_params.threshold` for `patience` iterations (default 1).
- Transition-state finding from the energies at the integrator's quadrature points (`track_ts`), with no extra path evaluations.
- `Popcornn.get_discrete_path()` and `Popcornn.get_ts()` return the optimized path and the transition state.
- Path integrands, selected by name in `path_integrand_names` with optional `path_integrand_scales` and `path_integrand_kwargs`: `geodesic`, `pvre`, `pvre_mag`, `pvre_squared`, `pvre_huber`, `pvre_pseudo_huber`, `vre`, `vre_error`, `E`, `E_mean`, `F_mag`.
- Documentation pages for the mkdocs site (`docs/`): getting started, concepts, configuration, convergence, loss functions, memory and out-of-memory errors.
- Examples `muller_brown.yaml`, `lj13.yaml`, `gg3.yaml` (UMA) and `rost50.yaml` (UMA), with a sample `gg3` path and transition state.
- `popcornn.tools.traceplot` for plotting per-iteration traces.

### Changed

- **Breaking:** `Popcornn.optimize_path()` no longer returns the path and transition state, and no longer takes `output_ase_atoms`; call `get_discrete_path()` and `get_ts()` instead.
- **Breaking:** the MLP path takes `width` (hidden-layer width, default 128) instead of `n_embed`.
- **Breaking:** `repel` and `lennard_jones` default to no cutoff (`cutoff=None`, was 3.0), and their radius graph uses the minimum-image convention for periodic cells.
- `UMAPotential` runs on the GPU given by `device`, including an index such as `cuda:1`.
- Dependencies: requires `padaquad >= 1.3.0`; `torchpathdiffeq` and `tqdm` are no longer required.

### Removed

- `ODEintegrator`, `Metrics` (`popcornn/tools/metrics.py`) and the torchpathdiffeq solver options (`computation`, `sample_type`).
- The `energy_weight` and `growing_string` loss types; the loss is always the path integral.
- The `rxn0003` example.

## [0.1.0] - 2025-09-05

- First release on PyPI. No changelog entry was written for this release.

## [0.0.2]

### Added

- Added `.pre-commit-config.yaml`

### Changed

- Use `ruff` for formatting

## [0.0.1]

### Added

- The initial release!
