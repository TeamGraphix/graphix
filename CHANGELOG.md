# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- #587:
  - Added ancilla qubits to `Circuit` API (new attributes `ancillas` and `ancilla_state`).
  - Added conditional instructions (`CONDINSTR`). Added simulation, transpilation and qasm-conversion capabilities.
  - Added `Pattern.to_circuit` method to convert a `Pattern` into a `Circuit` with ancillas and classical control.

- #474, #564: Added `FocusedPauliFlow` and `FocusedGFlow` classes to encapsulate operations specific to focused flows. Flow-finding algorithms return focused flows by construction. Having dedicated classes removes the need to dynamically recheck that a flow is focused during circuit extraction.

- #644:
  - Added measurements without discard: `Circuit.m(target, axis, discard=False)` (and the new attribute `discard` of `Instruction.M`) measures a qubit and leaves it active, in the eigenstate corresponding to the outcome. The new method `Circuit.transpile_discard` returns an equivalent circuit where these measurements are rewritten into measurements with discard followed by the preparation of a fresh ancilla, and where SWAP gates restore the order of the output qubits; `Circuit.transpile` applies it automatically.
  - The new method `Circuit.reorder_active_qubits_with_swaps` appends the SWAP gates that permute the active qubits.

### Fixed

- Fixed incorrect Clifford signs during circuit extraction for input vertices measured in negative Pauli X or Y bases.

- #598, #608:
  - The order of the attributes of the controlled instructions has been changed to put the control qubits first, to ensure consistency between all controlled instructions, with the matrix description of the gates, and with the `Circuit` methods that add instructions to the circuit.
  - `CZ` is now a `ControlledSingleTargetInstruction` and takes a `control` and a `target` instead of a pair of `targets`.
  - Allow pairs of qubits and nodes to be passed as tuples or separate arguments. This applies to:
    - `Circuit` methods: `swap`, `cswap`, `ccx`.
    - `Instruction` constructors: `SWAP`, `CSWAP`, `CCX`.
    - `E` command in patterns.
  - The pretty-printing (`repr`) of instructions and commands is updated to use notation without parentheses: `repr(E((0, 1))) == "E(0, 1)"`.

- #624: CH gate is now supported (its support was missing as it is a standard OpenQASM gate).

- #636, #639: `ApplyNoise` now derives from `BaseCommand`, like other commands. In particular, it implements `reindex`.
  Noise classes (`DepolarisingNoise`, `TwoQubitDepolarisingNoise`, `AmplitudeDampingNoise`, `TwoQubitAmplitudeDampingNoise`) are now immutable (frozen dataclasses) with an eval-friendly `repr`: `repr(DepolarisingNoise(0.1)) == "DepolarisingNoise(0.1)"`. `graphix.utils.check_probability` validates probabilities.

- #637, #643: Decompositions no longer drop global phases, which made controlled gates produced by `insert_control` wrong. `instruction_to_jcz` now keeps the global phase of `S`, `SDG`, `T`, `TDG`, `SX`, `SXDG`, `X`, `Y` and `Z`, and `decompose_ccx` now uses `T`, `TDG` and `S` gates as in Nielsen & Chuang instead of `RZ` rotations.

- #640, #644: `transpile_swaps` no longer breaks conditional instructions whose domain refers to a qubit measured after a `SWAP`, since domains now refer to classical bits, which do not depend on qubit indices. The OpenQASM 3 exporter now terminates measurement statements with a semicolon.

- #638: `Circuit.transpile_condinstr` now supports nested conditional instructions: the innermost instructions are applied if the parity of each enclosing domain is `1`, even if the domains overlap. The parity of a domain is now accumulated into a single qubit of the domain instead of along a chain of CNOT gates, so that only this qubit is modified, and nested domains containing it are rewritten accordingly. This logic is implemented in the new auxiliary function `graphix.transpiler.transpile_condinstr`.

- #645: Fix negative sign in circuit extraction strings

- Fixed Kraus coefficients and probability validation in `pauli_channel`.

### Changed

- #587:
  - Factorized instruction-validity checks in method `Circuit.add` via an instruction visitor.
  - Instruction methods of the `Circuit` class now return `self` allowing method chaining.

- #626, #635: The `domain` argument of the `X` and `Z` commands is now mandatory. Previously, it defaulted to the empty set, so that `X(1)` silently had no effect; write `X(1, set())` to state this explicitly.

- #644: The domains of conditional instructions (`CONDINSTR`) now refer to classical bits instead of measured qubits: the bit `i` is the outcome of the `i`-th measurement of the circuit (see the new property `Circuit.measurement_count`). Accordingly, `simulate_instructions` no longer takes a `results` argument, and the function `instruction_to_qasm3` is replaced by the method `ToQASM3.instruction_to_qasm3`, where `ToQASM3` keeps track of the classical bit written by the next measurement.

## [0.4.1] - 2026-10-13

### Added

- #592: Add all standard OpenQASM gates

- #493, #607: New base class `Simulable`, implemented by `Pattern`, `StandardizedPattern`, `OpenGraph`, `PauliFlow`, and `XZCorrections`. The `simulate` method runs the simulation on a pattern derived from the object, applying usual optimization passes by default. Optimizations can be disabled by passing `optimized=False`.

- #614:
  - Support for Python 3.15
  - Drop support for Python 3.10 (end-of-life: 2026-10-01)

### Fixed

- #591: `FixedBranchSelector` now passes its RNG parameter to its `default` branch selector.

- #595: `RZZ` gates are no longer incorrectly exported as `crz`; transpilation to `CNOT`-`RZ`-`CNOT` is provided.

- #596, #597: Pattern's `n_node` property updated after Pauli removal.

## Changed

- #601: New documentation / tutorial

## [0.4] - 2026-08-18

### Added

- #476: Introduced new methods `OpenGraph.extract_circuit`, `CliffordMap.to_tableau` and new function `graphix.circ_ext.compilation.cm_berg_pass`. Circuit extraction can be done natively in Graphix.

- #484: J & CZ transpilation.
  - Replaced `Circuit.transpile()` with a new approach based decomposing circuits into J & CZ gates.
  - Added `Circuit.transpile_to_causal_flow()` to produce `CausalFlow` using the same decomposition.
  - Added `instruction.J` class.
  - Added `Circuit.transpile_j_to_rzh()` method to prepare circuits with J gates for export to OpenQASM.
  - Added `transpile` argument to `qasm3_exporter.circuit_to_qasm3` and `qasm3_exporter.circuit_to_qasm3_lines`, which defaults to true and applies `Circuit.transpile_j_to_rzh` and `Circuit.transpile_measurements_to_z_axis` methods.
  - The transpiler now returns `TranspiledPattern` or `TranspiledFlow`, instead of `TranspileResult`.

- #490: Introduced new `Instruction` and `Command` namespace classes for instruction and command instantiation.

- #505:
  - Added new methods `XZCorrections.to_causal_flow` and `XZCorrections.to_gflow` which subsume  `StandardizedPattern.extract_causal_flow` and `StandardizedPattern.extract_gflow`.
  - Added new methods `XZCorrections.to_bloch` and `XZCorrections.downcast_bloch`.

- #507: Introduced new methods `PauliString.__str__`, `PauliString.from_str`, `PauliString.to_tableau`, and `PauliString.from_tableau`.

- #510
  - Added new attribute `OpenGraph.output_cliffords`
  - Added `clifford` abstract method to `AbstractMeasurement`. Implemented it for `Plane` and `Axis`.

- #515:
  - `Pattern.remove_local_clifford_commands` transpiles MBQC+LC patterns into pure MBQC patterns.
  - `Clifford.to_opengraph` returns an open graph without local Cliffords that implements the given single-qubit Clifford gate.

- #515, #519:
  - `Pattern.reindex` returns a pattern whose nodes have been re-indexed either by a supplied mapping or, by default, consecutively starting at 0.
  - `Pattern.node_mapping` returns a mapping that can be passed to `Pattern.reindex`, with flexibility for specifying how nodes are mapped.

- #524: Added `Statevec.draw` and `DensityMatrix.draw` methods (and the underlying `statevec_to_str` and `density_matrix_to_str` functions) for pretty-printing states and density matrices in ASCII, Unicode, and LaTeX.

- #526: Added new method `XZCorrections.to_pauli_flow`, which reconstructs a Pauli flow directly from XZ-corrections by solving the per-node correction sets over GF(2). Added `FlowGenericErrorReason.NoPauliFlow`, raised when the XZ-corrections admit no compatible Pauli flow.

- #497, #540: Added an amplitude damping noise model. Introduces `amplitude_damping_channel` / `two_qubit_amplitude_damping_channel`, the `AmplitudeDampingNoise` / `TwoQubitAmplitudeDampingNoise` noise elements, and `AmplitudeDampingNoiseModel`.

- #556, #563: Added a context variable `default_output_format` to unify the default output format for displaying `PauliFlow`, `XZCorrections`, `Pattern`, and `StateVec`.

- #568:
  - Added the following methods to `Pattern`. By default, they modify the pattern in place, with an optional `copy` parameter. If `copy=True`, a modified copy is returned instead.
    - `apply`, an in-place variant of `map`,
    - `blochify`, an in-place variant of `to_bloch`.
  - All classes that have `subs` and `xreplace` methods (`Pattern`, `Circuit`, `OpenGraph`, `Measurement`, `PauliFlow`, `XZCorrections`, `DensityMatrix`) now derive from the `Parameterizable` class, which exposes the method `with_parameter` and `with_parameters`, with `subs` and `xreplace` as their respective aliases.
  - `Pattern` and `Circuit` now derive from the `InplaceParameterizable` subclass, which additionally provides the following methods:
    - `replace_parameter`, an in-place variant of `with_parameter` (or `subs`),
    - `replace_parameters`, an in-place variant of `with_parameters` (or `xreplace`).

- #585: Added `rand_outcome`.

### Fixed

- #454, #481: Ensure `Pattern.minimize_space` only reduces max-space and does not increase it.

- #482, #483: Ensure that `to_space_optimal_pattern` reorders output nodes

- #510
  - `Pattern.extract_opengraph` returns the same open graph before and after standardization.
  - The round trip `Pattern` -> `OpenGraph` -> `Flow` -> `XZCorrections` -> `Pattern` is guaranteed for deterministic patterns in the LC fragment.

- #549: Fixed #531.
  - Empty outputs layer removed from flow's partial order.
  - Flow well-formedness check does not trigger false negative for flows on open graphs without outputs.

- #554, #560: Legends accompanying open graph visualizations only include elements present in the graph.

- #562: Fixed #553. Handle visualization of empty graphs.

- #561: Fixed #555. Method `Pattern.draw` computes Pauli flow from pattern.

- #569: Keyword arguments for `simulate_pattern` are now type-checked.

- #576: Clifford gates are now properly printed, and their QASM3 decompositions are now optimal.

- #583, #585: Compatibility with numpy 2.5.

- #586: Fixed #584 Swap transpilation of measured qubits.

### Changed

- #452: Use `uv` for dependency management

- #476
  - Added new field `dim` to `PauliString` to represent the dimension of the Hilbert space.
  - Define `PauliString` on qubit indices and remove all `remap` methods.
  - Represent `x_map` and `z_map` attributes of `CliffordMap` as sequences of `PauliString` instead of mappings.
  - Rename `PauliFlow.pauli_strings` property as `PauliFlow.extraction_pauli_strings`.

- #479:
  - Added new methods `OpenGraph.draw`, `PauliFlow.draw` and `XZCorrections.draw`.
  - Method `Pattern.draw_graph` subsumed by two different methods: `Pattern.draw_flow` and `Pattern.draw_xzcorrections`.

- #454, #481: New space minimization API that allows users to select or define custom heuristics.

- #484: The dense back‑ends now perform the finalisation step by reordering the output qubits with a new `permute` method, replacing the old `sort_qubits`.

- #490: Exposed more common classes and methods to top level `__init__.py`.
  - Renamed `Instruction`, `InstructionWithoutRZZ` and `Command` to `InstructionType`, `InstructionTypeWithoutRZZ` and `CommandType` respectively.
  - Moved `InstructionType`, `InstructionTypeWithoutRZZ`, `CommandType`, `Correction` and `CommandOrNoise` to `TYPE_CHECKING` blocks.
  - Renamed `DrawAnnotations` to `DrawPatternAnnotations`.

- #168, #498: `Pattern.remove_pauli_measurements` replaces `Pattern.perform_pauli_measurements`.  The new algorithm removes all non-input Pauli nodes from patterns that have a flow and returns a pattern that is equivalent for every input state.
  - Field `Pattern.results` and function `incorporate_pauli_results` removed.

- #507: Static method `PauliString.from_measured_node` is subsumed by the function `extraction_ps_from_corrected_node`.

- #510:
  - `Pattern.extract_opengraph` standardizes the pattern first.
  - `XZCorrections.to_pattern` applies Cliffords in `OpenGraph.output_cliffords` at the end of the pattern.
  - `OpenGraph.isclose` and `OpenGraph.is_equal_structurally` check equality of  `OpenGraph.output_cliffords`.
  - `OpenGraph.compose` merges Clifford decorations with measurements or other Clifford decorations on outputs if required.
  - `.draw` methods allow to show Clifford commands in the outputs.
  - `PauliFlow.extract_circuit` raises `NotImplementedError` if the open graph has Clifford decorations.

- #468, #511: The `pyzx` module has been moved to a separate plugin: https://github.com/thierry-martinez/graphix-pyzx/
  Consequently, the `pyproject.toml` no longer defines an `extra` dependency group for the `pyzx` package.

- #512: Method `Circuit.simulate` (formerly `Circuit.simulate_statevector`, see #567)  accepts a `backend: DenseStateBackend[_DenseStateT] | Literal["statevector", "densitymatrix"]` parameter.

- #567:
  - Method `Circuit.simulate_statevector` has been renamed `Circuit.simulate`.
  - Method `Pattern.simulate_pattern` has been renamed `Pattern.simulate`.

  - Field `SimulateResult.statevec` has been renamed `SimulateResult.state`.

- #557: Homogeneize namespace. See commit text or COMPATIBILITY.md for a detailed renaming list. Fixed the following convention:
  - `.to_<object>` for transformations that can only return `object` or raise an exception. Equivalently, we use `.from_<object>` for constructors.
  - `.to_<object>_or_none` for transformations that can return `object` or `None`. Equivalently, we use `.from_<object>_or_none` for constructors.
  - accessor methods use nouns instead of verb + noun. Example: `Pattern.max_degree` instead of `Pattern.compute_max_degree`.

- #518: Numba-jit statevector backend.
  - Changed statevector representation from a tensor to a flat array.
  - Added `.with_capacity` method to `StatevectorBackend` to preallocate a given space in memory.
  - Added module constant `NUM_QUBIT_PARALLEL` to determine at which qubit count jit-compiled functions are parallelized.
  - Dropped support for symbolic simulation and removed `Statevector.xreplace` and `Statevector.subs` methods.
  - Added method `DenseState.project_qubit` which defaults to calling `evolve_single` and `remove_qubit`. Added specialized code for this method in `Statevector` class.
  - Unified `test_statevec.py` and `test_statevec_backend.py` into a single file.
  
- #568: Method `Pattern.infer_pauli_measurements` and function `transpile_swaps` now operate in place by default, with an optional `copy` parameter. If `copy=True`, a modified copy is returned instead.

- #571: Removed method `Pattern.graph`

## [0.3.5] - 2026-03-26

### Added

- #386, #433: Added `Statevec.fidelity` and `Statevec.isclose` methods for pure-state fidelity computation and equality check up to global phase.

- #447: `Pattern.perform_pauli_pushing` which calls `StandardizedPattern.perform_pauli_pushing`.

- #450: `transpile_swaps` eliminates all the `SWAP` instructions from a circuit.

- #450: `Circuit.visit` and `BaseInstruction.visit` performs simple replacements on circuits and instructions, given an `InstructionVisitor`.

- #457: Added `Statevec.to_dict` and `Statevec.to_prob_dict` methods to convert a statevector to dictionary form as suggested in #100.

- #461: A warning is raised when the `rng` parameter is not set, as the default random generator will be used and results may not be reproducible.

- #445: Circuit extraction.
  - Added `PauliFlow.is_focused` to verify if a Pauli flow is focused and `PauliFlow.pauli_strings` associating a Pauli string to the every corrected node.
  - Added `PauliFlow.extract_circuit`
  - Added new module `graphix.circ_ext.extraction` to extract circuits from Pauli flows with the following new classes:
        - `ExtractionResult`
        - `PauliString`
        - `PauliExponential`
        - `PauliExponentialDAG`
        - `CliffordMap`
  - Added new module `graphix.circ_ext.compilation` to perform the transformation `ExtractionResult` -> `Graphix circuit` with the following new functions:
        - `er_to_circuit`
        - `pexp_ladder_pass`

### Fixed

- #429
  - Modify `graphix.noise_models.noise_model.ApplyNoise` to handle conditionality based on a `domain` attribute (like `command.X` and `command.Z`).
  - Moved the conditional logic to `graphix.simulator` to remove code duplication in the backends.
  - Solves [#428](https://github.com/TeamGraphix/graphix/issues/428).

- #430: The type of state in `PatternSimulator` is now deduced from the back-end.

- #438: `ComplexUnit.try_from` now uses `cmath.isclose` for float comparison and has optional parameters `rel_tol` and `abs_tol`.

- #440, #441: `Statevec.nqubits` now returns the correct value.

- #455: Causal-flow finding algorithm (`graphix.flow._find_cflow.py`) does not raise `RecursionError` now.

- #458: The type for the `input_state` parameter in the simulator now allows `None` to indicate that the input qubits have already been specified in the backend.

- #465: Fix #464. Functions in `graphix._linalg.py` convert arrays to c-contiguous form before passing them to numba-jitted functions.

### Changed

- #181, #423: Structural separation of Pauli measurements
  - The class `Measurement` is now abstract and has two concrete subclasses: `PauliMeasurement` and `BlochMeasurement`.
  - `M` commands are now parameterized by an instance `Measurement` (instead of carrying a plane and an angle).
  - Conversions are explicit with `Measurement.to_bloch()` and `Measurement.infer_pauli_measurements()`. Pauli measurement inference uses `math.isclose` and has optional parameters `rel_tol` and `abs_tol`.

- #430: The whole code base is now type-checked with `mypy` and `pyright`, including examples.

- #460: Updated `Pattern` methods (`to_ascii`, `to_unicode`, `to_latex`) and `pattern_to_str` to allow `limit` to be `None`. Removed the deprecated `print_pattern` function.

## [0.3.4] - 2026-02-05

### Added

- #393
  - Introduced new method `graphix.optimization.StandardizedPattern.extract_partial_order_layer` which constructs a partial order layering from the dependency domains of M, X and Z commands.
  - Introduced new methods `graphix.optimization.StandardizedPattern.extract_causal_flow`, `graphix.optimization.StandardizedPattern.extract_gflow` which respectively attempt to extract a causal flow and a gflow from a standardized pattern.
  - Introduced new wrapper methods in the `Pattern` class: `graphix.pattern.Pattern.extract_partial_order_layers`, `graphix.pattern.Pattern.extract_causal_flow` and `graphix.pattern.Pattern.extract_gflow`.
  - Introduced new module `graphix.flow._partial_order` with the function :func:`compute_topological_generations`.

- #392: Added `graphix.pattern.Pattern.remove_input_nodes` method which removes the input nodes from the pattern and replaces them with N commands.

- #385
  - Introduced `graphix.flow.core.XZCorrections.check_well_formed` which verifies the correctness of an XZ-corrections instance and raises an exception if incorrect.
  - Added XZ-correction exceptions to module `graphix.flow.core.exceptions`.

- #378:
  - Introduced new method `graphix.flow.core.PauliFlow.check_well_formed`, `graphix.flow.core.GFlow.check_well_formed` and `graphix.flow.core.CausalFlow.check_well_formed` which verify the correctness of flow objects and raise exceptions when the flow is incorrect.
  - Introduced new method `graphix.flow.core.PauliFlow.is_well_formed` which verify the correctness of flow objects and returns a boolean when the flow is incorrect.
  - Introduced new module `graphix.flow.exceptions` grouping flow exceptions.
  - Introduced new methods `graphix.flow.core.PauliFlow.get_measurement_label` and `graphix.flow.core.GFlow.get_measurement_label` which return the measurement label of a given node following same criteria employed in the flow-finding algorithms.

- #379: Added a new instruction `CZ` which can be added as a circuit gate using `circuit.cz`.
  - Introduced new method `graphix.opengraph.OpenGraph.is_equal_structurally` which compares the underlying structure of two open graphs.
  - Added new method `isclose` to `graphix.fundamentals.AbstractMeasurement` which defaults to `==` comparison.

- #383: Simulators are now parameterized by `PrepareMethod` (which defaults to `DefaultPrepareMethod`) to customize how `N` commands are handled, and the class `BaseN` can be used as a base class for custom preparation commands.

- #394: The method `Circuit.transpile_measurements_to_z_axis` returns an equivalent circuit where all measurements are on the Z axis. This can be used to prepare a circuit for export to OpenQASM with `circuit_to_qasm3`.

- #402: Support for Python 3.14.

- #253, #406: Added classes `BaseCommand` and `BaseInstruction`.

- #407: Introduced new method `graphix.optimization.StandardizedPattern.extract_xzcorrections` and its wrapper `graphix.pattern.Pattern.extract_xzcorrections` which extract an `XZCorrections` instance from a pattern.

- #412: Added pretty-print methods (`to_ascii`, `to_latex` and `to_unicode`) for `PauliFlow` and `XZCorrections` classes. Implemented their `__str__` method as a call to `self.to_ascii`.

### Fixed

- #363, #392: `Pattern.remove_input_nodes` is required before the `Pattern.perform_pauli_measurements` method to ensure input nodes are removed and fixed in the |+> state.

- #379: Removed unnecessary `meas_index` from API for rotation instructions `RZ`, `RY` and `RX`.

- #347: Adapted existing method `graphix.opengraph.OpenGraph.isclose` to the new API introduced in #358.

- #349, #362: Patterns transpiled from circuits always have causal flow.

- #383: `Pattern.check_runnability` no longer fails on custom `BaseM` commands without domain information.

- #389, #391: `Pattern.extract_opengraph` raises an exception if pattern has `N` commands which do not represent a |+> state.

- #177, #404: Fixed pattern export to OpenQASM 3. Compatibility with Qiskit
  is ensured with normalization passed `incorporate_pauli_results` and
  `single_qubit_domains`.

- #231, #405: `IXYZ` is now defined as `Literal[I] | Axis`.

- #382, #409: Axis labels are shown when visualizing a pattern. Legend is placed outside the plot so that the graph remains visible.

- #407: Fixed an unreported bug in `OpenGraph.is_equal_structurally` which failed to compare open graphs differing on the output nodes only.

- #157, #417: `Pattern.minimize_space` uses `Pattern.extract_causal_flow()` and preserves runnability

- #441: Fixed `nqubits` property in `Statevec` objects.

### Changed

- #396: Removed generic `BackendState` from `graphix.sim` modules and methods in `graphix.pattern` and `graphix.simulator` modules.

- #374: Adapted existing method `graphix.opengraph.OpenGraph.isclose` to the new API introduced in #358.

- #375: Adapted existing method `graphix.opengraph.OpenGraph.compose` to the new API introduced in #358.

- #352, #394: Circuit measurements are now limited to axes X, Y, and Z.

- #233, #399: The angle convention is now consistent across the
  library: angles are represented as floats and expressed in units of
  π. In particular, angles that appear in parameters of circuit
  instructions are now expressed in units of π.

- #407:
  - Modified the constructor `XZCorrections.from_measured_nodes_mapping` so that it doesn't need to create an `nx.DiGraph` instance. This fixes an unreported bug in the method.
  - Removed modules `graphix.gflow` and `graphix.find_pflow`.

- #369, #414: `random_objects.py` and tests are now type-checked.

- #418: `Pattern.extract_measurement_commands` now returns a dictionary. Removed `Pattern.get_meas_plane` and `Pattern.get_angles`.

- #220, #418: `get_`/`set_`-prefixed functions are renamed with more meaningful names.

## [0.3.3] - 2025-10-23

### Added

- #343: Circuit exporter to OpenQASM3:
  `graphix.qasm3_exporter.circuit_to_qasm3`.

- #337: New module `graphix.find_pauliflow` with the $O(N^3)$
  Pauli-flow finding algorithm introduced in Mitosek and Backens, 2024
  (arXiv:2410.23439).

- #332: New class `StandardizedPattern` that contains the decomposed
  parts of a standardized pattern.

- #332: New method `Pattern.extract_nodes` to get the set of nodes in
  a pattern.

- #358: Refactor of flow tools - Part I
  - New module `graphix.flow.core` which introduces classes `PauliFlow`, `GFlow`, `CausalFlow` and `XZCorrections` allowing a finer analysis of MBQC flows. This module subsumes `graphix.generator` which has been removed and part of `graphix.gflow` which will be removed in the future.
  - New module `graphix.flow._find_cflow` with the existing causal-flow finding algorithm.
  - New module `graphix.flow._find_gpflow` with the existing g- and Pauli-flow finding algorithm introduced in #337.
  - New abstract types `graphix.fundamentals.AbstractMeasurement` and `graphix.fundamentals.AbstractPlanarMeasurement` which serve as an umbrella of the existing types `graphix.measurements.Measurement`, `graphix.fundamentals.Plane` and `graphix.fundamentals.Axis`.
  - New method `graphix.pattern.Pattern.extract_opengraph` which subsumes the static method `graphix.opengraph.OpenGraph.from_pattern`.
  - New methods of `graphix.opengraph.OpenGraph` which allow to extract a causal, g- or Pauli flow.

- #360, #361: `StandardizedPattern.to_space_optimal_pattern` generates
  a pattern that is space-optimal for a given measurement order.

- #193, #364: `Pattern.check_runnability` ensures that a pattern is runnable.

- #410: Added `.subs` and `.xreplace` methods to replace parametric angles by numerical values in `OpenGraph`, `PauliFlow` and `XZCorrections` instances.

### Fixed

- #339, #332: Standardization now considers that CZ ∘ CZ = I,
  consistently with respect to the simulators. `Pattern.get_graph`
  now considers the standardized graph (used for open graphs and
  Pauli presimulation).

- #332: `optimization.standardize` is now pure: M commands were
  formerly mutated in the original pattern.

- #173, #332: `Pattern.extract_measurement_commands` does not
  modify the pattern and returns unstandardized measurements.

- #354, #357: `RZZ` gates are now supported by the transpiler.

- #347: The `visualization.py` module has been partially refactored
  and is now well-typed. Pauli nodes are now systematically detected.

- #364: `Pattern.simulate_pattern`, `Pattern.shift_signals`,
  `Pattern.standardize`, `Pattern.perform_pauli_measurements`,
  `Pattern.minimize_space`, `Pattern.get_layers` check that the
  pattern is runnable beforehand.

- #364: `Pattern.compute_max_degree` and `Pattern.draw_graph` no longer
  fail on empty patterns.

### Changed

- #337: Dropped dependence on `sympy` and `galois`.

- #332: `Pattern.extract_graph` now returns a networkx graph.

- #220, #332: `Pattern.extract_graph`, `Pattern.extract_isolated_nodes`,
  and `Pattern.compute_max_degree` replace `Pattern.get_graph`,
  `Pattern.get_isolated_nodes`, and `Pattern.get_max_degree`.
  They now consider that CZ ∘ CZ = I.

- #220, #332: `Pattern.get_measurements_commands` is renamed into
  `Pattern.extract_measurement_commands`.

- #347: There is no longer `save` flag in `Pattern.draw_graph`: the
  figure is saved to a file as soon as `filename` is not `None` (i.e.,
  contains a `Path`). In this case, no window is opened to show the
  plot interactively (i.e., the plot is shown interactively in a
  window only if `filename` is `None`).

- #358: Refactor of flow tools - Part I
  - API for the `graphix.opengraph.OpenGraph` class:
    - `OpenGraphs` are parametrically typed so that they can be defined on planes and axes mappings in addition to measurements mappings.
    - Attribute names are now `graph`, `input_nodes`, `output_nodes` and `measurements`.

- #361: `StandardizedPattern` is now an immutable dataclass. The class method `StandardizedPattern.from_pattern` instantiates a `StandardizedPattern` from `Pattern`.

- #364: `StandardizedPattern.perform_pauli_pushing` replaces `Pattern.move_pauli_measurements_to_the_front`.

- #371: Drop support for Python 3.9

## [0.3.2] - 2025-08-12

### Added

- #271: New noise-model API via transpilation: noise-models can now
  add or change the commands in the pattern. The API now includes a
  depolarising noise model and a noise model composer.

- #277: Methods for pretty-printing `Pattern`: `to_ascii`, `to_unicode`,
  `to_latex`.

- #300: Branch selection in simulation: in addition to
  `RandomBranchSelector` which corresponds to the strategy that was
  already implemented, the user can use `FixedBranchSelector`,
  `ConstBranchSelector`, or define a custom branch selection by
  deriving the abstract class `BranchSelector`.

- #310: Method for `OpenGraph`: `compose`

- #312: The separation between `TensorNetworkBackend` and backends
  that operate on a full-state representation, such as
  `StatevecBackend` and `DensityMatrixBackend`, is now clearer with
  the introduction of the abstract classes `DenseStateBackend` and
  `DenseState`, which derive from `Backend` and `BackendState`,
  respectively. `StatevecBackend` and `DensityMatrixBackend` inherit
  from `DenseStateBackend`, while `Statevec` and `DensityMatrix`
  inherit from `DenseState`. Note that the class hierarchy of
  `BackendState` mirrors that of `Backend`.

- #320: Method for `Pattern`: `compose`

- #322: Added a new `optimization` module containing:

  - a functional version of `standardize` that returns a standardized
    pattern as a new object;

  - a function `incorporate_pauli_results` that returns an equivalent
    pattern in which the `results` are incorporated into measurement
    and correction domains.
    The resulting pattern is suitable for flow analysis. In
    particular, if a pattern has a flow, it is preserved by
    `perform_pauli_measurements` after applying `standardize` and
    `incorporate_pauli_results`.

### Fixed

- #235, #252, #273: The open graph representation is now compatible
  with pyzx 0.9, and conventions have been fixed to ensure that the
  semantics is preserved between circuits, ZX graphs, open graphs and
  patterns.

- #277: The result of `repr()` for `Pattern`, `Circuit`, `Command`,
  `Instruction`, `Plane`, `Axis` and `Sign` is now a valid Python
  expression and is more readable.

- #302, #308, #312: `Pattern`, `Circuit`, `PatternSimulator`, and
  backends are now type-checked.

- #314, #322: The method `Pattern.standardize()` now correctly returns
  an equivalent pattern even in the presence of C commands, or raises
  an error if no standardized form exists.

### Changed

- #261: Moved all device interface functionalities to an external
  library and removed their implementation from this library.

- #277: The method `Pattern.print_pattern` is now deprecated.

- #300: `pr_calc` parameter is removed in back-end initializers.
  The user can specify `pr_calc` in the constructor of
  `RandomBranchSelector` instead.

- #300: `rng` is no longer stored in the backends; it is now passed as
  an optional argument to each simulation method.

- #312: Backend's `State` has been renamed to `BackendState` to avoid
  a name conflict with the `State` class defined in `graphix.states`,
  which represents the state of a single qubit.

- #312: `Backend[StateT_co]` and `DenseStateBackend[DenseStateT_co]`
  are now parameterized by covariant type variables, allowing
  subclasses to narrow the type of the state field to match their
  specific state representation. Covariance is sound in this context
  because the classes are frozen, and it ensures that
  `Backend[BackendState]` is a supertype of all backend classes.

- #314, #322: The method `Pattern.standardize()` now places C commands
  after X and Z commands, making the resulting patterns suitable for
  flow analysis.
  The `flow_from_pattern` functions now fail if the input pattern is
  not strictly standardized (as checked by
  `Pattern.is_standard(strict=True)`, which requires C commands to be
  last).
  Note: the method `perform_pauli_measurements` still places C
  commands before X and Z commands.

## [0.3.1] - 2025-04-21

### Added

- Parameterized circuits and patterns: angles in instructions and
  measures can be expressions with parameters created with
  `parameter.Placeholder` class. Parameterized circuits can be
  transpiled and parameterized patterns can be optimized
  (standardization, minimization, signal shifting and Pauli
  preprocessing) before being instantiated with the method `subs`. An
  additional package,
  [graphix-symbolic](https://github.com/TeamGraphix/graphix-symbolic),
  provides parameters that suppor symbolic simulation, and the
  resulting (symbolic) state vector or density matrix can be
  instantiated with the method `subs` (probabilities cannot be
  computed symbolically, so `pr_calc=False` should be passed to
  simulators for symbolic computation, and an arbitrary path will be
  computed).

### Fixed

- #254: Fix examples in `opengraph` and `pyzx` modules
- #264: Fixed type warnings

### Changed

- #262: Simplify `graphsim` and deprecated `rustworkx` support for simplicity.

## [0.3.0] - 2025-02-04

### Changed

- Now variables, functions, and classes are named based on PEP8.
- `KrausChannel` class now uses `KrausData` class (originally `dict`) to store Kraus operators.
- Deprecated support for Python 3.8.
- Major refactoring of the codebase, especially in the `pattern` and `transpiler` modules.
  - Removed `opt` option for `Circuit.transpile` method.
  - Removed `pattern.LocalPattern` class and associted `local` options in `Pattern.standardize` and `Pattern.shift_signals` methods.
- Simulator back-ends have an additional optional argument `rng`,
  to specify the random generator to use during the simulation.

## [0.2.16] - 2024-08-26

This version introduces several important interface changes, aimed at secure expression and improved code maintainability.

### Added

- Added classes for a standardized definition of pattern commands and circuit instructions (`graphix.commands`, `graphix.instructions`). This is for data validation, readability and maintainability purposes. Preiously, the commands and instructions were represented as raw data inside lists, which are prone to errors and not readable.
- The following changes were made (#155):
  - Added `class Command` and all its child classes that represent all the pattern commands.
  - Added `class Instruction` for the gate network expression in quantum circuit model. Every instruction can be instanciated using this class by passing its name as defined in the Enum `InstructionName`.
- `class graphix.OpenGraph` to transpile between graphix patterns and pyzx graphs.
- `class graphix.pauli.PauliMeasurement` as a new Pauli measurement checks (used in `pattern.perform_pauli_measurements`).

### Fixed

### Changed

- Entire package was updated to follow the new data classes, e.g. `pattern.add(["M", 0, "XY", 0, [], []])` -> `pattern.add(M(node=0))`.
- Measure commands do no longer carry vertex operators (`vop`): Clifford gates can still be applied to measures with the method `M.clifford`, which returns a new measure commands where plane, angle and domains has been updated.
- X- and Z-domains for measures and domain for correction commands are now set of nodes (instead of lists).
- Migrated style checks to `ruff`, and corresponding CI is set up.
- Codecov is now set up for coverage report on each PR and CI is set up.

## [0.2.15] - 2024-06-21

### Added

- python 3.12 support
- Arbitrary states now allowed for initializing input nodes in state vector
  and density matrix backends. use `input_state` optional argument in `Statevector` and `DensityMatrix` backends.
- Simple planar state class `graphix.states.PlanarState` for states on one of the three planes (XY, XZ, YZ).

### Fixed

### Changed

- Basic states such as |0>, |+> states are now defined in `states.BasicStates` and no longer
  in `ops.States`.

## [0.2.14] - 2024-05-11

### Added

- Transpiled circuits can now have "measure" gates, introduced with
  the `circ.m(qubit, plane, angle)` method. The measured qubit cannot
  be used in any subsequent gate.
- Added `gflow.find_pauliflow`, `gflow.verify_pauliflow` and `pauliflow_from_pattern` methods (#117)
- Pauli-flow finding algorithm (#117)
- workflow for isort, codecov (#148, #147)

### Fixed

- Fix output node order sorting bug in Pauli preprocessing `measure_pauli` (#145)

### Changed

- The transpiler now returns a `TranspileResult` dataclass: the
  pattern is available in the `pattern` field, and the field
  `classical_outputs` contains the index where the classical measures
  can be found in the `results` array of the simulator.
- The circuit simulator now returns a `SimulateResult` dataclass: the
  state vector is available in the `statevec` field, and the field
  `classical_measures` contains the results of the measure gates.
- Patterns are now allowed to measure all their nodes, and have an
  empty output set.
- Completely migrated to pytest, no `unittest` usage remains (#134)

## [0.2.12, 0.2.13] - pypi build failed, not available in `pip`

- 0.2.12 yanked on `pypi`

## [0.2.11] - 2024-03-16

### Added

- Added flow and gflow verifiers ([#99](https://github.com/TeamGraphix/graphix/issues/99)).
- Added `gflow.flow_from_pattern` method.
- Added noisy MBQC simulation backend.
  - `sim.density_matrix` module added for density matrix simulation backend, which is incorporated into the `simulator.PatternSimulator` interface.
  - `noise_models` module, containing abstractclass `NoiseModel` and a simplified model (no noise) `NoiseLessNoiseModel`, to define operaion-specfic channels (e.g. 'N' and 'E' commands have separate noise models expressed by Kraus channels).
  - `channels` module, defining `KrausChannel` class.
  - `random_objects` and `linalg_validations` module for math support: random state, random unitary, random maps, matrix validations for channel definition.

### Fixed

- Fixed bug in index permutation within `linalg.MatGF2` and `gflow.find_gflow`.
- Fixed `gflow.gflow_from_pattern` method.

### Changed

- Renamed methods; `gflow.flow` and `gflow.gflow` are now `gflow.find_flow` and `gflow.find_gflow`, respectively.
- `Pattern.seq` is renamed into a private field `Pattern.__seq` and
  `Pattern.Nnode` is now a read-only property. `Pattern` constructor
  now only takes an optional list of `input_nodes`, and can only be
  updated via `add` and `extend`. `Pattern` are now iterable and `len`
  is now defined for patterns: we should write `for command in pattern:`
  instead of `for command in pattern.seq:` and `len(pattern)` instead
  of `len(pattern.seq)`. `N` commands are no longer added by `Pattern`
  constructor and should be added explicitly after the instantiation.
- Changed the behavior of visualization in the `GraphVisualizer` class.
  Prepared a `visualize` method that visualizes based on the graph only,
  and a `visualize_from_pattern` that visualizes based on the pattern.
  Both search for gflow or flow, and if found, plot them. If not found,
  in the case of from the graph, only the graph is drawn, and in the case
  of from the pattern, both the graph and all correction sets are drawn.
- Removed `paddle` from benchmarks following github dependabot alert.
- `PatternSimulator` takes optional argument noise_model during init, to specify noise model for `densitymatrix` simualtion.

## [0.2.10] - 2024-01-03

### Added

- Added `rustworkx` as a backend for the graph state simulator
  - Only `networkx` backend was available for pattern optimization.
    By setting the `use_rustworkx` option to True while using `Pattern.perform_pauli_measurements()`,
    graphix will run pattern optimization using `rustworkx` (#98)
- Added `.ccx` and `.swap` methods to `graphix.Circuit`.

### Fixed

- Fixed gflow-based graph visualization (#107)

## [0.2.9] - 2023-11-29

### Added

- internal updates of gflow and linear algebra functionalities:
  - A new option `mode` in `gflow.gflow`, specifying whether to obtain all possible maximally delayed gflow or not (#80)
  - New `MatGF2` class that computes elementary operations and Gauss-Jordan elimination on GF2 field, for faster gflow-finding (#80)

### Changed

- Removed `z3-solver` and added `galois` and `sympy` in `requirements.txt` (#80)

### Removed

- Removed `timeout` optional arguments from `gflow.flow` and `gflow.gflow`.

### Fixed

- Bugfix conditional branch in `gflow.gflowaux` (#80)

## [0.2.8] - 2023-11-05

### Added

- Add support for python 3.11

## [0.2.7] - 2023-10-06

### Added

- Visualization tool of resource state for a pattern, with flow or gflow structures (#78)
- Visualize the resource state by calling `Pattern.draw_graph()`
- Tool to extract fusion network from the resource state of a pattern (#87).

### Changed

### Fixed

## [0.2.6] - 2023-09-29

### Added

- `input_nodes` attribute added to the pattern class (#88)
- `leave_input` optional argument to `Pattern.perform_pauli_measurements()` which leaves the input qubits unmeasured during the optimization.

### Changed

- bump networkx version to 3.\* (#82)

## [0.2.5] - 2023-08-17

### Added

- Fast alternative to partial trace (`Statevec.remove_qubit`) for a separable (post-measurement) qubit (#73)

### Changed

- `StatevectorBackend` now uses `Statevec.remove_qubit` after each measurement, instead of performing `ptrace` after multiple measurements, for better performance. This keeps the result exactly the same (#73)
- bump dependency versions for docs build (#77)

## [0.2.4] - 2023-07-06

### Added

- Interface to run patterns on the IBMQ devices. (see PR) (#44)

## [0.2.3] - 2023-06-25

### Changed

- Quantum classifier demo (#57) by @Gopal-Dahale

### Changed

- fixed a bug in a code snippet isn docs (#59), as pointed out by @zilkf92
- fixed issue building docs on readthedocs (#61)
- fixed bug in pauli preprocessing routine and graph state simulator (#63)
- Second output of `pattern.pauli_nodes` (`non_pauli_node` list) is now list of nodes, not list of lists (commands).

## [0.2.2] - 2023-05-25

### Added

- Fast pattern standardization and signal shfiting with `pattern.LocalPattern` class (#42), performance report at #43
- Defaulted local pattern method for `graphix.Pattern.standardize()` and `graphix.Pattern.shift_signals()`. Note the resulting pattern is equivalent to the output of original method.
- Automatic selection of appropriate tensor network graph state preparation strategy `graph_prep="auto"` argument for instantiation of `TensorNetworkBackend` (#50)

### Changed

- option `graph_prep="opt"` for `graph_prep` kwarg of `TensorNetworkBackend` (#50) will be deprecated, and will be replaced by `graph_prep="parallel"`, as we identified that `parallel` preparation is not always optimal.

## [0.2.1] - 2023-04-25

### Changed

- Move import path of `generate_from_pattern` from `graphix.gflow` to `grahpix.generator` (#40)
- Rename `Pattern.get_measurement_order` to `Pattern.get_measurement_commands` (#40)
- Modify `Pattern.get_meas_plane` method to work for Clifford-decorated nodes (#40)

### Fixed

- Fix QFT circuits in examples (#38)
- Fix the stability issue of `Pattern.minimize_space` method which sometimes failed to give theoretical minimum space for patterns with flow (#40)

## [0.2.0] - 2023-03-16

### Added

- Fast circuit translation for some types gates and circuits (see PR) (#16)
- Additional required modules: `quimb` and `autoray` for more performant TN backend (#32)

### Changed

- Restructured tensor-network simulator backend for more optimized contraction (#32)
- Modify TN simulator interface to `TensorNetwork` from `MPS` (#32)

### Fixed

- Treatment of isolated node in `perform_pauli_measurements()` method (#36)

## [0.1.2] - 2022-12-21

### Added

- added QAOA demo to documentation and improved readme

### Fixed

- Fix manual input pattern (#11)

## [0.1.1] - 2022-12-19

### Fixed

- nested array error in numpy 1.24 (deprecated from 1.23.\*) fixed and numpy version changed in requirements.txt (#7)
- circuit.standardize_and_transpile() error fixed (#9)

## [0.1.0] - 2022-12-15
