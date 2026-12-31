from __future__ import annotations

import itertools
from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from graphix import Instruction, instruction
from graphix.branch_selector import ConstBranchSelector, FixedBranchSelector
from graphix.fundamentals import ANGLE_PI, Axis, Plane, Sign
from graphix.instruction import I, InstructionKind, InstructionVisitor
from graphix.ops import Ops, controlled
from graphix.pauli import Pauli
from graphix.random_objects import rand_circuit, rand_gate, rand_state_vector
from graphix.sim.density_matrix import DensityMatrix
from graphix.sim.statevec import Statevector, StatevectorBackend
from graphix.simulator import DefaultMeasureMethod
from graphix.states import BasicStates, PlanarState
from graphix.transpiler import (
    Circuit,
    OutputIndex,
    OutputKind,
    decompose_ccx,
    decompose_cu,
    decompose_p,
    decompose_rx,
    decompose_rz,
    decompose_y,
    insert_control,
    instruction_to_jcz,
    instructions_to_jcz,
    transpile_swaps,
)
from tests.test_branch_selector import CheckedBranchSelector
from tests.test_instruction import INSTRUCTION_TEST_CASES, VisitAngle

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from typing import Literal

    import numpy.typing as npt

    from graphix.instruction import InstructionType, InstructionTypeWithoutM
    from graphix.measurements import Outcome
    from graphix.states import State
    from tests.test_instruction import InstructionTestCase

    _DenseStateBackendLiteral = Literal["statevector", "densitymatrix"]


class TestTranspilerUnitGates:
    @pytest.mark.parametrize("with_ancillas", [False, True])
    @pytest.mark.parametrize("test_case", INSTRUCTION_TEST_CASES)
    def test_instruction_flow(self, fx_rng: Generator, test_case: InstructionTestCase, with_ancillas: bool) -> None:
        instr = [test_case.instruction(fx_rng)]
        circuit = Circuit(1, instr=instr, ancillas=2) if with_ancillas else Circuit(3, instr=instr)
        pattern = circuit.transpile().pattern
        circuit.transpile_to_causalflow().flow.check_well_formed()
        flow = pattern.to_bloch().to_causalflow()
        flow.check_well_formed()

    @pytest.mark.parametrize("with_ancillas", [False, True])
    @pytest.mark.parametrize("jumps", range(1, 11))
    @pytest.mark.parametrize("test_case", INSTRUCTION_TEST_CASES)
    def test_instructions(self, fx_bg: PCG64, jumps: int, test_case: InstructionTestCase, with_ancillas: bool) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        instr = [test_case.instruction(rng)]
        circuit = Circuit(1, instr=instr, ancillas=2) if with_ancillas else Circuit(3, instr=instr)
        pattern = circuit.transpile().pattern
        input_state = rand_state_vector(1, rng=rng) if with_ancillas else rand_state_vector(3, rng=rng)
        state = circuit.simulate(input_state=input_state).state
        state_mbqc = pattern.simulate(input_state=input_state, rng=rng, optimized=False)
        assert state_mbqc.isclose(state)

    @pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
    @pytest.mark.parametrize("outcome", [0, 1])
    def test_condinstr_rnd(self, fx_rng: Generator, axis: Axis, outcome: Outcome) -> None:

        rnd_c1 = rand_circuit(3, 3, fx_rng)
        rnd_c2 = rand_circuit(3, 3, fx_rng)

        instr_1 = tuple(_without_m(rnd_c1.instruction))
        instr_2 = tuple(_without_m(rnd_c2.instruction))

        instr: list[InstructionType] = [
            Instruction.M(3, axis),
            Instruction.CONDINSTR({0}, instr_1),
            Instruction.M(4, axis),
            Instruction.CONDINSTR({0, 1}, instr_2),
        ]

        circuit_ref = Circuit(5, instr)
        pattern_test = circuit_ref.transpile().pattern

        input_state = rand_state_vector(5, rng=fx_rng)
        branch_selector = ConstBranchSelector(outcome)
        state_ref = circuit_ref.simulate(
            rng=fx_rng,
            input_state=input_state,
            branch_selector=branch_selector,
        ).state
        state_test = pattern_test.simulate(
            rng=fx_rng, input_state=input_state, branch_selector=branch_selector, optimized=False
        )

        assert state_ref.isclose(state_test)

    @pytest.mark.parametrize(
        "ancilla_state",
        [
            BasicStates.PLUS,
            BasicStates.MINUS,
            BasicStates.ZERO,
            BasicStates.ONE,
            BasicStates.PLUS_I,
            BasicStates.MINUS_I,
        ],
    )
    @pytest.mark.parametrize("test_case", INSTRUCTION_TEST_CASES)
    def test_instruction_ancilla_state(
        self, fx_rng: Generator, test_case: InstructionTestCase, ancilla_state: State
    ) -> None:
        instr = [test_case.instruction(fx_rng)]
        circuit = Circuit(1, instr=instr, ancillas=2, ancilla_state=ancilla_state)

        circuit.transpile_to_causalflow().flow.check_well_formed()

        pattern = circuit.transpile().pattern
        input_state = rand_state_vector(1, rng=fx_rng)
        state = circuit.simulate(input_state=input_state).state
        state_mbqc = pattern.simulate(input_state=input_state, rng=fx_rng, optimized=False)
        assert state_mbqc.isclose(state)

    def test_transpiled(self, fx_rng: Generator) -> None:
        nqubits = 2
        depth = 1
        pairs = [(i, np.mod(i + 1, nqubits)) for i in range(nqubits)]
        circuit = rand_gate(nqubits, depth, pairs, fx_rng, use_rzz=True)
        pattern = circuit.transpile().pattern
        state = circuit.simulate(rng=fx_rng).state
        state_mbqc = pattern.simulate(rng=fx_rng)
        assert state_mbqc.isclose(state)

    @pytest.mark.parametrize("with_ancillas", [False, True])
    @pytest.mark.parametrize("backend", ["statevector", "densitymatrix"])
    @pytest.mark.parametrize("jumps", range(1, 11))
    @pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
    @pytest.mark.parametrize("outcome", [0, 1])
    @pytest.mark.filterwarnings("ignore:Simulating using densitymatrix backend with no noise.")
    def test_measure(
        self,
        fx_bg: PCG64,
        jumps: int,
        axis: Axis,
        outcome: Outcome,
        backend: _DenseStateBackendLiteral,
        with_ancillas: bool,
    ) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        circuit = Circuit(2, ancillas=2) if with_ancillas else Circuit(2)
        circuit.cnot(0, 1)
        circuit.m(0, axis)
        if with_ancillas:
            circuit.cnot(1, 2)
            circuit.cnot(2, 3)
            if axis is Axis.X and outcome == 1:
                circuit.ry(
                    3, 0.2
                )  # This rotation is crucial to avoid errors measuring |+> along X and selecting outcome 1.
            circuit.m(3, axis)
        input_state = rand_state_vector(2, rng=rng)
        branch_selector = ConstBranchSelector(outcome)
        state = circuit.simulate(
            rng=rng, input_state=input_state, branch_selector=branch_selector, backend=backend
        ).state
        pattern = circuit.transpile().pattern
        state_mbqc = pattern.simulate(
            rng=rng, input_state=input_state, branch_selector=branch_selector, backend=backend, optimized=False
        )
        if isinstance(state_mbqc, Statevector) and isinstance(state, Statevector):
            assert state_mbqc.isclose(state)
        elif isinstance(state_mbqc, DensityMatrix) and isinstance(state, DensityMatrix):
            assert np.allclose(state_mbqc.rho, state.rho)

    @pytest.mark.filterwarnings("ignore:Simulating using densitymatrix backend with no noise.")
    @pytest.mark.parametrize(
        "ancilla_state",
        [
            BasicStates.PLUS,
            BasicStates.MINUS,
            BasicStates.ZERO,
            BasicStates.ONE,
            BasicStates.PLUS_I,
            BasicStates.MINUS_I,
        ],
    )
    @pytest.mark.parametrize("backend", ["statevector", "densitymatrix"])
    @pytest.mark.parametrize("jumps", range(1, 11))
    @pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
    @pytest.mark.parametrize("outcome", [0, 1])
    def test_measure_ancilla_state(
        self,
        fx_bg: PCG64,
        jumps: int,
        axis: Axis,
        outcome: Outcome,
        backend: _DenseStateBackendLiteral,
        ancilla_state: State,
    ) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        circuit = Circuit(2, ancillas=2, ancilla_state=ancilla_state)
        circuit.cnot(0, 1)
        circuit.m(0, axis)
        circuit.cnot(1, 2)
        circuit.cnot(2, 3)
        # Rotations of ancilla qubit are crucial to avoid issues with selecting state with 0 probability.
        circuit.rx(3, 0.1)
        circuit.ry(3, 0.2)
        circuit.rz(3, 0.3)
        circuit.m(3, axis)
        input_state = rand_state_vector(2, rng=rng)
        branch_selector = ConstBranchSelector(outcome)
        state = circuit.simulate(
            rng=rng, input_state=input_state, branch_selector=branch_selector, backend=backend
        ).state
        pattern = circuit.transpile().pattern
        state_mbqc = pattern.simulate(
            rng=rng, input_state=input_state, branch_selector=branch_selector, backend=backend, optimized=False
        )
        if isinstance(state_mbqc, Statevector) and isinstance(state, Statevector):
            assert state_mbqc.isclose(state)
        elif isinstance(state_mbqc, DensityMatrix) and isinstance(state, DensityMatrix):
            assert np.allclose(state_mbqc.rho, state.rho)

    @pytest.mark.parametrize("with_ancillas", [False, True])
    @pytest.mark.parametrize("jumps", range(1, 11))
    @pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
    @pytest.mark.parametrize("outcome", [0, 1])
    def test_measure_early(self, fx_bg: PCG64, jumps: int, axis: Axis, outcome: Outcome, with_ancillas: bool) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        circuit = Circuit(3, ancillas=2) if with_ancillas else Circuit(3)
        circuit.m(0, axis)
        if with_ancillas:
            if axis is Axis.X and outcome == 1:
                circuit.ry(3, 0.2)
            circuit.m(3, axis)
        circuit.cnot(1, 2)
        if with_ancillas:
            circuit.cnot(2, 4)
        input_state = rand_state_vector(3, rng=rng)
        branch_selector = ConstBranchSelector(outcome)
        state = circuit.simulate(rng=rng, input_state=input_state, branch_selector=branch_selector).state
        pattern = circuit.transpile().pattern
        state_mbqc = pattern.simulate(
            rng=rng, input_state=input_state, branch_selector=branch_selector, optimized=False
        )
        assert state_mbqc.isclose(state)

    @pytest.mark.parametrize("input_axis", [Axis.X, Axis.Y, Axis.Z])
    @pytest.mark.parametrize("input_sign", [Sign.PLUS, Sign.MINUS])
    @pytest.mark.parametrize("measurement_axis", [Axis.X, Axis.Y, Axis.Z])
    def test_measurement_expectation_value(
        self, fx_rng: Generator, input_axis: Axis, input_sign: Sign, measurement_axis: Axis
    ) -> None:
        match input_axis, input_sign:
            case Axis.X, Sign.PLUS:
                input_state = BasicStates.PLUS
            case Axis.X, Sign.MINUS:
                input_state = BasicStates.MINUS
            case Axis.Y, Sign.PLUS:
                input_state = BasicStates.PLUS_I
            case Axis.Y, Sign.MINUS:
                input_state = BasicStates.MINUS_I
            case Axis.Z, Sign.PLUS:
                input_state = BasicStates.ZERO
            case Axis.Z, Sign.MINUS:
                input_state = BasicStates.ONE
        circuit = Circuit(1)
        circuit.m(0, measurement_axis)
        expectation_value0 = 0.5 if input_axis != measurement_axis else 1 if input_sign == Sign.PLUS else 0
        branch_selector = CheckedBranchSelector(expected={0: expectation_value0}, abs_tol=1e-15)
        circuit.simulate(input_state=input_state, branch_selector=branch_selector, rng=fx_rng)

    @pytest.mark.parametrize("with_ancillas", [False, True])
    @pytest.mark.parametrize("jumps", range(1, 11))
    @pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
    @pytest.mark.parametrize("outcome", [0, 1])
    def test_transpile_measurements_to_z_axis(
        self, fx_bg: PCG64, jumps: int, axis: Axis, outcome: Outcome, with_ancillas: bool
    ) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        circuit = Circuit(2, ancillas=1) if with_ancillas else Circuit(2)
        circuit.m(0, axis)
        if with_ancillas:
            if axis is Axis.X and outcome == 1:
                circuit.ry(2, 0.4)
            circuit.m(2, axis)
        input_state = rand_state_vector(2, rng=rng)
        branch_selector = ConstBranchSelector(outcome)
        state = circuit.simulate(rng=rng, input_state=input_state, branch_selector=branch_selector).state
        circuit_z = circuit.transpile_to_qasm_gates()
        assert all(instr.axis == Axis.Z for instr in circuit_z.instruction if instr.kind == InstructionKind.M)
        state_z = circuit.simulate(rng=rng, input_state=input_state, branch_selector=branch_selector).state
        assert state_z.isclose(state)

    @pytest.mark.parametrize("jumps", range(1, 11))
    def test_transpile_j_to_rzh(self, fx_bg: PCG64, jumps: int) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        nqubits = 3
        depth = 2
        circuit = rand_circuit(nqubits, depth, rng, use_j=True, use_ccx=True, use_rzz=True)
        circuit.j(0, 0.5)  # Ensure that there is at least one J instruction
        assert any(instr.kind == InstructionKind.J for instr in circuit.instruction)
        circuit2 = circuit.transpile_to_qasm_gates()
        assert not any(instr.kind == InstructionKind.J for instr in circuit2.instruction)
        state = circuit.simulate(rng=rng).state
        state2 = circuit2.simulate(rng=rng).state
        assert state.fidelity(state2) == pytest.approx(1)

    @pytest.mark.parametrize("with_ancillas", [False, True])
    @pytest.mark.parametrize("jumps", range(1, 11))
    @pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
    @pytest.mark.parametrize("outcome", [0, 1])
    def test_transpile_swaps_with_measurements(
        self, fx_bg: PCG64, jumps: int, axis: Axis, outcome: Outcome, with_ancillas: bool
    ) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        circuit = Circuit(3, ancillas=2) if with_ancillas else Circuit(3)
        circuit.swap(0, 1)
        circuit.swap(0, 2)
        circuit.cnot(1, 2)
        circuit.m(1, axis)
        circuit.i(0)
        if with_ancillas:
            circuit.swap(2, 3)
            circuit.swap(3, 4)
            if axis is Axis.X and outcome == 1:
                circuit.ry(3, 0.2)
            circuit.m(3, axis)

        transpiled_swaps = transpile_swaps(circuit, copy=True)
        circuit2 = transpiled_swaps.circuit
        assert not any(instr.kind == InstructionKind.SWAP for instr in circuit2.instruction)
        assert I(2) in circuit2.instruction
        assert any(instr.kind == InstructionKind.SWAP for instr in circuit.instruction)
        circuit_copy = deepcopy(circuit)
        transpile_swaps(circuit_copy)
        assert circuit_copy.instruction == circuit2.instruction
        input_state = rand_state_vector(3, rng=rng)
        branch_selector = ConstBranchSelector(outcome)
        state = circuit.simulate(rng=rng, input_state=input_state, branch_selector=branch_selector).state
        state2 = circuit2.simulate(rng=rng, input_state=input_state, branch_selector=branch_selector).state
        if not with_ancillas:
            assert transpiled_swaps.outputs == (
                OutputIndex(OutputKind.Qubit, 2),
                OutputIndex(OutputKind.Bit, 0),
                OutputIndex(OutputKind.Qubit, 1),
            )
            assert transpiled_swaps.extract_output_node_indices() == (1, 0)
            state2.swap((0, 1))
        else:
            assert transpiled_swaps.outputs == (
                OutputIndex(OutputKind.Qubit, 2),
                OutputIndex(OutputKind.Bit, 0),
                OutputIndex(OutputKind.Qubit, 3),
                OutputIndex(OutputKind.Bit, 1),
                OutputIndex(OutputKind.Qubit, 1),
            )
            assert transpiled_swaps.extract_output_node_indices() == (1, 2, 0)
            state2.swap((0, 1))
            state2.swap((1, 2))

        assert state.isclose(state2)

    def test_cz_ccx(self, fx_rng: Generator) -> None:
        """Test case reported in issue #2.

        https://github.com/qat-inria/graphix-jcz-transpiler/issues/2
        """
        circuit = Circuit(width=3)
        circuit.cz(2, 0)
        circuit.ccx(0, 1, 2)
        ref_state = circuit.simulate(rng=fx_rng).state
        pattern = circuit.transpile().pattern
        state = pattern.simulate(rng=fx_rng, optimized=False)
        assert state.isclose(ref_state)

    def test_ccx_decomposition(self) -> None:
        circuit = Circuit(width=3)
        circuit.cz(2, 0)
        circuit.ccx(0, 1, 2)
        circuit2 = Circuit(width=3)
        circuit2.cz(2, 0)
        circuit2.extend(decompose_ccx(instruction.CCX(controls=(0, 1), target=2)))
        state = circuit.simulate().state
        state2 = circuit2.simulate().state
        assert state.isclose(state2)

    def test_cnot_cz(self, fx_rng: Generator) -> None:
        """Test regression about output node reordering."""
        circuit = Circuit(width=3, instr=[instruction.CNOT(0, 1), instruction.CZ(0, 1)])
        state = circuit.simulate(rng=fx_rng).state
        pattern = circuit.transpile().pattern
        state_mbqc = pattern.simulate(rng=fx_rng)
        assert state.isclose(state_mbqc)

    @pytest.mark.parametrize("jumps", range(1, 6))
    @pytest.mark.parametrize("axes", [[Axis.X, Axis.Y], [Axis.X, Axis.Y, Axis.Z]])
    def test_classical_outputs_consistency(self, fx_bg: PCG64, jumps: int, axes: list[Axis]) -> None:
        """Check that `classical_outputs` are in the same order as `classical_measures`."""
        rng = Generator(fx_bg.jumped(jumps))
        n = len(axes)
        width = n + 1
        circuit = Circuit(width)
        for q in range(n):
            circuit.cnot(q, q + 1)
        for q, axis in enumerate(axes):
            circuit.m(q, axis)

        transpile_result = circuit.transpile()
        pattern = transpile_result.pattern
        expected_outcomes: list[Outcome] = [1 if q % 2 else 0 for q in range(n)]
        results_circuit: dict[int, Outcome] = dict(zip(range(n), expected_outcomes, strict=False))
        m_outcomes = dict(zip(transpile_result.classical_outputs, expected_outcomes, strict=False))
        non_output_nodes = pattern.nodes() - set(pattern.output_nodes)
        results_pattern: dict[int, Outcome] = {node: m_outcomes.get(node, 0) for node in non_output_nodes}
        input_state = rand_state_vector(width, rng=rng)
        measure_method = DefaultMeasureMethod()
        circuit_result = circuit.simulate(
            rng=rng,
            input_state=input_state,
            branch_selector=FixedBranchSelector(results=results_circuit),
        )
        pattern.simulate(
            rng=rng,
            input_state=input_state,
            branch_selector=FixedBranchSelector(results=results_pattern),
            measure_method=measure_method,
            optimized=False,
        )
        assert len(transpile_result.classical_outputs) == len(circuit_result.classical_measures)
        pattern_measures = [measure_method.results[node] for node in transpile_result.classical_outputs]
        assert pattern_measures == list(circuit_result.classical_measures)
        assert pattern_measures == expected_outcomes

    def test_classical_outputs_empty(self) -> None:
        """Circuits with no M instructions produce empty classical_outputs."""
        circuit = Circuit(2)
        circuit.cnot(0, 1)
        circuit.h(0)
        result = circuit.transpile()
        assert len(result.classical_outputs) == 0
        assert len(circuit.simulate().classical_measures) == 0


class TestCircuits:
    def test_add_extend(self) -> None:
        circuit = Circuit(3)
        circuit.ccx(0, 1, 2)
        circuit.rzz(0, 1, 2)
        circuit.cz(0, 1)
        circuit.cnot(0, 1)
        circuit.swap(0, 1)
        circuit.h(0)
        circuit.s(0)
        circuit.x(0)
        circuit.y(0)
        circuit.z(0)
        circuit.i(0)
        circuit.m(0, Axis.X)
        circuit.rx(1, 0.5)
        circuit.ry(2, 0.5)
        circuit.rz(1, 0.5)
        circuit2 = Circuit(3, instr=circuit.instruction)
        assert circuit.instruction == circuit2.instruction

    @pytest.mark.parametrize(
        ("instruction", "msg"),
        [
            (instruction.S(0), r"Qubit 0 is not an active qubit."),
            (instruction.RZ(4, 0.3), r"Qubit 4 is not an active qubit."),
            (instruction.CNOT(0, 1), r"Qubit 0 is not an active qubit."),
            (instruction.CONDINSTR({0}, (instruction.H(0), instruction.Z(2))), r"Qubit 0 is not an active qubit."),
            (instruction.CONDINSTR({0}, (instruction.H(1), instruction.X(0))), r"Qubit 0 is not an active qubit."),
            (
                instruction.CONDINSTR({0}, (instruction.H(1), instruction.X(2), instruction.SWAP((1, 4)))),
                r"Qubit 4 is not an active qubit.",
            ),
            (instruction.CONDINSTR({0, 1}, (instruction.RX(2, 0.2),)), r"Bit 1 has not been measured."),
            (instruction.CONDINSTR({0, 4}, (instruction.J(1, 0.2),)), r"Bit 4 has not been measured."),
        ],
    )
    def test_wrong_qubits(self, instruction: InstructionType, msg: str) -> None:
        circuit = Circuit(3)
        circuit.m(0, Axis.X)
        with pytest.raises(ValueError, match=msg):
            circuit.add(instruction)

    @pytest.mark.parametrize(
        ("instruction", "msg"),
        [
            (instruction.CCX(1, 1, 0), r"Control qubits cannot be the same. Qubit index: 1"),
            (instruction.CCX(0, 1, 0), r"Target and control-0 qubits cannot be the same. Qubit index: 0"),
            (instruction.RZZ(2, 2, 0.3), r"Target and control qubits cannot be the same. Qubit index: 2"),
            (instruction.CZ(1, 1), r"Target and control qubits cannot be the same. Qubit index: 1"),
            (instruction.CNOT(0, 0), r"Target and control qubits cannot be the same. Qubit index: 0"),
            (instruction.SWAP(1, 1), r"Target qubits cannot be the same. Qubit index: 1"),
            (
                instruction.CONDINSTR(set(), (instruction.SWAP(1, 1),)),
                r"Target qubits cannot be the same. Qubit index: 1",
            ),
        ],
    )
    def test_repeated_qubits(self, instruction: InstructionType, msg: str) -> None:
        circuit = Circuit(3)
        with pytest.raises(ValueError, match=msg):
            circuit.add(instruction)

    def test_simple(self) -> None:
        rng = np.random.default_rng(420)
        circuit = Circuit(3, instr=[instruction.CCX(0, 1, 2)])
        pattern = circuit.transpile().pattern
        pattern.minimize_space()
        input_state = rand_state_vector(3, rng=rng)
        state = circuit.simulate(input_state=input_state).state
        state_mbqc = pattern.simulate(input_state=input_state, rng=rng)
        assert state_mbqc.isclose(state)

    def test_simple_ancillas(self, fx_rng: Generator) -> None:
        circuit = Circuit(1, ancillas=1)
        circuit.x(0)
        circuit.h(1)
        state = circuit.simulate(rng=fx_rng, input_state=BasicStates.ZERO).state
        state_ref = Statevector([BasicStates.ONE, BasicStates.ZERO])
        assert state.isclose(state_ref)

    @pytest.mark.parametrize(
        "ancilla_state",
        [
            BasicStates.PLUS,
            BasicStates.MINUS,
            BasicStates.ZERO,
            BasicStates.ONE,
            BasicStates.PLUS_I,
            BasicStates.MINUS_I,
            PlanarState(Plane.XY, 0.3),
        ],
    )
    def test_ancilla_state(self, fx_rng: Generator, ancilla_state: State) -> None:
        circuit = Circuit(1, ancillas=1, ancilla_state=ancilla_state)
        circuit.cz(0, 1)
        state = circuit.simulate(rng=fx_rng, input_state=BasicStates.ZERO).state
        state_ref = Statevector([BasicStates.ZERO, ancilla_state])
        assert state.isclose(state_ref)

    @pytest.mark.parametrize(
        "target_ancilla",
        [
            BasicStates.PLUS,
            BasicStates.ZERO,
        ],
    )
    @pytest.mark.parametrize(
        "ancilla_state",
        [
            BasicStates.PLUS,
            BasicStates.MINUS,
            BasicStates.ZERO,
            BasicStates.ONE,
            BasicStates.PLUS_I,
            BasicStates.MINUS_I,
        ],
    )
    def test_transpile_ancilla_state(
        self, fx_rng: Generator, ancilla_state: State, target_ancilla: PlanarState
    ) -> None:
        circuit = Circuit(
            1,
            instr=[Instruction.RX(0, 0.3), Instruction.RY(1, 0.4), Instruction.RZ(2, 0.35)],
            ancillas=2,
            ancilla_state=ancilla_state,
        )
        circuit_test = circuit.transpile_ancilla_state(target_ancilla)

        assert circuit_test.ancilla_state == target_ancilla
        input_state = rand_state_vector(1, rng=fx_rng)

        state = circuit.simulate(rng=fx_rng, input_state=input_state).state
        state_test = circuit_test.simulate(rng=fx_rng, input_state=input_state).state

        assert state.isclose(state_test)

    @pytest.mark.parametrize(
        ("domain", "outcome", "output"),
        [
            (set(), 0, BasicStates.ZERO),
            (set(), 1, BasicStates.ZERO),
            ({0}, 0, BasicStates.ZERO),
            ({0}, 1, BasicStates.MINUS),
            ({0, 1}, 0, BasicStates.ZERO),
            ({0, 1}, 1, BasicStates.ZERO),
        ],
    )
    def test_condinstr(self, fx_rng: Generator, domain: set[int], outcome: Outcome, output: State) -> None:
        circuit = Circuit(3)
        circuit.m(0, Axis.Z)
        circuit.m(1, Axis.Z)
        circuit.condinstr(domain, (instruction.H(2), instruction.Z(2)))
        branch_selector = ConstBranchSelector(outcome)
        state = circuit.simulate(
            rng=fx_rng,
            input_state=[BasicStates.PLUS, BasicStates.PLUS, BasicStates.ZERO],
            branch_selector=branch_selector,
        ).state
        assert state.isclose(Statevector(nqubit=1, data=output))

    def test_ancilla_error(self) -> None:
        state = PlanarState(Plane.XY, 0.3)
        circuit = Circuit(1, ancillas=1, ancilla_state=state)
        circuit.cnot(0, 1)
        with pytest.raises(NotImplementedError):
            circuit.transpile()

    @pytest.mark.parametrize("jumps", range(1, 3))
    @pytest.mark.filterwarnings("ignore:Simulating using densitymatrix backend with no noise.")
    def test_dm_backend(self, fx_bg: PCG64, jumps: int) -> None:
        nqubits = 2
        rng = Generator(fx_bg.jumped(jumps))
        circuit = rand_circuit(nqubits, 3, rng)
        pattern = circuit.transpile().pattern
        pattern.minimize_space()
        input_state = rand_state_vector(nqubits, rng=rng)
        state = circuit.simulate(input_state=input_state, backend="densitymatrix").state
        state_mbqc = pattern.simulate(input_state=input_state, backend="densitymatrix", rng=rng)
        assert np.allclose(state_mbqc.rho, state.rho)

    @pytest.mark.filterwarnings("ignore:Simulating using densitymatrix backend with no noise.")
    def test_dm_backend_with_ancillas(self, fx_rng: Generator) -> None:
        circuit = Circuit(1, ancillas=1)
        circuit.x(0)
        circuit.cnot(0, 1)
        pattern = circuit.transpile().pattern
        pattern.minimize_space()
        input_state = rand_state_vector(1, rng=fx_rng)
        state = circuit.simulate(input_state=input_state, backend="densitymatrix").state
        state_mbqc = pattern.simulate(input_state=input_state, backend="densitymatrix", rng=fx_rng)
        assert np.allclose(state_mbqc.rho, state.rho)

    @pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
    @pytest.mark.parametrize("outcome", [0, 1])
    @pytest.mark.parametrize("test_case", INSTRUCTION_TEST_CASES)
    def test_transpile_condinstr(
        self, fx_rng: Generator, test_case: InstructionTestCase, axis: Axis, outcome: Outcome
    ) -> None:

        instr: list[InstructionType] = [
            Instruction.M(3, axis),
            Instruction.CONDINSTR({0}, (test_case.instruction(fx_rng),)),
        ]

        circuit_ref = Circuit(4, instr)
        circuit_test = circuit_ref.transpile_condinstr()

        assert not any(instr.kind == InstructionKind.CONDINSTR for instr in circuit_test.instruction)

        input_state = rand_state_vector(4, rng=fx_rng)
        branch_selector = ConstBranchSelector(outcome)
        state_ref = circuit_ref.simulate(
            rng=fx_rng,
            input_state=input_state,
            branch_selector=branch_selector,
        ).state
        state_test = circuit_test.simulate(
            rng=fx_rng,
            input_state=input_state,
            branch_selector=branch_selector,
        ).state

        assert state_ref.isclose(state_test)

    @pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
    @pytest.mark.parametrize("outcome", [0, 1])
    def test_transpile_condinstr_rnd(self, fx_rng: Generator, axis: Axis, outcome: Outcome) -> None:

        rnd_c1 = rand_circuit(3, 2, fx_rng)
        rnd_c2 = rand_circuit(3, 2, fx_rng)

        instr_1 = tuple(_without_m(rnd_c1.instruction))
        instr_2 = tuple(_without_m(rnd_c2.instruction))

        instr: list[InstructionType] = [
            Instruction.M(3, axis),
            Instruction.CONDINSTR({0}, instr_1),
            Instruction.M(4, axis),
            Instruction.CONDINSTR({0, 1}, instr_2),
        ]

        circuit_ref = Circuit(5, instr)
        circuit_test = circuit_ref.transpile_condinstr()

        assert not any(instr.kind == InstructionKind.CONDINSTR for instr in circuit_test.instruction)

        input_state = rand_state_vector(5, rng=fx_rng)
        branch_selector = ConstBranchSelector(outcome)
        state_ref = circuit_ref.simulate(
            rng=fx_rng,
            input_state=input_state,
            branch_selector=branch_selector,
        ).state
        state_test = circuit_test.simulate(
            rng=fx_rng,
            input_state=input_state,
            branch_selector=branch_selector,
        ).state

        assert state_ref.isclose(state_test)

    def test_chained_instructions(self) -> None:
        angle = 0.3
        axis = Axis.X  # We measure the ancilla along X, circuit is deterministic
        qc_test = (
            Circuit(3, ancillas=1, ancilla_state=BasicStates.MINUS)
            .cnot(0, 1)
            .swap(0, 1)
            .cz(0, 1)
            .h(0)
            .s(0)
            .x(0)
            .y(0)
            .z(0)
            .rx(0, angle)
            .ry(0, angle)
            .rz(0, angle)
            .j(0, angle)
            .r(0, axis, angle)
            .rzz(0, 1, angle)
            .ccx(0, 1, 2)
            .i(0)
            .sdg(0)
            .t(0)
            .tdg(0)
            .sx(0)
            .sxdg(0)
            .cy(0, 1)
            .ch(0, 1)
            .p(0, angle)
            .u(0, angle, angle, angle)
            .cj(0, 1, angle)
            .cp(0, 1, angle)
            .crx(0, 1, angle)
            .cry(0, 1, angle)
            .crz(0, 1, angle)
            .cr(0, 1, axis, angle)
            .cu(0, 1, angle, angle, angle, angle)
            .cswap(0, 1, 2)
            .gphase(angle)
            .m(3, axis)
            .condinstr({0}, [Instruction.H(0), Instruction.X(0)])
        )
        qc_ref = Circuit(3, ancillas=1, ancilla_state=BasicStates.MINUS)
        qc_ref.extend(
            [
                Instruction.CNOT(control=0, target=1),
                Instruction.SWAP(0, 1),
                Instruction.CZ(0, 1),
                Instruction.H(0),
                Instruction.S(0),
                Instruction.X(0),
                Instruction.Y(0),
                Instruction.Z(0),
                Instruction.RX(0, angle),
                Instruction.RY(0, angle),
                Instruction.RZ(0, angle),
                Instruction.J(0, angle),
                Instruction.RX(0, angle),
                Instruction.RZZ(control=0, target=1, angle=angle),
                Instruction.CCX(controls=(0, 1), target=2),
                Instruction.I(0),
                Instruction.SDG(0),
                Instruction.T(0),
                Instruction.TDG(0),
                Instruction.SX(0),
                Instruction.SXDG(0),
                Instruction.CY(control=0, target=1),
                Instruction.CH(0, 1),
                Instruction.P(0, angle),
                Instruction.U(0, angle, angle, angle),
                Instruction.CJ(control=0, target=1, angle=angle),
                Instruction.CP(control=0, target=1, angle=angle),
                Instruction.CRX(control=0, target=1, angle=angle),
                Instruction.CRY(control=0, target=1, angle=angle),
                Instruction.CRZ(control=0, target=1, angle=angle),
                Instruction.CRX(control=0, target=1, angle=angle),
                Instruction.CU(0, 1, angle, angle, angle, angle),
                Instruction.CSWAP(control=0, targets=(1, 2)),
                Instruction.GPHASE(angle),
                Instruction.M(3, axis),
                Instruction.CONDINSTR({0}, (Instruction.H(0), Instruction.X(0))),
            ]
        )
        assert qc_ref == qc_test


@pytest.mark.parametrize("jumps", range(1, 11))
def test_transpile_swaps(fx_bg: PCG64, jumps: int) -> None:
    rng = Generator(fx_bg.jumped(jumps))
    nqubits = 4
    depth = 6
    circuit = rand_circuit(nqubits, depth, rng, use_ccx=True, use_rzz=True)
    assert any(instr.kind == InstructionKind.SWAP for instr in circuit.instruction)
    transpiled_swaps = transpile_swaps(circuit, copy=True)
    circuit2 = transpiled_swaps.circuit
    assert not any(instr.kind == InstructionKind.SWAP for instr in circuit2.instruction)
    state = circuit.simulate(rng=rng).state
    state2 = circuit2.simulate(rng=rng).state
    state2.permute(transpiled_swaps.extract_output_node_indices())
    assert state.isclose(state2)


def test_transpile_double_cz() -> None:
    circuit = Circuit(2)
    circuit.cz(0, 1)
    circuit.cz(1, 0)
    cf = circuit.transpile_to_causalflow()
    assert len(cf.flow.og.graph.edges) == 0


@pytest.mark.parametrize("with_ancillas", [False, True])
def test_transpile_swaps_vs_no_transpile_swaps(fx_rng: Generator, with_ancillas: bool) -> None:
    circuit = Circuit(2, ancillas=1) if with_ancillas else Circuit(2)
    circuit.rx(0, 0.25)
    circuit.ry(0, 0.25)
    circuit.cz(0, 1)
    circuit.swap(0, 1)
    if with_ancillas:
        circuit.rz(2, 0.3)
        circuit.swap(0, 2)
    pattern_without_swap = circuit.transpile().pattern
    pattern_with_swap = circuit.transpile(transpile_swaps=False).pattern
    state_without_swap = pattern_without_swap.simulate(rng=fx_rng)
    state_with_swap = pattern_with_swap.simulate(rng=fx_rng)
    assert state_without_swap.isclose(state_with_swap)


@pytest.mark.parametrize("transpile_swaps", [True, False])
def test_transpile_pattern_swaps_with_measurements_simple(fx_rng: Generator, transpile_swaps: bool) -> None:
    # See issue
    # https://github.com/TeamGraphix/graphix/issues/584

    circuit = Circuit(2)
    circuit.swap(0, 1)
    circuit.m(1, Axis.Z)

    pattern = circuit.transpile(transpile_swaps=transpile_swaps).pattern
    state_qc = circuit.simulate(rng=fx_rng).state
    state_mbqc = pattern.simulate(rng=fx_rng, optimized=False)
    assert state_mbqc.isclose(state_qc)


@pytest.mark.parametrize("transpile_swaps", [True, False])
def test_transpile_pattern_swaps_with_measurements(fx_rng: Generator, transpile_swaps: bool) -> None:
    circuit = Circuit(4)
    circuit.swap(0, 1)
    circuit.swap(1, 3)
    circuit.cnot(0, 2)
    circuit.rx(2, 0.2)

    circuit.m(1, Axis.Z)
    circuit.m(2, Axis.Z)
    circuit.m(3, Axis.Z)

    pattern = circuit.transpile(transpile_swaps=transpile_swaps).pattern
    state_qc = circuit.simulate(rng=fx_rng).state
    state_mbqc = pattern.simulate(rng=fx_rng, optimized=False)
    assert state_mbqc.isclose(state_qc)


def test_backend_branch_selector() -> None:
    circ = Circuit(1)
    with pytest.raises(ValueError, match="already instantiated"):
        circ.simulate(backend=StatevectorBackend(), branch_selector=ConstBranchSelector(0))


def test_visit() -> None:
    circ = Circuit(1)
    circ.rx(0, 0.5)
    visitor = VisitAngle()
    circ2 = circ.visit(visitor, copy=True)
    assert circ.instruction != circ2.instruction
    assert circ.visit(visitor) is circ
    assert circ.instruction == circ2.instruction


def check_circuit_equivalence(circuit1: Circuit, circuit2: Circuit, rng: Generator) -> bool:
    input_state = rand_state_vector(circuit1.width, rng=rng)
    state1 = circuit1.simulate(input_state=input_state, rng=rng).state
    state2 = circuit2.simulate(input_state=input_state, rng=rng).state
    return state1.isclose(state2, atol=1e-15)


def test_transpile_cj(fx_rng: Generator) -> None:
    alpha = fx_rng.random()
    circuit = Circuit(2)
    circuit.cj(0, 1, alpha)
    decomposed_circuit = circuit.transpile_to_qasm_gates()
    assert check_circuit_equivalence(circuit, decomposed_circuit, rng=fx_rng)


def test_decompose_cy(fx_rng: Generator) -> None:
    circuit = Circuit(2)
    circuit.cy(0, 1)
    decomposed_circuit = Circuit(2, instr=insert_control(0, decompose_y(Instruction.Y(1))))
    assert check_circuit_equivalence(circuit, decomposed_circuit, rng=fx_rng)


def test_decompose_cp(fx_rng: Generator) -> None:
    angle = fx_rng.random()
    circuit = Circuit(2)
    circuit.cp(0, 1, angle)
    decomposed_circuit = Circuit(2, instr=insert_control(0, decompose_p(Instruction.P(1, angle))))
    assert check_circuit_equivalence(circuit, decomposed_circuit, rng=fx_rng)


def test_decompose_crx(fx_rng: Generator) -> None:
    angle = fx_rng.random()
    circuit = Circuit(2)
    circuit.crx(0, 1, angle)
    decomposed_circuit = Circuit(2, instr=insert_control(0, decompose_rx(Instruction.RX(1, angle))))
    assert check_circuit_equivalence(circuit, decomposed_circuit, rng=fx_rng)


def test_decompose_crz(fx_rng: Generator) -> None:
    angle = fx_rng.random()
    circuit = Circuit(2)
    circuit.crz(0, 1, angle)
    decomposed_circuit = Circuit(2, instr=insert_control(0, decompose_rz(Instruction.RZ(1, angle))))
    assert check_circuit_equivalence(circuit, decomposed_circuit, rng=fx_rng)


def test_decompose_cu(fx_rng: Generator) -> None:
    theta = fx_rng.random()
    phi = fx_rng.random()
    lambda_ = fx_rng.random()
    gamma = fx_rng.random()
    circuit = Circuit(2)
    circuit.cu(0, 1, theta, phi, lambda_, gamma)
    decomposed_circuit = Circuit(2, instr=decompose_cu(Instruction.CU(0, 1, theta, phi, lambda_, gamma)))
    assert check_circuit_equivalence(circuit, decomposed_circuit, rng=fx_rng)


@pytest.mark.parametrize("ancilla_state", [BasicStates.ZERO, BasicStates.ONE])
@pytest.mark.parametrize("test_case", INSTRUCTION_TEST_CASES)
def test_insert_control(fx_rng: Generator, test_case: InstructionTestCase, ancilla_state: PlanarState) -> None:
    instr = [test_case.instruction(fx_rng)]
    instr_ref: list[InstructionTypeWithoutM] = instr if ancilla_state == BasicStates.ONE else []
    instr_test = list(insert_control(3, instr))

    circuit_ref = Circuit(3, instr_ref, ancillas=1, ancilla_state=ancilla_state)
    circuit_test = Circuit(3, instr_test, ancillas=1, ancilla_state=ancilla_state)

    assert check_circuit_equivalence(circuit_ref, circuit_test, fx_rng)


@pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
@pytest.mark.parametrize("outcome", [0, 1])
@pytest.mark.parametrize("ancilla_state", [BasicStates.ZERO, BasicStates.ONE])
@pytest.mark.parametrize("test_case", INSTRUCTION_TEST_CASES)
def test_insert_control_condinstr(
    fx_rng: Generator, test_case: InstructionTestCase, ancilla_state: PlanarState, axis: Axis, outcome: Outcome
) -> None:

    meas = Instruction.M(3, axis)
    instr = [Instruction.CONDINSTR({0}, (test_case.instruction(fx_rng),))]

    instr_ref: list[Instruction.M | Instruction.CONDINSTR] = (
        [meas, *instr] if ancilla_state == BasicStates.ONE else [meas]
    )
    instr_test = [meas, *insert_control(4, instr)]

    circuit_ref = Circuit(4, instr_ref, ancillas=1, ancilla_state=ancilla_state)
    circuit_test = Circuit(4, instr_test, ancillas=1, ancilla_state=ancilla_state)

    input_state = rand_state_vector(4, rng=fx_rng)
    branch_selector = ConstBranchSelector(outcome)
    state_ref = circuit_ref.simulate(
        rng=fx_rng,
        input_state=input_state,
        branch_selector=branch_selector,
    ).state
    state_test = circuit_test.simulate(
        rng=fx_rng,
        input_state=input_state,
        branch_selector=branch_selector,
    ).state

    assert state_ref.isclose(state_test)


@pytest.mark.parametrize("test_case", INSTRUCTION_TEST_CASES)
def test_instructions_to_jcz(fx_rng: Generator, test_case: InstructionTestCase) -> None:
    instruction = test_case.instruction(fx_rng)
    circuit = Circuit(3, instr=[instruction])
    decomposed_circuit = Circuit(3, instr=instruction_to_jcz(instruction))
    assert check_circuit_equivalence(circuit, decomposed_circuit, rng=fx_rng)


def test_instructions_after_identity_are_kept(fx_rng: Generator) -> None:
    # Regression test for #652: in 0.4.1, an `I` gate ended the J-CZ
    # decomposition, so every instruction after it was dropped.
    instrs: list[Instruction.I | Instruction.H] = [Instruction.I(0), Instruction.H(0)]
    circuit = Circuit(1, instr=instrs)
    decomposed_circuit = Circuit(1, instr=instructions_to_jcz(instrs))
    assert check_circuit_equivalence(circuit, decomposed_circuit, rng=fx_rng)
    pattern = circuit.transpile().pattern
    input_state = rand_state_vector(1, rng=fx_rng)
    state = circuit.simulate(input_state=input_state).state
    state_mbqc = pattern.simulate(input_state=input_state, rng=fx_rng)
    assert state_mbqc.isclose(state)


def test_cr() -> None:
    circuit = Circuit(2)
    circuit.cr(control=0, target=1, axis=Axis.X, angle=ANGLE_PI / 2)
    circuit.cr(control=1, target=0, axis=Axis.Y, angle=ANGLE_PI / 4)
    circuit.cr(control=0, target=1, axis=Axis.Z, angle=ANGLE_PI / 8)
    assert circuit.instruction == [
        Instruction.CRX(control=0, target=1, angle=ANGLE_PI / 2),
        Instruction.CRY(control=1, target=0, angle=ANGLE_PI / 4),
        Instruction.CRZ(control=0, target=1, angle=ANGLE_PI / 8),
    ]


@pytest.mark.parametrize(
    ("instrs", "u"),
    [
        ([Instruction.H(1)], Ops.H),
        ([Instruction.S(1)], Ops.S),
        ([Instruction.SDG(1)], Ops.SDG),
        ([Instruction.T(1)], Ops.T),
        ([Instruction.TDG(1)], Ops.TDG),
        ([Instruction.SX(1)], Ops.SX),
        ([Instruction.SXDG(1)], Ops.SXDG),
        ([Instruction.CCX((1, 2), 3)], Ops.CCX),
        ([Instruction.CSWAP(1, (2, 3))], Ops.CSWAP),
        (list(instruction_to_jcz(Instruction.X(1))), Ops.X),
        (list(instruction_to_jcz(Instruction.Y(1))), Ops.Y),
        (list(instruction_to_jcz(Instruction.Z(1))), Ops.Z),
        (list(decompose_ccx(Instruction.CCX((1, 2), 3))), Ops.CCX),
    ],
)
def test_insert_control_global_phase(instrs: list[InstructionTypeWithoutM], u: npt.NDArray[np.complex128]) -> None:
    """Check that `insert_control` is exact when the control is in superposition (#637)."""
    n = int(np.log2(len(u))) + 1
    state = Circuit(n, instr=insert_control(0, instrs)).simulate(input_state=BasicStates.PLUS).state
    assert isinstance(state, Statevector)
    expected = controlled(u) @ Statevector(nqubit=n, data=BasicStates.PLUS).flatten().astype(np.complex128)
    assert np.allclose(state.flatten(), expected)


@pytest.mark.parametrize(
    ("instr", "u"),
    [
        (Instruction.I(1), Ops.I),
        (Instruction.X(1), Ops.X),
        (Instruction.Y(1), Ops.Y),
        (Instruction.Z(1), Ops.Z),
        (Instruction.H(1), Ops.H),
        (Instruction.S(1), Ops.S),
        (Instruction.SDG(1), Ops.SDG),
        (Instruction.T(1), Ops.T),
        (Instruction.TDG(1), Ops.TDG),
        (Instruction.SX(1), Ops.SX),
        (Instruction.SXDG(1), Ops.SXDG),
        (Instruction.J(1, ANGLE_PI / 3), Ops.j(ANGLE_PI / 3)),
        (Instruction.P(1, ANGLE_PI / 3), Ops.p(ANGLE_PI / 3)),
        (Instruction.RX(1, ANGLE_PI / 3), Ops.rx(ANGLE_PI / 3)),
        (Instruction.RY(1, ANGLE_PI / 3), Ops.ry(ANGLE_PI / 3)),
        (Instruction.RZ(1, ANGLE_PI / 3), Ops.rz(ANGLE_PI / 3)),
        (Instruction.U(1, ANGLE_PI / 3, ANGLE_PI / 5, ANGLE_PI / 7), Ops.u(ANGLE_PI / 3, ANGLE_PI / 5, ANGLE_PI / 7)),
        (Instruction.CNOT(1, 2), Ops.CNOT),
        (Instruction.CY(1, 2), Ops.CY),
        (Instruction.CZ(1, 2), Ops.CZ),
        (Instruction.CH(1, 2), Ops.CH),
        (Instruction.CJ(1, 2, ANGLE_PI / 3), Ops.cj(ANGLE_PI / 3)),
        (Instruction.CP(1, 2, ANGLE_PI / 3), Ops.cp(ANGLE_PI / 3)),
        (Instruction.CRX(1, 2, ANGLE_PI / 3), Ops.crx(ANGLE_PI / 3)),
        (Instruction.CRY(1, 2, ANGLE_PI / 3), Ops.cry(ANGLE_PI / 3)),
        (Instruction.CRZ(1, 2, ANGLE_PI / 3), Ops.crz(ANGLE_PI / 3)),
        (
            Instruction.CU(1, 2, ANGLE_PI / 3, ANGLE_PI / 5, ANGLE_PI / 7, ANGLE_PI / 9),
            Ops.cu(ANGLE_PI / 3, ANGLE_PI / 5, ANGLE_PI / 7, ANGLE_PI / 9),
        ),
        (Instruction.RZZ(1, 2, ANGLE_PI / 3), Ops.rzz(ANGLE_PI / 3)),
        (Instruction.SWAP(1, 2), Ops.SWAP),
        (Instruction.CCX((1, 2), 3), Ops.CCX),
        (Instruction.CSWAP(1, (2, 3)), Ops.CSWAP),
    ],
)
def test_controlled_jcz_global_phase(
    instr: InstructionTypeWithoutM, u: npt.NDArray[np.complex128], fx_rng: Generator
) -> None:
    """Check that the J-∧z decomposition of `instr` keeps the global phase (#637).

    The statevector simulator ignores top-level `GPHASE` instructions,
    so a global phase cannot be observed by simulating the
    decomposition alone: it only becomes a relative phase, and thus
    observable, once the decomposition is controlled. We therefore
    control the decomposition with qubit 0 and compare the result,
    on a random input state, with the exact controlled gate
    `controlled(u)`, where `u` is the matrix of `instr` acting on
    qubits 1, 2, ...
    """
    n = int(np.log2(len(u))) + 1
    input_state = rand_state_vector(n, rng=fx_rng)
    state = Circuit(n, instr=insert_control(0, instruction_to_jcz(instr))).simulate(input_state=input_state).state
    assert isinstance(state, Statevector)
    assert np.allclose(state.flatten(), controlled(u) @ input_state)


def test_condinstr_to_jcz() -> None:
    with pytest.raises(NotImplementedError):
        next(instruction_to_jcz(Instruction.CONDINSTR({1}, (Instruction.H(0),))))


def _without_m(instrs: Iterable[InstructionType]) -> Iterator[InstructionTypeWithoutM]:
    """Narrow ``InstructionType`` to ``InstructionTypeWithoutM``."""
    for instr in instrs:
        assert instr.kind != InstructionKind.M
        yield instr


def circuit_with_measurements_without_discard(axis: Axis, ancilla_state: State = BasicStates.PLUS) -> Circuit:
    circuit = Circuit(3, ancillas=1, ancilla_state=ancilla_state)
    circuit.h(0).cnot(0, 1).ry(2, 0.3).cnot(3, 2)
    circuit.m(1, axis, discard=False)
    circuit.cnot(1, 2).rx(1, 0.4).swap(0, 1)
    circuit.condinstr({0}, [Instruction.X(2)])
    # With the swap, qubit 0 holds the former qubit 1, which is measured again.
    circuit.m(0, axis, discard=False)
    circuit.condinstr({1}, [Instruction.Z(3)])
    circuit.rz(0, 0.7).m(2, Axis.Z)
    return circuit


@pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
@pytest.mark.parametrize("outcome", [0, 1])
def test_measure_without_discard(fx_rng: Generator, axis: Axis, outcome: Outcome) -> None:
    circuit = Circuit(1).m(0, axis, discard=False)
    result = circuit.simulate(
        input_state=rand_state_vector(1, rng=fx_rng), branch_selector=ConstBranchSelector(outcome), rng=fx_rng
    )
    assert result.classical_measures == (outcome,)
    eigenstate = Statevector(data=Pauli.from_axis(axis).eigenstate(outcome))
    assert result.state.isclose(eigenstate)


def test_measure_without_discard_validation() -> None:
    circuit = Circuit(2).m(0, Axis.Z, discard=False)
    # The measured qubit can still be used, and its outcome can be used in domains.
    circuit.h(0).condinstr({0}, [Instruction.X(1)])
    circuit.m(0, Axis.Z)
    with pytest.raises(ValueError, match=r"Qubit 0 is not an active qubit."):
        circuit.h(0)
    assert repr(Instruction.M(0, Axis.X)) == "M(0, Axis.X)"
    assert repr(Instruction.M(0, Axis.X, discard=False)) == "M(0, Axis.X, discard=False)"


@pytest.mark.parametrize(("domain", "output"), [({0}, BasicStates.ZERO), ({1}, BasicStates.ONE)])
def test_domain_of_qubit_measured_twice(fx_rng: Generator, domain: set[int], output: State) -> None:
    # The two outcomes are 0 and 1: the domain tells them apart.
    circuit = Circuit(2).m(0, Axis.Z, discard=False).x(0).m(0, Axis.Z)
    circuit.condinstr(domain, [Instruction.X(1)])
    assert circuit.measurement_count == 2
    result = circuit.simulate(input_state=BasicStates.ZERO, rng=fx_rng)
    assert result.classical_measures == (0, 1)
    assert result.state.isclose(Statevector(data=output))


@pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
@pytest.mark.parametrize("outcome", [0, 1])
@pytest.mark.parametrize(
    "ancilla_state",
    [
        BasicStates.PLUS,
        BasicStates.MINUS,
        BasicStates.ZERO,
        BasicStates.ONE,
        BasicStates.PLUS_I,
        BasicStates.MINUS_I,
    ],
)
def test_transpile_discard(fx_rng: Generator, axis: Axis, outcome: Outcome, ancilla_state: State) -> None:
    circuit = circuit_with_measurements_without_discard(axis, ancilla_state)
    instructions = list(circuit.instruction)
    transpiled = circuit.transpile_discard()
    assert circuit.instruction == instructions
    assert all(instr.discard for instr in transpiled.instruction if instr.kind == InstructionKind.M)
    # Qubit 0 ends on the second new ancilla (5), qubit 1 on the first one (4), and qubit 3 stays in place:
    # a final swap restores the order of the output qubits.
    assert transpiled.instruction[-2:] == [Instruction.M(2, Axis.Z), Instruction.SWAP((3, 5))]

    input_state = rand_state_vector(3, rng=fx_rng)
    simulation = circuit.simulate(input_state=input_state, branch_selector=ConstBranchSelector(outcome), rng=fx_rng)
    simulation_test = transpiled.simulate(
        input_state=input_state, branch_selector=ConstBranchSelector(outcome), rng=fx_rng
    )
    assert simulation_test.classical_measures == simulation.classical_measures
    assert simulation_test.state.isclose(simulation.state)


def test_transpile_discard_reorders_outputs(fx_rng: Generator) -> None:
    # Example from https://github.com/TeamGraphix/graphix/pull/644#discussion_r4482277320
    input_state = rand_state_vector(3, rng=fx_rng)
    circuit = Circuit(3).m(0, Axis.Z, discard=False).m(2, Axis.Z, discard=False).m(0, Axis.Z, discard=False)
    for outcome in (0, 1):
        branch_selector = ConstBranchSelector(outcome)
        state = circuit.simulate(input_state=input_state, branch_selector=branch_selector, rng=fx_rng).state
        state_transpiled = (
            circuit.transpile_discard()
            .simulate(input_state=input_state, branch_selector=branch_selector, rng=fx_rng)
            .state
        )
        assert state_transpiled.isclose(state)


@pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
@pytest.mark.parametrize("outcome", [0, 1])
@pytest.mark.parametrize("transpile_swaps", [True, False])
def test_transpile_pattern_without_discard(
    fx_rng: Generator, axis: Axis, outcome: Outcome, transpile_swaps: bool
) -> None:
    circuit = circuit_with_measurements_without_discard(axis)
    pattern = circuit.transpile(transpile_swaps=transpile_swaps).pattern
    input_state = rand_state_vector(3, rng=fx_rng)
    state = circuit.simulate(input_state=input_state, branch_selector=ConstBranchSelector(outcome), rng=fx_rng).state
    state_mbqc = pattern.simulate(
        input_state=input_state, branch_selector=ConstBranchSelector(outcome), rng=fx_rng, optimized=False
    )
    assert state_mbqc.isclose(state)


def test_transpile_discard_without_measurements_without_discard(fx_rng: Generator) -> None:
    circuit = rand_circuit(3, 3, fx_rng)
    circuit.m(1, Axis.X)
    transpiled = circuit.transpile_discard()
    assert transpiled is not circuit
    assert transpiled.instruction == circuit.instruction
    # The copy has its own validator state.
    transpiled.h(0)
    assert len(transpiled.instruction) == len(circuit.instruction) + 1
    with pytest.raises(ValueError, match=r"Qubit 1 is not an active qubit."):
        transpiled.h(1)


def test_reorder_active_qubits_with_swaps() -> None:
    circuit = Circuit(4).m(1, Axis.Z)
    input_state = [BasicStates.ZERO, BasicStates.PLUS, BasicStates.ONE, BasicStates.PLUS_I]
    reordered = circuit.visit(InstructionVisitor(), copy=True).reorder_active_qubits_with_swaps([3, 0, 2])
    state = reordered.simulate(input_state=input_state, branch_selector=ConstBranchSelector(0)).state
    # The active qubits are 0, 2, 3: after the swaps, they hold the former qubits 3, 0, 2.
    assert state.isclose(Statevector(data=[BasicStates.PLUS_I, BasicStates.ZERO, BasicStates.ONE]))
    with pytest.raises(ValueError, match="not a permutation of the active qubits"):
        circuit.reorder_active_qubits_with_swaps([0, 1, 2])


def test_measure_without_discard_unsupported() -> None:
    circuit = Circuit(2).m(0, Axis.Z, discard=False)
    with pytest.raises(NotImplementedError, match="transpile_discard"):
        circuit.transpile_to_causalflow()
    with pytest.raises(NotImplementedError, match="transpile_discard"):
        circuit.transpile_condinstr()
    with pytest.raises(NotImplementedError):
        Circuit(1, ancillas=1, ancilla_state=PlanarState(Plane.XY, 0.3)).m(0, Axis.Z, discard=False).transpile_discard()


@pytest.mark.parametrize("axis", [Axis.X, Axis.Y, Axis.Z])
@pytest.mark.parametrize("outcome", [0, 1])
def test_transpile_to_qasm_gates_without_discard(fx_rng: Generator, axis: Axis, outcome: Outcome) -> None:
    circuit = Circuit(2).ry(0, 0.3).cnot(0, 1).m(0, axis, discard=False).rx(0, 0.4)
    input_state = rand_state_vector(2, rng=fx_rng)
    state = circuit.simulate(input_state=input_state, branch_selector=ConstBranchSelector(outcome), rng=fx_rng).state
    state_test = (
        circuit.transpile_to_qasm_gates()
        .simulate(input_state=input_state, branch_selector=ConstBranchSelector(outcome), rng=fx_rng)
        .state
    )
    assert state_test.isclose(state)


def test_measurement_count_after_transformations() -> None:
    circuit = Circuit(2, ancillas=1, ancilla_state=BasicStates.ZERO)
    circuit.m(0, Axis.Z, discard=False).swap(0, 1).m(1, Axis.X).cnot(0, 2)
    assert circuit.measurement_count == 2
    assert circuit.visit(InstructionVisitor(), copy=True).measurement_count == 2
    assert circuit.transpile_ancilla_state(BasicStates.PLUS).measurement_count == 2
    swapped = transpile_swaps(circuit.transpile_ancilla_state(BasicStates.PLUS), copy=False).circuit
    assert swapped.measurement_count == 2
    # The swap has been transpiled: the qubit measured with discard is now qubit 0.
    with pytest.raises(ValueError, match=r"Qubit 0 is not an active qubit."):
        swapped.h(0)


@pytest.mark.parametrize("outcome", [0, 1])
@pytest.mark.parametrize("transpile_swaps", [True, False])
def test_condinstr_after_swap(fx_rng: Generator, outcome: Outcome, transpile_swaps: bool) -> None:
    # Regression test for https://github.com/TeamGraphix/graphix/issues/640
    circuit = Circuit(2).swap(0, 1).m(0, Axis.Z).condinstr({0}, [Instruction.X(1)])
    pattern = circuit.transpile(transpile_swaps=transpile_swaps).pattern
    input_state = rand_state_vector(2, rng=fx_rng)
    state = circuit.simulate(input_state=input_state, branch_selector=ConstBranchSelector(outcome), rng=fx_rng).state
    state_mbqc = pattern.simulate(
        input_state=input_state, branch_selector=ConstBranchSelector(outcome), rng=fx_rng, optimized=False
    )
    assert state_mbqc.isclose(state)


@pytest.mark.parametrize("transpile_swaps", [True, False])
def test_condinstr_after_swap_reads_right_outcome(fx_rng: Generator, transpile_swaps: bool) -> None:
    # Regression test for https://github.com/TeamGraphix/graphix/issues/640: when both
    # qubits are measured, the domain must still refer to the first measurement
    # (outcome 1), not to the measurement of the qubit that had index 0 before the swap.
    circuit = Circuit(3).swap(0, 1).m(0, Axis.Z).m(1, Axis.Z).condinstr({0}, [Instruction.X(2)])
    input_state = [BasicStates.ZERO, BasicStates.ONE, BasicStates.ZERO]
    result = circuit.simulate(input_state=input_state, rng=fx_rng)
    assert result.classical_measures == (1, 0)
    assert result.state.isclose(Statevector(data=BasicStates.ONE))
    pattern = circuit.transpile(transpile_swaps=transpile_swaps).pattern
    state_mbqc = pattern.simulate(input_state=input_state, rng=fx_rng, optimized=False)
    assert state_mbqc.isclose(result.state)


def _check_transpile_condinstr(rng: Generator, circuit: Circuit, bits: Sequence[Outcome]) -> None:
    """Check that `circuit` and `circuit.transpile_condinstr()` give the same state, for the given outcomes."""
    measured = [instr.target for instr in circuit.instruction if instr.kind == InstructionKind.M]
    circuit_transpiled = circuit.transpile_condinstr()
    assert not any(instr.kind == InstructionKind.CONDINSTR for instr in circuit_transpiled.instruction)
    # A random input state is needed: with the default |+> input, X gates would have no effect.
    input_state = rand_state_vector(circuit.width, rng=rng)
    branch_selector = FixedBranchSelector(results=dict(zip(measured, bits, strict=True)))
    state = circuit.simulate(rng=rng, input_state=input_state, branch_selector=branch_selector).state
    state_transpiled = circuit_transpiled.simulate(
        rng=rng, input_state=input_state, branch_selector=branch_selector
    ).state
    assert state.isclose(state_transpiled)


def _check_transpile_condinstr_to_pattern(rng: Generator, circuit: Circuit, bits: Sequence[Outcome]) -> None:
    """Check that `circuit` and its transpilation to a pattern give the same state, for the given outcomes."""
    measured = [instr.target for instr in circuit.instruction if instr.kind == InstructionKind.M]
    transpile_result = circuit.transpile()
    input_state = rand_state_vector(circuit.width, rng=rng)
    state = circuit.simulate(
        rng=rng,
        input_state=input_state,
        branch_selector=FixedBranchSelector(results=dict(zip(measured, bits, strict=True))),
    ).state
    # The pattern is deterministic: the outcomes of the other measurements are irrelevant.
    branch_selector = FixedBranchSelector(
        results=dict(zip(transpile_result.classical_outputs, bits, strict=True)), default=ConstBranchSelector(0)
    )
    state_mbqc = transpile_result.pattern.simulate(
        # optimized=False, otherwise the FixedBranchSelector no longer applies
        rng=rng,
        input_state=input_state,
        branch_selector=branch_selector,
        optimized=False,
    )
    assert state_mbqc.isclose(state)


def _nested_condinstr_circuit(domains: Sequence[set[int]], axes: Sequence[Axis] | None = None) -> Circuit:
    """Return a circuit with nested conditional instructions of the given domains, outermost first.

    The bits are the outcomes of the measurements of the qubits ``1, 2, ...``. The innermost instruction
    is a rotation of qubit ``0``.
    """
    n_bits = 1 + max(max(domain, default=0) for domain in domains)
    axes = axes or [Axis.Z] * n_bits
    meas = [Instruction.M(i + 1, axis) for i, axis in enumerate(axes)]
    nested_instr: Instruction.CONDINSTR | Instruction.RX = Instruction.RX(0, 0.7)
    for domain in reversed(domains):
        nested_instr = Instruction.CONDINSTR(domain, (nested_instr,))
    return Circuit(n_bits + 1, [*meas, nested_instr])


NESTED_DOMAINS: tuple[list[set[int]], ...] = (
    [{0}, {1}],
    # The inner domain contains the qubit controlling the outer one (bit 1).
    [{1}, {0, 1, 2}],
    # The inner domain contains the holder of a two-qubit enclosing domain.
    [{1, 2}, {0, 1}],
    # The two inner conditions involve a negated holder.
    [{0}, {0, 1}, {1}],
    # Empty domains: the instructions are never applied.
    [{0}, set(), {1}],
)

BITS: list[Outcome] = [0, 1]


@pytest.mark.parametrize("domains", NESTED_DOMAINS)
def test_transpile_nested_condinstr(fx_rng: Generator, domains: list[set[int]]) -> None:
    circuit = _nested_condinstr_circuit(domains)
    for bits in itertools.product(BITS, repeat=circuit.width - 1):
        _check_transpile_condinstr(fx_rng, circuit, bits)


@pytest.mark.parametrize("domains", NESTED_DOMAINS)
def test_transpile_nested_condinstr_to_pattern(fx_rng: Generator, domains: list[set[int]]) -> None:
    circuit = _nested_condinstr_circuit(domains)
    for bits in itertools.product(BITS, repeat=circuit.width - 1):
        _check_transpile_condinstr_to_pattern(fx_rng, circuit, bits)


def _rand_nested_condinstr(rng: Generator, n_active: int, n_bits: int, depth: int) -> Instruction.CONDINSTR:
    """Return random nested conditional instructions (``depth`` levels) acting on qubits ``0..n_active-1``."""

    def rand_gate() -> InstructionTypeWithoutM:
        qubit = int(rng.integers(n_active))
        match int(rng.integers(5)):
            case 0:
                return Instruction.H(qubit)
            case 1:
                return Instruction.X(qubit)
            case 2:
                return Instruction.RX(qubit, rng.random() * 2 * ANGLE_PI)
            case 3:
                return Instruction.RZ(qubit, rng.random() * 2 * ANGLE_PI)
            case _:
                return Instruction.CNOT(qubit, (qubit + 1 + int(rng.integers(n_active - 1))) % n_active)

    domain = {int(bit) for bit in rng.permutation(n_bits)[: rng.integers(1, n_bits + 1)]}
    body: list[InstructionTypeWithoutM] = [rand_gate()]
    if depth > 1:
        body.append(_rand_nested_condinstr(rng, n_active, n_bits, depth - 1))
    body.append(rand_gate())
    return Instruction.CONDINSTR(domain, tuple(body))


def _rand_condinstr_circuit(rng: Generator, n_active: int, n_bits: int, depth: int) -> Circuit:
    """Return a random circuit with nested conditional instructions depending on ``n_bits`` random measurements."""
    axes = [Axis.X, Axis.Y, Axis.Z]
    # Entangle each qubit to be measured with an active qubit.
    entangle = [Instruction.CNOT(int(rng.integers(n_active)), n_active + i) for i in range(n_bits)]
    meas = [Instruction.M(n_active + i, axes[int(rng.integers(3))]) for i in range(n_bits)]
    nested_instr = _rand_nested_condinstr(rng, n_active, n_bits, depth)
    return Circuit(n_active + n_bits, [*entangle, *meas, nested_instr])


@pytest.mark.parametrize("depth", range(1, 5))
@pytest.mark.parametrize("jumps", range(1, 3))
def test_transpile_rand_nested_condinstr(fx_bg: PCG64, jumps: int, depth: int) -> None:
    rng = Generator(fx_bg.jumped(jumps))
    circuit = _rand_condinstr_circuit(rng, n_active=3, n_bits=4, depth=depth)
    for bits in itertools.product(BITS, repeat=4):
        _check_transpile_condinstr(rng, circuit, bits)


@pytest.mark.parametrize("depth", range(1, 4))
@pytest.mark.parametrize("jumps", range(1, 3))
def test_transpile_rand_nested_condinstr_to_pattern(fx_bg: PCG64, jumps: int, depth: int) -> None:
    rng = Generator(fx_bg.jumped(jumps))
    circuit = _rand_condinstr_circuit(rng, n_active=2, n_bits=3, depth=depth)
    for bits in itertools.product(BITS, repeat=3):
        _check_transpile_condinstr_to_pattern(rng, circuit, bits)
