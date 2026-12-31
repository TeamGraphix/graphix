from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from numpy.random import PCG64, Generator
from quimb.tensor import Tensor
from typing_extensions import override

from graphix.branch_selector import BranchSelector, FixedBranchSelector, RandomBranchSelector
from graphix.clifford import Clifford
from graphix.command import C, E, M, N, X, Z
from graphix.fundamentals import ANGLE_PI, Plane
from graphix.measurements import BlochMeasurement, Measurement
from graphix.ops import Ops
from graphix.pattern import Pattern
from graphix.random_objects import rand_circuit, rand_unit
from graphix.sim.statevec import Statevector
from graphix.sim.tensornet import MBQCTensorNet, gen_str
from graphix.states import BasicStates
from graphix.transpiler import Circuit

if TYPE_CHECKING:
    from collections.abc import Callable

    from graphix.measurements import Outcome


def random_op(sites: int, rng: Generator) -> npt.NDArray[np.complex128]:
    size = 2**sites
    return rng.normal(size=(size, size)).astype(np.float64) + 1j * rng.normal(size=(size, size)).astype(np.complex128)


CZ = Ops.CZ
plus = BasicStates.PLUS.to_statevector_numpy()


class RecordingBranchSelector(BranchSelector):
    """Branch selector that records the probabilities of outcome 0 computed by the backend."""

    def __init__(self, selector: BranchSelector) -> None:
        self.selector = selector
        self.probabilities: dict[int, float] = {}
        self.outcomes: dict[int, Outcome] = {}

    @override
    def measure(
        self, qubit: int, f_expectation0: Callable[[], float], rng: Generator | None = None, *, stacklevel: int = 1
    ) -> Outcome:
        assert qubit not in self.probabilities
        self.probabilities[qubit] = f_expectation0()
        self.outcomes[qubit] = self.selector.measure(
            qubit, lambda: self.probabilities[qubit], rng, stacklevel=stacklevel + 1
        )
        return self.outcomes[qubit]


def random_pattern(rng: Generator) -> Pattern:
    """Return a random pattern, which does not have a flow in general."""
    n = int(rng.integers(2, 7))
    pattern = Pattern(input_nodes=[0])
    pattern.extend(N(node) for node in range(1, n))
    pattern.extend(E(edge) for edge in itertools.combinations(range(n), 2) if rng.random() < 0.5)
    nodes = [int(node) for node in rng.permutation(n)]
    measured_count = int(rng.integers(1, n))

    def random_domain(nodes: list[int]) -> set[int]:
        return {node for node in nodes if rng.random() < 0.5}

    for i, node in enumerate(nodes):
        domains = random_domain(nodes[: min(i, measured_count)]), random_domain(nodes[: min(i, measured_count)])
        if rng.random() < 0.3:
            pattern.add(C(node, Clifford(int(rng.integers(24)))))
        if i < measured_count:
            # Half of the measurements are Pauli measurements.
            angle = float(rng.integers(4) / 2 if rng.random() < 0.5 else 2 * rng.random())
            plane = list(Plane)[rng.integers(3)]
            pattern.add(M(node, BlochMeasurement(angle, plane), *domains))
        else:
            pattern.extend([X(node, domains[0]), Z(node, domains[1])])
    return pattern


class TestTN:
    def test_add_node(self, fx_rng: Generator) -> None:
        node_index = int(fx_rng.integers(0, 1000))
        tn = MBQCTensorNet(branch_selector=RandomBranchSelector())

        tn.add_qubit(node_index)

        assert set(tn.tag_map.keys()) == {str(node_index), "Open"}
        assert (tn.tensors[0].data == plus).all()

    def test_add_nodes(self, fx_rng: Generator) -> None:
        node_index = list(map(int, fx_rng.integers(0, 1000, 20)))
        tn = MBQCTensorNet(branch_selector=RandomBranchSelector())

        tn.add_qubits(node_index)

        assert set(tn.tag_map.keys()) == {str(ind) for ind in node_index} | {"Open"}
        for tensor in tn.tensor_map.values():
            assert (tensor.data == plus).all()

    def test_entangle_nodes(self, fx_rng: Generator) -> None:
        random_vec = np.array([1.0, 1.0, 1.0, 1.0]).reshape(2, 2)
        circuit = Circuit(2)
        pattern = circuit.transpile().pattern
        pattern.add(E(nodes=(0, 1)))
        tn = pattern.simulate(backend="tensornetwork", graph_prep="sequential", rng=fx_rng)
        dummy_index = [gen_str() for _ in range(2)]
        for qubit_index, n in enumerate(tn._dangling):
            ind = tn._dangling[n]
            tids = tn._get_tids_from_inds(ind)
            tensor = tn.tensor_map[tids.popleft()]
            tensor.reindex({ind: dummy_index[qubit_index]}, inplace=True)

        random_vec_ts = Tensor(random_vec, dummy_index, ["random_vector"])
        tn.add_tensor(random_vec_ts)
        contracted = tn.contract()
        # reference
        contracted_ref = np.einsum("abcd, c, d, ab->", CZ.reshape(2, 2, 2, 2), plus, plus, random_vec)
        assert contracted == pytest.approx(contracted_ref)

    # def test_apply_one_site_operator(self, fx_rng: Generator) -> None:
    #     clifford = Clifford(fx_rng.integers(len(Clifford)))
    #     cmds: list[CommandType] = [
    #         X(node=0, domain={15}),
    #         Z(node=0, domain={15}),
    #         C(node=0, clifford=clifford),
    #     ]
    #     random_vec = fx_rng.normal(size=2)
    #
    #     circuit = Circuit(1)
    #     pattern = circuit.transpile().pattern
    #     pattern.results[15] = 1  # X&Z operator will be applied.
    #     for cmd in cmds:
    #         pattern.add(cmd)
    #     tn = pattern.simulate(backend="tensornetwork", rng=fx_rng)
    #     dummy_index = gen_str()
    #     ind = tn._dangling.pop("0")
    #     tensor = tn.tensor_map[tn._get_tids_from_inds(ind).popleft()]
    #     tensor.reindex({ind: dummy_index}, inplace=True)
    #     random_vec_ts = Tensor(random_vec, [dummy_index], ["random_vector"])
    #     tn.add_tensor(random_vec_ts)
    #     contracted = tn.contract()
    #
    #     # reference
    #     ops = [
    #         np.array([[0.0, 1.0], [1.0, 0.0]]),
    #         np.array([[1.0, 0.0], [0.0, -1.0]]),
    #         clifford.matrix,
    #     ]
    #     contracted_ref = np.einsum("i,ij,jk,kl,l", random_vec, ops[2], ops[1], ops[0], plus)
    #     assert contracted == pytest.approx(contracted_ref)

    def test_expectation_value1(self, fx_rng: Generator) -> None:
        circuit = Circuit(1)
        state = circuit.simulate().state
        pattern = circuit.transpile().pattern
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op1 = random_op(1, fx_rng)
        value1 = state.expectation_value(random_op1, [0])
        value2 = tn_mbqc.expectation_value(random_op1, [0])
        assert value1 == pytest.approx(value2)

    def test_expectation_value2(self, fx_rng: Generator) -> None:
        circuit = Circuit(2)
        state = circuit.simulate().state
        pattern = circuit.transpile().pattern
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op2 = random_op(2, fx_rng)
        input_list = [0, 1]
        for qargs in itertools.permutations(input_list):
            value1 = state.expectation_value(random_op2, list(qargs))
            value2 = tn_mbqc.expectation_value(random_op2, list(qargs))
            assert value1 == pytest.approx(value2)

    def test_expectation_value3(self, fx_rng: Generator) -> None:
        circuit = Circuit(3)
        state = circuit.simulate().state
        pattern = circuit.transpile().pattern
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op3 = random_op(3, fx_rng)
        input_list = [0, 1, 2]
        for qargs in itertools.permutations(input_list):
            value1 = state.expectation_value(random_op3, list(qargs))
            value2 = tn_mbqc.expectation_value(random_op3, list(qargs))
            assert value1 == pytest.approx(value2)

    def test_expectation_value3_sequential(self, fx_rng: Generator) -> None:
        circuit = Circuit(3)
        state = circuit.simulate().state
        pattern = circuit.transpile().pattern
        tn_mbqc = pattern.simulate(backend="tensornetwork", graph_prep="sequential", rng=fx_rng)
        random_op3 = random_op(3, fx_rng)
        input_list = [0, 1, 2]
        for qargs in itertools.permutations(input_list):
            value1 = state.expectation_value(random_op3, list(qargs))
            value2 = tn_mbqc.expectation_value(random_op3, list(qargs))
            assert value1 == pytest.approx(value2)

    def test_expectation_value3_subspace1(self, fx_rng: Generator) -> None:
        circuit = Circuit(3)
        state = circuit.simulate().state
        pattern = circuit.transpile().pattern
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op1 = random_op(1, fx_rng)
        input_list = [0, 1, 2]
        for qargs in itertools.permutations(input_list, 1):
            value1 = state.expectation_value(random_op1, list(qargs))
            value2 = tn_mbqc.expectation_value(random_op1, list(qargs))
            assert value1 == pytest.approx(value2)

    def test_expectation_value3_subspace2(self, fx_rng: Generator) -> None:
        circuit = Circuit(3)
        state = circuit.simulate().state
        pattern = circuit.transpile().pattern
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op2 = random_op(2, fx_rng)
        input_list = [0, 1, 2]
        for qargs in itertools.permutations(input_list, 2):
            value1 = state.expectation_value(random_op2, list(qargs))
            value2 = tn_mbqc.expectation_value(random_op2, list(qargs))
            assert value1 == pytest.approx(value2)

    def test_expectation_value3_subspace2_sequential(self, fx_rng: Generator) -> None:
        circuit = Circuit(3)
        state = circuit.simulate().state
        pattern = circuit.transpile().pattern
        tn_mbqc = pattern.simulate(backend="tensornetwork", graph_prep="sequential", rng=fx_rng)
        random_op2 = random_op(2, fx_rng)
        input_list = [0, 1, 2]
        for qargs in itertools.permutations(input_list, 2):
            value1 = state.expectation_value(random_op2, list(qargs))
            value2 = tn_mbqc.expectation_value(random_op2, list(qargs))
            assert value1 == pytest.approx(value2)

    def test_hadamard(self, fx_rng: Generator) -> None:
        circuit = Circuit(1)
        circuit.h(0)
        pattern = circuit.transpile().pattern
        pattern.standardize()
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op1 = random_op(1, fx_rng)
        value1 = state.expectation_value(random_op1, [0])
        value2 = tn_mbqc.expectation_value(random_op1, [0])
        assert value1 == pytest.approx(value2)

    def test_s(self, fx_rng: Generator) -> None:
        circuit = Circuit(1)
        circuit.s(0)
        pattern = circuit.transpile().pattern
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op1 = random_op(1, fx_rng)
        value1 = state.expectation_value(random_op1, [0])
        value2 = tn_mbqc.expectation_value(random_op1, [0])
        assert value1 == pytest.approx(value2)

    def test_x(self, fx_rng: Generator) -> None:
        circuit = Circuit(1)
        circuit.x(0)
        pattern = circuit.transpile().pattern
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op1 = random_op(1, fx_rng)
        value1 = state.expectation_value(random_op1, [0])
        value2 = tn_mbqc.expectation_value(random_op1, [0])
        assert value1 == pytest.approx(value2)

    def test_y(self, fx_rng: Generator) -> None:
        circuit = Circuit(1)
        circuit.y(0)
        pattern = circuit.transpile().pattern
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op1 = random_op(1, fx_rng)
        value1 = state.expectation_value(random_op1, [0])
        value2 = tn_mbqc.expectation_value(random_op1, [0])
        assert value1 == pytest.approx(value2)

    def test_z(self, fx_rng: Generator) -> None:
        circuit = Circuit(1)
        circuit.z(0)
        pattern = circuit.transpile().pattern
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op1 = random_op(1, fx_rng)
        value1 = state.expectation_value(random_op1, [0])
        value2 = tn_mbqc.expectation_value(random_op1, [0])
        assert value1 == pytest.approx(value2)

    def test_rx(self, fx_rng: Generator) -> None:
        theta = fx_rng.uniform() * 2 * ANGLE_PI
        circuit = Circuit(1)
        circuit.rx(0, theta)
        pattern = circuit.transpile().pattern
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op1 = random_op(1, fx_rng)
        value1 = state.expectation_value(random_op1, [0])
        value2 = tn_mbqc.expectation_value(random_op1, [0])
        assert value1 == pytest.approx(value2)

    def test_ry(self, fx_rng: Generator) -> None:
        theta = fx_rng.uniform() * 2 * ANGLE_PI
        circuit = Circuit(1)
        circuit.ry(0, theta)
        pattern = circuit.transpile().pattern
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op1 = random_op(1, fx_rng)
        value1 = state.expectation_value(random_op1, [0])
        value2 = tn_mbqc.expectation_value(random_op1, [0])
        assert value1 == pytest.approx(value2)

    def test_rz(self, fx_rng: Generator) -> None:
        theta = fx_rng.uniform() * 2 * ANGLE_PI
        circuit = Circuit(1)
        circuit.rz(0, theta)
        pattern = circuit.transpile().pattern
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op1 = random_op(1, fx_rng)
        value1 = state.expectation_value(random_op1, [0])
        value2 = tn_mbqc.expectation_value(random_op1, [0])
        assert value1 == pytest.approx(value2)

    def test_i(self, fx_rng: Generator) -> None:
        circuit = Circuit(1)
        circuit.i(0)
        pattern = circuit.transpile().pattern
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op1 = random_op(1, fx_rng)
        value1 = state.expectation_value(random_op1, [0])
        value2 = tn_mbqc.expectation_value(random_op1, [0])
        assert value1 == pytest.approx(value2)

    def test_cz(self, fx_rng: Generator) -> None:
        circuit = Circuit(2)
        circuit.cz(0, 1)
        pattern = circuit.transpile().pattern
        pattern.standardize()
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op2 = random_op(2, fx_rng)
        value1 = state.expectation_value(random_op2, [0, 1])
        value2 = tn_mbqc.expectation_value(random_op2, [0, 1])
        assert value1 == pytest.approx(value2)

    def test_cnot(self, fx_rng: Generator) -> None:
        circuit = Circuit(2)
        circuit.cnot(0, 1)
        pattern = circuit.transpile().pattern
        pattern.standardize()
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op2 = random_op(2, fx_rng)
        value1 = state.expectation_value(random_op2, [0, 1])
        value2 = tn_mbqc.expectation_value(random_op2, [0, 1])
        assert value1 == pytest.approx(value2)

    @pytest.mark.parametrize("jumps", range(1, 11))
    def test_ccx(self, fx_bg: PCG64, jumps: int, fx_rng: Generator) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        circuit = rand_circuit(4, 6, rng)
        circuit.ccx(0, 1, 2)
        pattern = circuit.transpile().pattern
        pattern.minimize_space()
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op3 = random_op(3, rng)
        value1 = state.expectation_value(random_op3, [0, 1, 2])
        value2 = tn_mbqc.expectation_value(random_op3, [0, 1, 2])
        assert value1 == pytest.approx(value2)

    @pytest.mark.parametrize("jumps", range(1, 11))
    def test_with_graphtrans(self, fx_bg: PCG64, jumps: int, fx_rng: Generator) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        circuit = rand_circuit(4, 6, rng)
        pattern = circuit.transpile().pattern
        pattern.standardize()
        pattern.shift_signals()
        pattern.infer_pauli_measurements()
        pattern.remove_pauli_measurements()
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op3 = random_op(3, rng)
        input_list = [0, 1, 2]
        for qargs in itertools.permutations(input_list):
            value1 = state.expectation_value(random_op3, list(qargs))
            value2 = tn_mbqc.expectation_value(random_op3, list(qargs))
            assert value1 == pytest.approx(value2)

    @pytest.mark.parametrize("jumps", range(1, 11))
    def test_with_graphtrans_sequential(self, fx_bg: PCG64, jumps: int, fx_rng: Generator) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        circuit = rand_circuit(4, 6, rng)
        pattern = circuit.transpile().pattern
        pattern = circuit.transpile().pattern
        pattern.standardize()
        pattern.shift_signals()
        pattern.infer_pauli_measurements()
        pattern.remove_pauli_measurements()
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", graph_prep="sequential", rng=fx_rng)
        random_op3 = random_op(3, rng)
        input_list = [0, 1, 2]
        for qargs in itertools.permutations(input_list):
            value1 = state.expectation_value(random_op3, list(qargs))
            value2 = tn_mbqc.expectation_value(random_op3, list(qargs))
            assert value1 == pytest.approx(value2)

    @pytest.mark.parametrize("jumps", range(1, 11))
    def test_coef_state(self, fx_bg: PCG64, jumps: int, fx_rng: Generator) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        circuit = rand_circuit(4, 2, rng)

        pattern = circuit.transpile().pattern
        pattern.standardize()
        pattern.shift_signals()
        statevec_ref = circuit.simulate().state

        tn = pattern.simulate("tensornetwork", rng=fx_rng)
        for number in range(len(statevec_ref.flatten())):
            coef_tn = tn.basis_coefficient(number)
            coef_sv = statevec_ref.flatten()[number]

            assert abs(coef_tn) == pytest.approx(abs(coef_sv))

    @pytest.mark.parametrize("nqubits", range(2, 6))
    @pytest.mark.parametrize("jumps", range(1, 6))
    def test_to_statevector(self, fx_bg: PCG64, nqubits: int, jumps: int, fx_rng: Generator) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        circuit = rand_circuit(nqubits, 3, rng)
        pattern = circuit.transpile().pattern
        pattern.standardize()
        pattern.shift_signals()
        statevec_ref = circuit.simulate().state

        tn = pattern.simulate("tensornetwork", rng=fx_rng)
        statevec_tn = tn.to_statevector()

        assert Statevector(data=statevec_tn).isclose(statevec_ref)

    @pytest.mark.parametrize("jumps", range(1, 11))
    def test_evolve(self, fx_bg: PCG64, jumps: int, fx_rng: Generator) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        circuit = rand_circuit(4, 6, rng)
        pattern = circuit.transpile().pattern
        pattern.standardize()
        pattern.shift_signals()
        pattern.infer_pauli_measurements()
        pattern.remove_pauli_measurements()
        state = circuit.simulate().state
        tn_mbqc = pattern.simulate(backend="tensornetwork", rng=fx_rng)
        random_op3 = rand_unit(2**3, rng)
        random_op3_exp = rand_unit(2**3, rng)

        state.evolve(random_op3, [0, 1, 2])
        tn_mbqc.evolve(random_op3, [0, 1, 2], decompose=False)

        expval_tn = tn_mbqc.expectation_value(random_op3_exp, [0, 1, 2])
        expval_ref = state.expectation_value(random_op3_exp, [0, 1, 2])

        assert expval_tn == pytest.approx(expval_ref)

    @pytest.mark.parametrize("graph_prep", ["parallel", "sequential"])
    @pytest.mark.parametrize("jumps", range(1, 51))
    def test_measurement_probabilities(self, fx_bg: PCG64, jumps: int, graph_prep: str) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        pattern = random_pattern(rng)
        ref_selector = RecordingBranchSelector(RandomBranchSelector())
        state_ref = pattern.copy().simulate(branch_selector=ref_selector, optimized=False, rng=rng)

        tn_selector = RecordingBranchSelector(FixedBranchSelector(ref_selector.outcomes))
        tn = pattern.simulate(
            backend="tensornetwork", graph_prep=graph_prep, branch_selector=tn_selector, optimized=False
        )

        assert tn_selector.probabilities == pytest.approx(ref_selector.probabilities)
        assert Statevector(data=tn.to_statevector()).isclose(state_ref)
        assert tn.norm() == pytest.approx(1)

    @pytest.mark.parametrize("graph_prep", ["parallel", "sequential"])
    def test_deterministic_outcomes(self, graph_prep: str, fx_rng: Generator) -> None:
        # Node 0 is isolated and in the state |+>. Node 2 is projected onto an
        # eigenstate of Z, which depends on the outcome of node 1.
        pattern = Pattern(
            cmds=[N(0), N(1), N(2), E((1, 2)), M(0), M(1), M(2, Measurement.Z)],
        )
        for _ in range(10):
            selector = RecordingBranchSelector(RandomBranchSelector())
            pattern.simulate(
                backend="tensornetwork",
                graph_prep=graph_prep,
                branch_selector=selector,
                optimized=False,
                rng=fx_rng,
            )
            assert selector.outcomes[0] == 0
            assert selector.outcomes[2] == selector.outcomes[1]

    @pytest.mark.parametrize("graph_prep", ["parallel", "sequential"])
    @pytest.mark.parametrize("optimized", [False, True])
    def test_no_contraction_with_flow(
        self, fx_bg: PCG64, graph_prep: str, optimized: bool, monkeypatch: pytest.MonkeyPatch, fx_rng: Generator
    ) -> None:
        def fail(_self: MBQCTensorNet, _node: int) -> None:
            pytest.fail("Unexpected contraction")

        monkeypatch.setattr(MBQCTensorNet, "_reduced_density_matrix", fail)
        pattern = rand_circuit(10, 5, Generator(fx_bg)).transpile().pattern
        pattern.simulate(backend="tensornetwork", graph_prep=graph_prep, optimized=optimized, rng=fx_rng)
