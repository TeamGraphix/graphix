"""Gate-to-MBQC transpiler.

accepts desired gate operations and transpile into MBQC measurement patterns.

"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Generic, SupportsFloat, TypeVar, assert_never, overload

import networkx as nx

# override introduced in Python 3.12
from typing_extensions import override

from graphix import Instruction, command, parameter
from graphix.branch_selector import BranchSelector, RandomBranchSelector
from graphix.flow.core import CausalFlow, _corrections_to_partial_order_layers
from graphix.fundamentals import ANGLE_PI, Axis
from graphix.instruction import InstructionKind, InstructionVisitor
from graphix.measurements import BlochMeasurement, Measurement, Outcome, PauliMeasurement
from graphix.opengraph import OpenGraph
from graphix.ops import Ops
from graphix.parameter import InplaceParameterizable
from graphix.pattern import Pattern
from graphix.pauli import Pauli
from graphix.sim.base_backend import DenseStateBackend, NodeIndex
from graphix.sim.density_matrix import DensityMatrixBackend
from graphix.sim.statevec import Statevector, StatevectorBackend
from graphix.states import BasicStates
from graphix.utils import extract_qubits

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from collections.abc import Set as AbstractSet
    from typing import Literal, Self

    from numpy.random import Generator

    from graphix.command import Node
    from graphix.fundamentals import ParameterizedAngle
    from graphix.instruction import (
        InstructionType,
        InstructionTypeWithControl,
        InstructionTypeWithoutCONDINSTR,
        InstructionTypeWithoutM,
    )
    from graphix.parameter import ExpressionOrSupportsFloat, Parameter
    from graphix.pattern import Pattern
    from graphix.sim import Data
    from graphix.sim.base_backend import DenseState, Matrix
    from graphix.sim.density_matrix import DensityMatrix
    from graphix.states import PlanarState, State

    _BuiltinDenseStateBackend = DensityMatrixBackend | StatevectorBackend
    _DenseStateBackendLiteral = Literal["statevector", "densitymatrix"]

_DenseStateT = TypeVar("_DenseStateT", bound="DenseState")


@dataclass(frozen=True, slots=True)
class TranspiledPattern:
    """A transpiled pattern."""

    pattern: Pattern

    classical_outputs: tuple[Node, ...]
    """Nodes measured with circuit measurements, in the order of the gates."""


@dataclass(frozen=True, slots=True)
class TranspiledFlow:
    """A transpiled causal flow."""

    flow: CausalFlow[BlochMeasurement]

    classical_outputs: dict[int, command.M]
    """M commands for nodes measured with circuit measurements."""

    def to_pattern(self) -> TranspiledPattern:
        """Return the transpiled pattern."""
        pattern = self.flow.to_standardizedpattern().to_space_optimal_pattern()
        pattern.extend(self.classical_outputs.values())
        return TranspiledPattern(pattern, tuple(self.classical_outputs.keys()))


@dataclass(frozen=True)
class SimulateResult(Generic[_DenseStateT]):
    """
    Result of a circuit simulation.

    state : _DenseStateT
        State representation of the simulation output.
    classical_measures : tuple[int,...]
        Results of classical measurements.
    """

    state: _DenseStateT  # mypy rejects covariant types as dataclass parameters as of Python 3.13
    classical_measures: tuple[int, ...]


@dataclass
class _MapAngleVisitor(InstructionVisitor):
    f: Callable[[ParameterizedAngle], ParameterizedAngle]

    @override
    def visit_angle(self, angle: ParameterizedAngle) -> ParameterizedAngle:
        return self.f(angle)


class _InstructionValidatorVisitor(InstructionVisitor):
    """Instruction visitor that validates operations on active qubits."""

    output_kind: dict[int, OutputKind]
    measurement_count: int
    """Number of measurements so far: the next measurement writes the bit of this index."""

    def __init__(self, nqubit: int) -> None:
        self.output_kind = dict.fromkeys(range(nqubit), OutputKind.Qubit)
        self.measurement_count = 0

    @override
    def visit_qubit(self, qubit: int) -> int:
        if self.output_kind.get(qubit) is not OutputKind.Qubit:
            raise ValueError(f"Qubit {qubit} is not an active qubit.")
        return qubit

    @override
    def visit_domain(self, domain: set[int]) -> set[int]:
        for bit in domain:
            if not 0 <= bit < self.measurement_count:
                raise ValueError(f"Bit {bit} has not been measured.")
        return domain


class Circuit(InplaceParameterizable):
    """Quantum circuit.

    Stores a sequence of gate operations. Supports transpilation into
    measurement-based quantum computing (MBQC) measurement patterns and
    state vector simulation.

    Each measurement writes its outcome to a classical bit: the outcome
    of the first measurement of the circuit is bit 0, the outcome of the
    second measurement is bit 1, etc. The domains of conditional
    instructions refer to these bits.

    Attributes
    ----------
    width : int
        Number of logical qubits in the gate network.
    instruction : list of InstructionType
        Sequence of gate instructions applied to the circuit.
    ancillas : int
        Number of ancilla qubits.
    ancilla_state : State
        Initial state of the ancilla qubits.
    """

    instruction: list[InstructionType]

    def __init__(
        self,
        width: int,
        instr: Iterable[InstructionType] | None = None,
        *,
        ancillas: int = 0,
        ancilla_state: State = BasicStates.PLUS,
    ) -> None:
        """Initialize a circuit.

        Parameters
        ----------
        width : int
            Number of logical qubits in the gate network.
        instr : Iterable[InstructionType] or None, optional
            Initial sequence of instructions to add to the circuit. If
            ``None``, no instructions are added.
        ancillas : int, default=0
            Number of ancilla qubits.
        ancilla_state : State, default=BasicStates.PLUS
            Initial state assigned to the ancilla qubits.

        Notes
        -----
        Circuit simulation is supported for any ``ancilla_state``. However,
        transpilation to a measurement pattern is currently supported only when
        ``ancilla_state`` is a member of ``BasicStates``.
        """
        self.width = width
        self.ancillas = ancillas
        self.ancilla_state = ancilla_state
        self.instruction = []
        self._visitor = _InstructionValidatorVisitor(width + ancillas)
        if instr is not None:
            self.extend(instr)

    def _tuple(self) -> tuple[int, int, State, list[InstructionType]]:
        return (self.width, self.ancillas, self.ancilla_state, self.instruction)

    def __eq__(self, other: object, /) -> bool:
        """Check equality between two circuits."""
        return isinstance(other, Circuit) and self._tuple() == other._tuple()

    @property
    def nqubit(self) -> int:
        """Total number of qubits in the circuit.

        It includes logical and ancilla qubits, whether they are active or not.
        """
        return self.width + self.ancillas

    @property
    def measurement_count(self) -> int:
        """Number of measurements in the circuit, that is to say, the number of classical bits."""
        return self._visitor.measurement_count

    def add(self, instr: InstructionType) -> Self:
        """Add an instruction to the circuit."""
        self.instruction.append(instr.visit(self._visitor))
        if instr.kind == InstructionKind.M:
            self._visitor.measurement_count += 1
            if instr.discard:
                self._visitor.output_kind[instr.target] = OutputKind.Bit
        return self

    def extend(self, instrs: Iterable[InstructionType]) -> Self:
        """Add instructions to the circuit."""
        for instr in instrs:
            self.add(instr)
        return self

    def __repr__(self) -> str:
        """Return a representation of the Circuit."""
        return f"Circuit(width={self.width}, instr={self.instruction}, ancillas={self.ancillas}, ancilla_state={self.ancilla_state!r})"

    def cnot(self, control: int, target: int) -> Self:
        """Apply a CNOT gate.

        See :class:`~graphix.instruction.CNOT` for more information.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        """
        return self.add(Instruction.CNOT(control=control, target=target))

    @overload
    def swap(self, targets: tuple[int, int]) -> Self: ...

    @overload
    def swap(self, target1: int, target2: int, /) -> Self: ...

    def swap(self, targets: tuple[int, int] | int, *others: int) -> Self:
        """Apply a SWAP gate.

        See :class:`~graphix.instruction.SWAP` for more information.

        Notes
        -----
        This method can be called either with a single ``targets`` argument containing a pair of qubits, or with the two qubits passed as separate arguments.

        Parameters
        ----------
        targets : tuple[int, int]
            Indices of the two target qubits.
        """
        target1, target2 = extract_qubits((targets, others), (0, 0))
        return self.add(Instruction.SWAP(targets=(target1, target2)))

    def cz(self, control: int, target: int) -> Self:
        """Apply a CZ gate.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        """
        return self.add(Instruction.CZ(control, target))

    def h(self, target: int) -> Self:
        """Apply a Hadamard gate.

        See :class:`~graphix.instruction.H` for more information.

        Parameters
        ----------
        target : int
            target qubit
        """
        return self.add(Instruction.H(target=target))

    def s(self, target: int) -> Self:
        """Apply an S gate.

        See :class:`~graphix.instruction.S` for more information.

        Parameters
        ----------
        target : int
            target qubit
        """
        return self.add(Instruction.S(target=target))

    def x(self, target: int) -> Self:
        """Apply a Pauli X gate.

        See :class:`~graphix.instruction.X` for more information.

        Parameters
        ----------
        target : int
            target qubit
        """
        return self.add(Instruction.X(target=target))

    def y(self, target: int) -> Self:
        """Apply a Pauli Y gate.

        See :class:`~graphix.instruction.Y` for more information.

        Parameters
        ----------
        target : int
            target qubit
        """
        return self.add(Instruction.Y(target=target))

    def z(self, target: int) -> Self:
        """Apply a Pauli Z gate.

        See :class:`~graphix.instruction.Z` for more information.

        Parameters
        ----------
        target : int
            target qubit
        """
        return self.add(Instruction.Z(target=target))

    def rx(self, target: int, angle: ParameterizedAngle) -> Self:
        """Apply an X rotation gate.

        See :class:`~graphix.instruction.RX` for more information.

        Parameters
        ----------
        target : int
            target qubit
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(Instruction.RX(target=target, angle=angle))

    def ry(self, target: int, angle: ParameterizedAngle) -> Self:
        """Apply a Y rotation gate.

        See :class:`~graphix.instruction.RY` for more information.

        Parameters
        ----------
        target : int
            target qubit
        angle : ParameterizedAngle
            angle in units of π
        """
        return self.add(Instruction.RY(target=target, angle=angle))

    def rz(self, target: int, angle: ParameterizedAngle) -> Self:
        """Apply a Z rotation gate.

        See :class:`~graphix.instruction.RZ` for more information.

        Parameters
        ----------
        target : int
            target qubit
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(Instruction.RZ(target=target, angle=angle))

    def j(self, target: int, angle: ParameterizedAngle) -> Self:
        """Apply a J rotation gate.

        See :class:`~graphix.instruction.J` for more information.

        Parameters
        ----------
        target : int
            target qubit
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(Instruction.J(target=target, angle=angle))

    def r(self, target: int, axis: Axis, angle: ParameterizedAngle) -> Self:
        """Apply a rotation gate on the given axis.

        Parameters
        ----------
        target : int
            target qubit
        axis : Axis
            rotation axis
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        match axis:
            case Axis.X:
                self.rx(target, angle)
            case Axis.Y:
                self.ry(target, angle)
            case Axis.Z:
                self.rz(target, angle)
            case _:
                assert_never(axis)
        return self

    def rzz(self, control: int, target: int, angle: ParameterizedAngle) -> Self:
        r"""Apply a ZZ-rotation gate.

        Equivalent to the sequence
        CNOT(control, target),
        Rz(target, angle),
        CNOT(control, target)

        and realizes rotation expressed by
        :math:`e^{-i \frac{\theta}{2} Z_c Z_t}`.

        See :class:`~graphix.instruction.RZZ` for more information.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(Instruction.RZZ(control=control, target=target, angle=angle))

    @overload
    def ccx(self, controls: tuple[int, int], target: int) -> Self: ...

    @overload
    def ccx(self, control1: int, control2: int, target: int, /) -> Self: ...

    def ccx(self, controls: tuple[int, int] | int, target: int, *others: int) -> Self:
        r"""Apply a CCX (Toffoli) gate.

        See :class:`~graphix.instruction.CCX` for more information.

        Notes
        -----
        This method can be called either with a single ``controls`` argument containing a pair of qubits, or with the two qubits passed as separate arguments.

        Parameters
        ----------
        controls : tuple[int, int]
            Indices of the two control qubits.
        target : int
            Index of the target qubit.
        """
        control1, control2, target = extract_qubits((controls, target, others), (0, 0, 0))
        return self.add(Instruction.CCX(controls=(control1, control2), target=target))

    def i(self, target: int) -> Self:
        """Apply an identity (teleportation) gate.

        See :class:`~graphix.instruction.I` for more information.

        Parameters
        ----------
        target : int
            target qubit
        """
        return self.add(Instruction.I(target=target))

    def m(self, target: int, axis: Axis, *, discard: bool = True) -> Self:
        """Measure a quantum qubit.

        If ``discard`` is ``True`` (the default), the measured qubit cannot be used afterwards.
        The outcome is written to the next classical bit (see :class:`Circuit`).

        See :class:`~graphix.instruction.M` for more information.

        Parameters
        ----------
        target : int
            target qubit
        axis : Axis
            measurement basis
        discard : bool, optional
            If ``False``, the qubit remains active after the measurement, in the eigenstate corresponding to the outcome.
        """
        return self.add(Instruction.M(target=target, axis=axis, discard=discard))

    def sdg(self, target: int) -> Self:
        """Apply an SDG gate.

        See :class:`~graphix.instruction.SDG` for more information.

        Parameters
        ----------
        target : int
            target qubit
        """
        return self.add(Instruction.SDG(target=target))

    def t(self, target: int) -> Self:
        """Apply a T gate.

        See :class:`~graphix.instruction.T` for more information.

        Parameters
        ----------
        target : int
            target qubit
        """
        return self.add(Instruction.T(target=target))

    def tdg(self, target: int) -> Self:
        """Apply a TDG gate.

        See :class:`~graphix.instruction.TDG` for more information.

        Parameters
        ----------
        target : int
            target qubit
        """
        return self.add(Instruction.TDG(target=target))

    def sx(self, target: int) -> Self:
        """Apply an SX gate.

        See :class:`~graphix.instruction.SX` for more information.

        Parameters
        ----------
        target : int
            target qubit
        """
        return self.add(Instruction.SX(target=target))

    def sxdg(self, target: int) -> Self:
        """Apply an SXDG gate.

        See :class:`~graphix.instruction.SXDG` for more information.

        Parameters
        ----------
        target : int
            target qubit
        """
        return self.add(Instruction.SXDG(target=target))

    def cy(self, control: int, target: int) -> Self:
        """Apply a Controlled-Y gate.

        See :class:`~graphix.instruction.CY` for more information.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        """
        return self.add(Instruction.CY(control=control, target=target))

    def ch(self, control: int, target: int) -> Self:
        """Apply a Controlled-H gate.

        See :class:`~graphix.instruction.CH` for more information.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        """
        return self.add(Instruction.CH(control=control, target=target))

    def p(self, target: int, angle: ParameterizedAngle) -> Self:
        """Apply a Phase rotation gate.

        See :class:`~graphix.instruction.P` for more information.

        Parameters
        ----------
        target : int
            target qubit
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(Instruction.P(target=target, angle=angle))

    def u(self, target: int, theta: ParameterizedAngle, phi: ParameterizedAngle, lambda_: ParameterizedAngle) -> Self:
        """Apply a universal single-qubit gate.

        See :class:`~graphix.instruction.U` for more information.

        Parameters
        ----------
        target : int
            target qubit
        theta : ParameterizedAngle
            rotation angle in units of π
        phi : ParameterizedAngle
            rotation angle in units of π
        lambda_ : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(Instruction.U(target=target, theta=theta, phi=phi, lambda_=lambda_))

    def cj(self, control: int, target: int, angle: ParameterizedAngle) -> Self:
        """Apply a controlled-J rotation gate.

        See :class:`~graphix.instruction.CJ` for more information.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(Instruction.CJ(control=control, target=target, angle=angle))

    def cp(self, control: int, target: int, angle: ParameterizedAngle) -> Self:
        """Apply a controlled-P rotation gate.

        See :class:`~graphix.instruction.CP` for more information.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(Instruction.CP(control=control, target=target, angle=angle))

    def crx(self, control: int, target: int, angle: ParameterizedAngle) -> Self:
        """Apply an controlled-X rotation gate.

        See :class:`~graphix.instruction.CRX` for more information.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(Instruction.CRX(control=control, target=target, angle=angle))

    def cry(self, control: int, target: int, angle: ParameterizedAngle) -> Self:
        """Apply a controlled-Y rotation gate.

        See :class:`~graphix.instruction.CRY` for more information.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        angle : ParameterizedAngle
            angle in units of π
        """
        return self.add(Instruction.CRY(control=control, target=target, angle=angle))

    def crz(self, control: int, target: int, angle: ParameterizedAngle) -> Self:
        """Apply a controlled-Z rotation gate.

        See :class:`~graphix.instruction.CRZ` for more information.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(Instruction.CRZ(control=control, target=target, angle=angle))

    def cr(self, control: int, target: int, axis: Axis, angle: ParameterizedAngle) -> Self:
        """Apply a controlled-rotation gate on the given axis.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        axis : Axis
            rotation axis
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        match axis:
            case Axis.X:
                self.crx(control, target, angle)
            case Axis.Y:
                self.cry(control, target, angle)
            case Axis.Z:
                self.crz(control, target, angle)
            case _:
                assert_never(axis)
        return self

    def cu(
        self,
        control: int,
        target: int,
        theta: ParameterizedAngle,
        phi: ParameterizedAngle,
        lambda_: ParameterizedAngle,
        gamma: ParameterizedAngle,
    ) -> Self:
        """Apply a controlled-U gate.

        See :class:`~graphix.instruction.CU` for more information.

        Parameters
        ----------
        control : int
            control qubit
        target : int
            target qubit
        theta : ParameterizedAngle
            rotation angle in units of π
        phi : ParameterizedAngle
            rotation angle in units of π
        lambda_ : ParameterizedAngle
            rotation angle in units of π
        gamma : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(
            Instruction.CU(control=control, target=target, theta=theta, phi=phi, lambda_=lambda_, gamma=gamma)
        )

    @overload
    def cswap(self, control: int, targets: tuple[int, int]) -> Self: ...

    @overload
    def cswap(self, control: int, target1: int, target2: int, /) -> Self: ...

    def cswap(self, control: int, targets: tuple[int, int] | int, *others: int) -> Self:
        """Apply a CSWAP gate.

        See :class:`~graphix.instruction.CSWAP` for more information.

        Notes
        -----
        This method can be called either with a single ``targets`` argument containing a pair of qubits, or with the two qubits passed as separate arguments.

        Parameters
        ----------
        control : int
            Index of the control qubit.
        targets : tuple[int, int]
            Indices of the two target qubits.
        """
        target1, target2 = extract_qubits((targets, others), (0, 0))
        return self.add(Instruction.CSWAP(control=control, targets=(target1, target2)))

    def gphase(self, angle: ParameterizedAngle) -> Self:
        r"""Apply a global phase.

        See :class:`~graphix.instruction.GPHASE` for more information.

        Parameters
        ----------
        angle : ParameterizedAngle
            rotation angle in units of π
        """
        return self.add(Instruction.GPHASE(angle))

    def condinstr(self, domain: AbstractSet[int], instrs: Iterable[InstructionTypeWithoutM]) -> Self:
        """Apply a conditional sequence of gates.

        Parameters
        ----------
        domain : AbstractSet[int]
            Indices of the classical bits whose values determine the condition
            (the bit ``i`` is the outcome of the ``i``-th measurement of the circuit).
        instrs : Iterable[InstructionTypeWithoutM]
            Sequence of instructions to apply conditionally.

        Notes
        -----
        .. The instruction sequence is applied when the XOR of the bits in ``domain`` evaluates to ``1``.

        .. Conditional measurements are not well defined since they would result in circuits with an indeterminate number of qubits. Therefore, the parameter ``instrs`` cannot contain instances of `Instruction.M`. This is statically ensured by the type checker.
        """
        return self.add(Instruction.CONDINSTR(set(domain), tuple(instrs)))

    def transpile_to_causalflow(self) -> TranspiledFlow:
        """Transpile a circuit via J-∧z decomposition to a causal flow.

        Parameters
        ----------
            self: the circuit to transpile.

        Returns
        -------
            the result of the transpilation: a causal flow and classical outputs.

        Raises
        ------
        NotImplementedError
            If the circuit contains measurements without discard. These
            measurements can be removed with :meth:`transpile_discard`, which
            :meth:`transpile` calls automatically.
        """
        if _has_measurements_without_discard(self):
            raise NotImplementedError(
                "Direct transpilation of measurements without discard is not supported. First remove them with `transpile_discard`."
            )
        n_nodes = self.nqubit
        indices: list[int | None] = list(range(n_nodes))
        measurements: dict[int, BlochMeasurement] = {}
        classical_outputs: dict[int, command.M] = {}
        inputs = list(range(self.width))
        graph: nx.Graph[int] = nx.empty_graph(n_nodes)
        x_corrections: dict[int, set[int]] = {}

        circuit = self.transpile_ancilla_state(BasicStates.PLUS) if self.ancillas else self

        circuit = (
            circuit.transpile_condinstr()
            if any(instr.kind == InstructionKind.CONDINSTR for instr in circuit.instruction)
            else circuit
        )

        instructions = circuit.instruction

        for instr in instructions:
            if instr.kind == InstructionKind.M:
                target = indices[instr.target]
                if target is None:
                    raise RuntimeError("Ill-formed circuit")
                classical_outputs[target] = command.M(target, PauliMeasurement(instr.axis))
                indices[instr.target] = None
                continue
            for decomposed in instruction_to_jcz(instr):
                match decomposed.kind:
                    case InstructionKind.J:
                        target = indices[decomposed.target]
                        if target is None:
                            raise RuntimeError("Ill-formed circuit")
                        graph.add_edge(target, n_nodes)  # Also adds nodes
                        measurements[target] = Measurement.XY(normalize_angle(-decomposed.angle))
                        indices[decomposed.target] = n_nodes
                        x_corrections[target] = {n_nodes}  # X correction on ancilla
                        n_nodes += 1
                        continue
                    case InstructionKind.CZ:
                        i0, i1 = indices[decomposed.control], indices[decomposed.target]
                        if i0 is None or i1 is None:
                            raise RuntimeError("Ill-formed circuit")
                        # If edge exists, remove it; else, add it
                        if graph.has_edge(i0, i1):
                            graph.remove_edge(i0, i1)
                        else:
                            graph.add_edge(i0, i1)
                        continue
                    case InstructionKind.GPHASE:
                        # Global phase is currently ignored
                        pass
                    case _:
                        assert_never(decomposed.kind)
        outputs = [i for i in indices if i is not None]
        outputs.extend(classical_outputs.keys())  # Necessary for flow-finding step
        og = OpenGraph(
            graph=graph,
            input_nodes=inputs,
            output_nodes=outputs,
            measurements=measurements,
        )
        z_corrections: dict[int, set[int]] = {}
        for node, correctors in x_corrections.items():
            z_targets = og.neighbors(correctors) - {node}
            if z_targets:
                z_corrections[node] = z_targets
        partial_order_layers = _corrections_to_partial_order_layers(og, x_corrections, z_corrections)
        f: CausalFlow[BlochMeasurement] = CausalFlow(og, x_corrections, partial_order_layers)
        return TranspiledFlow(f, classical_outputs)

    def transpile(self, *, transpile_swaps: bool = True) -> TranspiledPattern:
        """Transpile a circuit via J-∧z decomposition to a pattern.

        Parameters
        ----------
        transpile_swaps: bool, optional
            If ``True`` (the default), SWAP gates are eliminated by switching the qubits.
            If ``False``, SWAP gates are transpiled into a sequence of three CNOT gates.

        Returns
        -------
        TranspiledPattern
            The result of the transpilation: a pattern and classical outputs.
        """
        if _has_measurements_without_discard(self):
            return self.transpile_discard().transpile(transpile_swaps=transpile_swaps)
        if not transpile_swaps:
            return self.transpile_to_causalflow().to_pattern()
        swap = _transpile_swaps(self, copy=True)
        result = swap.circuit.transpile_to_causalflow().to_pattern()
        result.pattern.reorder_output_nodes(swap.swap_output_nodes(result.pattern.output_nodes))
        classical_outputs = swap.swap_classical_outputs(result.classical_outputs)
        return TranspiledPattern(result.pattern, classical_outputs)

    @overload
    def simulate(
        self,
        backend: StatevectorBackend | Literal["statevector"] = ...,
        input_state: Data | None = None,
        branch_selector: BranchSelector | None = None,
        rng: Generator | None = None,
        *,
        stacklevel: int = 1,
    ) -> SimulateResult[Statevector]: ...

    @overload
    def simulate(
        self,
        backend: DensityMatrixBackend | Literal["densitymatrix"],
        input_state: Data | None = None,
        branch_selector: BranchSelector | None = None,
        rng: Generator | None = None,
        *,
        stacklevel: int = 1,
    ) -> SimulateResult[DensityMatrix]: ...

    @overload
    def simulate(
        self,
        backend: DenseStateBackend[_DenseStateT],
        input_state: Data | None = None,
        branch_selector: BranchSelector | None = None,
        rng: Generator | None = None,
        *,
        stacklevel: int = 1,
    ) -> SimulateResult[_DenseStateT]: ...

    def simulate(
        self,
        backend: DenseStateBackend[_DenseStateT] | _DenseStateBackendLiteral = "statevector",
        input_state: Data | None = None,
        branch_selector: BranchSelector | None = None,
        rng: Generator | None = None,
        *,
        stacklevel: int = 1,
    ) -> SimulateResult[_DenseStateT] | SimulateResult[_DenseStateT | Statevector | DensityMatrix]:
        # `SimulateResult` is not covariant in `_DenseStateT` so `SimulateResult[_DenseStateT]` is not a subtype of `SimulateResult[_DenseStateT | Statevector | DensityMatrix]`
        r"""Simulate the gate sequence with a backend and input state of choice.

        By default, this method uses the statevector backend and initializes the register to :math:`|+\rangle^{\otimes n}`.

        Parameters
        ----------
        input_state : Data
        backend: :class:`graphix.sim.base_backend.DenseStateBackend[_DenseStateT]`, 'statevector', or 'densitymatrix'
            Simulator backend to use. Optional, defaults to "statevector".
        branch_selector: :class:`graphix.branch_selector.BranchSelector`
            branch selector for measures (default: :class:`RandomBranchSelector`). It cannot be specified if ``backend`` is already instantiated.
        rng: Generator, optional
            Random-number generator for measurements.
            This generator is used only in case of random branch selection
            (see :class:`RandomBranchSelector`).

        Returns
        -------
        result : :class:`SimulateResult`
            output state of the statevector simulation and results of classical measures.
        """
        _backend = _initialize_backend(backend, branch_selector, self.nqubit)

        if input_state is None:
            _backend.add_nodes(range(self.width))
        else:
            _backend.add_nodes(range(self.width), input_state)
        if self.ancillas:
            _backend.add_nodes(range(self.width, self.nqubit), self.ancilla_state)

        classical_measures: list[Outcome] = []

        # Modifies in place `_backend` and `classical_measures`
        simulate_instructions(self.instruction, _backend, rng, classical_measures, stacklevel=stacklevel + 1)
        # `backend.measure` removes the measured node from `node_index`, and a qubit
        # measured without discard is then re-added by `add_nodes` at the *end* of
        # `node_index`. The state is therefore no longer ordered by qubit index:
        # permute it back so that the returned state is ordered as if the qubit had
        # never been measured. This is a no-op for circuits that only discard.
        output_nodes = sorted(_backend.node_index)
        if list(_backend.node_index) != output_nodes:
            _backend.finalize(output_nodes)
        return SimulateResult(_backend.state, tuple(classical_measures))

    def visit(self, visitor: InstructionVisitor, *, copy: bool = False) -> Circuit:
        """Apply ``visitor`` to all instructions in the circuit.

        Parameters
        ----------
        visitor : InstructionVisitor
            The visitor specifying the rewriting.

        copy : bool, optional
            If ``True``, the current circuit remains unchanged, and a
            new circuit is returned. The default is ``False``, meaning
            that changes are performed in place.

        Returns
        -------
        Self
            The rewritten circuit. Equal to ``self`` if ``copy`` is ``False``.
        """
        if copy:
            result = Circuit(width=self.width, ancillas=self.ancillas, ancilla_state=self.ancilla_state)
            result.extend(instr.visit(visitor, copy=True) for instr in self.instruction)
            return result
        for instr in self.instruction:
            instr.visit(visitor, copy=False)
        return self

    def apply_angle(self, f: Callable[[ParameterizedAngle], ParameterizedAngle], *, copy: bool = False) -> Circuit:
        """Apply ``f`` to all angles that occur in the circuit.

        Parameters
        ----------
        f : Callable[[ParameterizedAngle], ParameterizedAngle]
            The function to apply to every angle.

        copy : bool, optional
            If ``True``, the current circuit remains unchanged, and a
            new circuit is returned. The default is ``False``, meaning
            that changes are performed in place.

        Returns
        -------
        Self
            The rewritten circuit. Equal to ``self`` if ``copy`` is ``False``.
        """
        return self.visit(_MapAngleVisitor(f), copy=copy)

    def is_parameterized(self) -> bool:
        """
        Return ``True`` if there is at least one measurement angle that is not just an instance of :class:`SupportsFloat`.

        A parameterized circuit is a circuit where at least one
        measurement angle is an expression that is not a number,
        typically an instance of :class:`sympy.Expr` (but we don't force to
        choose ``sympy`` here).

        """
        for instr in self.instruction:
            match instr.kind:
                case InstructionKind.RZZ | InstructionKind.RX | InstructionKind.RY | InstructionKind.RZ:
                    if not isinstance(instr.angle, SupportsFloat):
                        return True
        return False

    @override
    def replace_parameter(
        self, variable: Parameter, substitute: ExpressionOrSupportsFloat, *, copy: bool = False
    ) -> Circuit:
        return self.apply_angle(lambda angle: parameter.with_parameter(angle, variable, substitute), copy=copy)

    @override
    def replace_parameters(
        self, assignment: Mapping[Parameter, ExpressionOrSupportsFloat], *, copy: bool = False
    ) -> Circuit:
        return self.apply_angle(lambda angle: parameter.with_parameters(angle, assignment), copy=copy)

    def transpile_to_qasm_gates(self) -> Circuit:
        """Return an equivalent circuit using only the standard OpenQASM gate set.

        Returns
        -------
        Circuit
        """
        new_circuit = Circuit(self.width, ancillas=self.ancillas, ancilla_state=self.ancilla_state)
        for instr in self.instruction:
            match instr.kind:
                case InstructionKind.J:
                    new_circuit.add(Instruction.RZ(target=instr.target, angle=instr.angle))
                    new_circuit.add(Instruction.H(target=instr.target))
                case InstructionKind.CJ:
                    new_circuit.extend(decompose_cj(instr))
                case InstructionKind.RZZ:
                    new_circuit.extend(decompose_rzz(instr))
                case InstructionKind.M:
                    match instr.axis:
                        case Axis.X:
                            new_circuit.h(instr.target)
                            new_circuit.m(instr.target, Axis.Z, discard=instr.discard)
                            if not instr.discard:
                                new_circuit.h(instr.target)
                        case Axis.Y:
                            new_circuit.rx(instr.target, ANGLE_PI / 2)
                            new_circuit.m(instr.target, Axis.Z, discard=instr.discard)
                            if not instr.discard:
                                new_circuit.rx(instr.target, -ANGLE_PI / 2)
                        case Axis.Z:
                            new_circuit.add(instr)
                        case _:
                            assert_never(instr.axis)
                case _:
                    new_circuit.add(instr)
        return new_circuit

    def transpile_ancilla_state(self, target_state: PlanarState = BasicStates.PLUS) -> Circuit:
        """Return an equivalent circuit with ancillas initialized to ``target_state``.

        Parameters
        ----------
        target_state : BasicStates, default=BasicStates.PLUS
            State to which the ancillas should be transpiled. Supported states are ``BasicStates.ZERO`` and ``BasicStates.PLUS``.

        Returns
        -------
        Circuit
            Equivalent circuit with the required initialization gates prepended.
            If `target_state` equals `self.ancilla_state`, then `self` is returned unchanged.

        Raises
        ------
        NotImplementedError
            If ``target_state`` is not supported.
        """
        if self.ancilla_state == target_state:
            return self
        new_circuit = Circuit(self.width, ancillas=self.ancillas, ancilla_state=target_state)
        match target_state:
            case BasicStates.PLUS:
                initialization = transpile_to_plus(self.ancilla_state)
            case BasicStates.ZERO:
                initialization = transpile_to_zero(self.ancilla_state)
            case _:
                raise NotImplementedError(
                    f"Ancilla transpilation is only possible to |0> or |+> states. Attempted to transpile to {target_state}"
                )

        for qubit in range(self.width, self.nqubit):
            for instr in initialization:
                new_circuit.add(instr(qubit))
        new_circuit.extend(self.instruction)
        return new_circuit

    def transpile_condinstr(self) -> Circuit:
        r"""Return an equivalent circuit without conditional instructions.

        Conditional instructions are replaced by controlled instructions,
        using measurements of their domain qubits in the :math:`Z` basis as control
        conditions. Measurements are moved to the end of the circuit.

        Returns
        -------
        Circuit

        Notes
        -----
        A conditional instruction is applied if the parity (XOR) of the classical bits in its domain is ``1``.
        Conditional instructions can be nested: the innermost instructions are applied if the parity of
        *each* enclosing domain is ``1`` (logical AND), even if the domains overlap.

        For each bit that appears in the domain of a conditional instruction,
        the measurement of the corresponding qubit is transpiled to a :math:`Z`-axis measurement. If the original
        measurement is in the :math:`X` or :math:`Y` basis, the corresponding basis rotation
        is inserted before the controlled instruction:

        - :math:`X`-axis measurements are preceded by a Hadamard gate.
        - :math:`Y`-axis measurements are preceded by an :math:`R_X(\pi/2)` gate.

        The parity of the domain qubits is accumulated into one of them using CNOT gates, and this qubit controls
        the conditioned instructions. The CNOT gates are then reversed to restore the state of the domain qubits.
        See the auxiliary function :func:`graphix.transpiler.transpile_condinstr` for the details of this
        transpilation, in particular for nested conditional instructions.

        Non-conditional instructions are preserved unchanged.

        All measurements are deferred to the end of the circuit, even if they do not appear in any
        conditional instruction. Therefore, measurements without discard are not supported: they can
        be removed first with :meth:`transpile_discard`.
        """
        if _has_measurements_without_discard(self):
            raise NotImplementedError(
                "Transpilation of conditional instructions with measurements without discard is not supported. First remove them with `transpile_discard`."
            )
        circuit = Circuit(width=self.width, ancillas=self.ancillas, ancilla_state=self.ancilla_state)
        # Indexed by classical bit. Measurements are deferred in the same order, so bits are preserved.
        measurements: list[Instruction.M] = []
        for instr in self.instruction:
            match instr.kind:
                case InstructionKind.M:
                    measurements.append(instr)
                case InstructionKind.CONDINSTR:
                    circuit.extend(transpile_condinstr(instr, measurements))
                case _:
                    circuit.add(instr)

        circuit.extend(measurements)

        return circuit

    def transpile_discard(self) -> Circuit:
        r"""Return an equivalent circuit where all measurements discard the measured qubit.

        Each measurement without discard of a qubit :math:`q` along an axis is
        replaced by the following sequence: :math:`q` is measured along the
        axis and discarded, then a new ancilla :math:`a` is prepared, with
        conditional instructions, in the eigenstate of the axis that
        corresponds to the outcome, and :math:`a` replaces :math:`q` in the
        tail of the circuit. The measurements keep their order, so the
        classical bits, and therefore the domains of conditional instructions,
        are unchanged. Finally, SWAP gates are appended (with
        :meth:`reorder_active_qubits_with_swaps`) so that the output qubits
        are in the same order as in the original circuit: the returned
        circuit has the same semantics as the original one.

        The new ancillas are initialized in :math:`|+\rangle`: if the ancillas
        of the original circuit are initialized in another state, they are
        transpiled to :math:`|+\rangle` first, with :meth:`transpile_ancilla_state`.

        The original circuit remains unchanged.

        Returns
        -------
        Circuit
            The transpiled circuit.

        Raises
        ------
        NotImplementedError
            If the circuit contains measurements without discard and its ancillas
            are not initialized in a basic state.
        """
        nmeasurements = sum(1 for instr in self.instruction if instr.kind == InstructionKind.M and not instr.discard)
        visitor = _TranspileDiscardVisitor(self.nqubit)
        if nmeasurements == 0:
            return self.visit(visitor, copy=True)
        source = self.transpile_ancilla_state(BasicStates.PLUS) if self.ancillas else self
        new_circuit = Circuit(self.width, ancillas=self.ancillas + nmeasurements, ancilla_state=BasicStates.PLUS)
        ancilla = self.nqubit
        measurement_count = 0
        for instr in source.instruction:
            if instr.kind == InstructionKind.M:
                new_circuit.m(visitor.visit_qubit(instr.target), instr.axis)
                if not instr.discard:
                    new_circuit.extend(_prepare_eigenstate(ancilla, instr.axis, measurement_count))
                    visitor.qubits[instr.target] = ancilla
                    ancilla += 1
                measurement_count += 1
            else:
                new_circuit.add(instr.visit(visitor, copy=True))
        new_circuit.reorder_active_qubits_with_swaps([visitor.qubits[qubit] for qubit in self._active_qubits()])
        return new_circuit

    def _active_qubits(self) -> list[int]:
        """Return the qubits that have not been discarded by a measurement, in increasing order."""
        return [qubit for qubit in range(self.nqubit) if self._visitor.output_kind[qubit] == OutputKind.Qubit]

    def reorder_active_qubits_with_swaps(self, qubits: Sequence[int]) -> Circuit:
        """Append SWAP gates to reorder the active qubits.

        After the SWAP gates, for every index ``i``, the ``i``-th active
        qubit (that is, the ``i``-th qubit, in increasing order, that has
        not been discarded by a measurement) holds the state that the qubit
        ``qubits[i]`` holds before the SWAP gates.

        Parameters
        ----------
        qubits : Sequence[int]
            A permutation of the active qubits.

        Returns
        -------
        Circuit
            The circuit itself, with the SWAP gates appended.

        Raises
        ------
        ValueError
            If ``qubits`` is not a permutation of the active qubits.
        """
        active_qubits = self._active_qubits()
        if sorted(qubits) != active_qubits:
            raise ValueError(f"{list(qubits)} is not a permutation of the active qubits {active_qubits}.")
        sorted_idx = NodeIndex()
        sorted_idx.extend(qubits)
        for active_qubit_idx, qubit in enumerate(active_qubits):
            idx = sorted_idx.index(qubit)
            if active_qubit_idx != idx:
                self.swap(qubit, sorted_idx[active_qubit_idx])
                sorted_idx.swap(active_qubit_idx, idx)
        return self


def decompose_rzz(instr: Instruction.RZZ) -> Iterator[Instruction.CNOT | Instruction.RZ]:
    """Yield a decomposition of RZZ(α) gate as CNOT(control, target)·Rz(target, α)·CNOT(control, target).

    Parameters
    ----------
        instr: the RZZ instruction to decompose.

    Returns
    -------
        the decomposition.

    """
    yield Instruction.CNOT(target=instr.target, control=instr.control)
    yield Instruction.RZ(instr.target, instr.angle)
    yield Instruction.CNOT(target=instr.target, control=instr.control)


def decompose_ccx(
    instr: Instruction.CCX,
) -> Iterator[Instruction.H | Instruction.CNOT | Instruction.T | Instruction.TDG | Instruction.S]:
    """Yield a decomposition of the CCX gate into H, CNOT, T, T-dagger and S gates.

    This decomposition of the Toffoli gate can be found in
    Michael A. Nielsen and Isaac L. Chuang,
    Quantum Computation and Quantum Information,
    Cambridge University Press, 2000
    (p. 182 in the 10th Anniversary Edition).

    Parameters
    ----------
        instr: the CCX instruction to decompose.

    Returns
    -------
        the decomposition.

    """
    c0, c1, t = instr.controls[0], instr.controls[1], instr.target
    yield Instruction.H(t)
    yield Instruction.CNOT(control=c1, target=t)
    yield Instruction.TDG(t)
    yield Instruction.CNOT(control=c0, target=t)
    yield Instruction.T(t)
    yield Instruction.CNOT(control=c1, target=t)
    yield Instruction.TDG(t)
    yield Instruction.CNOT(control=c0, target=t)
    yield Instruction.TDG(c1)
    yield Instruction.T(t)
    yield Instruction.CNOT(control=c0, target=c1)
    yield Instruction.H(t)
    yield Instruction.TDG(c1)
    yield Instruction.CNOT(control=c0, target=c1)
    yield Instruction.T(c0)
    yield Instruction.S(c1)


def decompose_cnot(instr: Instruction.CNOT) -> Iterator[Instruction.H | Instruction.CZ]:
    """Yield a decomposition of the CNOT gate as H·∧z·H.

    Vincent Danos, Elham Kashefi, Prakash Panangaden, The Measurement Calculus, 2007.

    Parameters
    ----------
        instr: the CNOT instruction to decompose.

    Returns
    -------
        the decomposition.

    """
    yield Instruction.H(instr.target)
    yield Instruction.CZ(instr.control, instr.target)
    yield Instruction.H(instr.target)


def decompose_swap(instr: Instruction.SWAP) -> Iterator[Instruction.CNOT]:
    """Yield a decomposition of the SWAP gate as CNOT(0, 1)·CNOT(1, 0)·CNOT(0, 1).

    Michael A. Nielsen and Isaac L. Chuang,
    Quantum Computation and Quantum Information,
    Cambridge University Press, 2000
    (p. 23 in the 10th Anniversary Edition).

    Parameters
    ----------
        instr: the SWAP instruction to decompose.

    Returns
    -------
        the decomposition.

    """
    yield Instruction.CNOT(control=instr.targets[0], target=instr.targets[1])
    yield Instruction.CNOT(control=instr.targets[1], target=instr.targets[0])
    yield Instruction.CNOT(control=instr.targets[0], target=instr.targets[1])


def decompose_y(instr: Instruction.Y) -> Iterator[Instruction.X | Instruction.Z | Instruction.GPHASE]:
    r"""Return a decomposition of the Y gate as :math:`\mathrm e^{\mathrm i \frac \pi 2} X Z`.

    Parameters
    ----------
        instr: the Y instruction to decompose.

    Returns
    -------
        the decomposition.

    """
    yield Instruction.Z(instr.target)
    yield Instruction.X(instr.target)
    yield Instruction.GPHASE(ANGLE_PI / 2)


def decompose_rx(instr: Instruction.RX) -> Iterator[Instruction.J | Instruction.GPHASE]:
    """Yield a J decomposition of the RX gate.

    The Rx(α) gate is decomposed into J(α)·H (that is to say, J(α)·J(0)).
    Vincent Danos, Elham Kashefi, Prakash Panangaden, The Measurement Calculus, 2007.

    Parameters
    ----------
        instr: the RX instruction to decompose.

    Returns
    -------
        the decomposition.

    """
    yield Instruction.J(instr.target, 0)
    yield Instruction.J(instr.target, instr.angle)
    yield Instruction.GPHASE(-instr.angle / 2)


def decompose_ry(instr: Instruction.RY) -> Iterator[Instruction.J | Instruction.GPHASE]:
    """Yield a J decomposition of the RY gate.

    The Ry(α) gate is decomposed into J(0)·J(π/2)·J(α)·J(-π/2).
    Vincent Danos, Elham Kashefi, Prakash Panangaden, Robust and parsimonious realisations of unitaries in the one-way
    model, 2004.

    Parameters
    ----------
        instr: the RY instruction to decompose.

    Returns
    -------
        the decomposition.

    """
    yield Instruction.J(target=instr.target, angle=-ANGLE_PI / 2)
    yield Instruction.J(target=instr.target, angle=instr.angle)
    yield Instruction.J(target=instr.target, angle=ANGLE_PI / 2)
    yield Instruction.J(target=instr.target, angle=0)
    yield Instruction.GPHASE(-instr.angle / 2)


def decompose_rz(instr: Instruction.RZ) -> Iterator[Instruction.J | Instruction.GPHASE]:
    """Yield a J decomposition of the RZ gate.

    The Rz(α) gate is decomposed into H·J(α) (that is to say, J(0)·J(α)).
    Vincent Danos, Elham Kashefi, Prakash Panangaden, The Measurement Calculus, 2007.

    Parameters
    ----------
        instr: the RZ instruction to decompose.

    Returns
    -------
        the decomposition.

    """
    yield Instruction.J(target=instr.target, angle=instr.angle)
    yield Instruction.J(target=instr.target, angle=0)
    yield Instruction.GPHASE(-instr.angle / 2)


def decompose_u(instr: Instruction.U) -> Iterator[Instruction.J | Instruction.GPHASE]:
    r"""Yield a J decomposition of the U gate.

    The :math:`U(\theta, \phi, \lambda)` gate is decomposed as :math:`e^{-i \theta/2} \cdot H \cdot J(\phi + \pi/2) \cdot J(\theta) \cdot J(\lambda - \pi/2)`, or equivalently, :math:`J(0) \cdot J(\phi + \pi/2) \cdot J(\theta) \cdot J(\lambda - \pi/2)`.


    Parameters
    ----------
        instr: the U instruction to decompose.

    Returns
    -------
        the decomposition.

    """
    yield Instruction.J(instr.target, instr.lambda_ - ANGLE_PI / 2)
    yield Instruction.J(instr.target, instr.theta)
    yield Instruction.J(instr.target, instr.phi + ANGLE_PI / 2)
    yield Instruction.J(instr.target, 0)
    yield Instruction.GPHASE(-instr.theta / 2)


def decompose_cu(instr: Instruction.CU) -> Iterator[Instruction.CJ | Instruction.P]:
    """Yield a J decomposition of the U gate.

    The U(θ, φ, λ) gate is decomposed into H·J(φ + 𝜋/2)·J(θ)·J(λ - 𝜋/2) (that is to say, J(0)·J(φ + 𝜋/2)·J(θ)·J(λ - 𝜋/2)).

    Parameters
    ----------
        instr: the U instruction to decompose.

    Returns
    -------
        the decomposition.

    """
    yield Instruction.CJ(control=instr.control, target=instr.target, angle=instr.lambda_ - ANGLE_PI / 2)
    yield Instruction.CJ(control=instr.control, target=instr.target, angle=instr.theta)
    yield Instruction.CJ(control=instr.control, target=instr.target, angle=instr.phi + ANGLE_PI / 2)
    yield Instruction.CJ(control=instr.control, target=instr.target, angle=0)
    yield Instruction.P(target=instr.control, angle=instr.gamma - instr.theta / 2)


def decompose_cj(instr: Instruction.CJ) -> Iterator[Instruction.RZ | Instruction.CNOT | Instruction.RY | Instruction.P]:
    """Yield a decomposed gate sequence of the CJ gate.

    See :class:`~graphix.instruction.CJ` for more information.
    """
    delta = (instr.angle + ANGLE_PI) / 2
    yield Instruction.RZ(target=instr.target, angle=delta)
    yield Instruction.CNOT(control=instr.control, target=instr.target)
    yield Instruction.RZ(target=instr.target, angle=-delta)
    yield Instruction.RY(target=instr.target, angle=-ANGLE_PI / 4)
    yield Instruction.CNOT(control=instr.control, target=instr.target)
    yield Instruction.RY(target=instr.target, angle=ANGLE_PI / 4)
    yield Instruction.P(target=instr.control, angle=delta)


def decompose_p(instr: Instruction.P) -> Iterator[Instruction.RZ | Instruction.GPHASE]:
    """Yield a decomposed gate sequence of the P gate.

    See :class:`~graphix.instruction.P` for more information.
    """
    yield Instruction.RZ(instr.target, instr.angle)
    yield Instruction.GPHASE(instr.angle / 2)


def insert_control(
    control: int,
    instrs: Iterable[InstructionTypeWithoutM],
) -> Iterator[InstructionTypeWithControl | Instruction.CONDINSTR]:
    """Yield a controlled gate sequence from a gate sequence.

    Parameters
    ----------
    control: int
        The control qubit.
    instrs: Iterable[InstructionTypeWithoutM]
        The gate sequence.

    Yields
    ------
    InstructionTypeWithControl | Instruction.CONDINSTR
        The controlled gate sequence.
    """
    for instr in instrs:
        match instr.kind:
            case InstructionKind.I:
                pass
            case InstructionKind.X:
                yield Instruction.CNOT(control=control, target=instr.target)
            case InstructionKind.Y:
                yield Instruction.CY(control=control, target=instr.target)
            case InstructionKind.Z:
                yield Instruction.CZ(control=control, target=instr.target)
            case InstructionKind.H:
                yield Instruction.CH(control=control, target=instr.target)
            case InstructionKind.J:
                yield Instruction.CJ(control=control, target=instr.target, angle=instr.angle)
            case InstructionKind.P:
                yield Instruction.CP(control=control, target=instr.target, angle=instr.angle)
            case InstructionKind.RX:
                yield Instruction.CRX(control=control, target=instr.target, angle=instr.angle)
            case InstructionKind.RY:
                yield Instruction.CRY(control=control, target=instr.target, angle=instr.angle)
            case InstructionKind.RZ:
                yield Instruction.CRZ(control=control, target=instr.target, angle=instr.angle)
            case InstructionKind.U:
                yield Instruction.CU(
                    control=control,
                    target=instr.target,
                    theta=instr.theta,
                    phi=instr.phi,
                    lambda_=instr.lambda_,
                    gamma=0,
                )
            case InstructionKind.CZ:
                yield from insert_control(
                    control,
                    (
                        Instruction.H(instr.target),
                        Instruction.CNOT(control=instr.control, target=instr.target),
                        Instruction.H(instr.target),
                    ),
                )
            case InstructionKind.CH:
                # A simpler implementation would be to use the generic
                # case implemented for S and related gates:
                # `yield from insert_control(control, instruction_to_jcz(instr))`.
                # This would result in a circuit with 30 gates
                # (producing a pattern with 94 nodes after Pauli
                # removal), whereas the current implementation results
                # in a circuit with 7 gates (producing a pattern with
                # 78 nodes after Pauli removal). It would be
                # interesting to investigate whether some kind of
                # optimization procedure could transform one circuit
                # into the other.
                yield from insert_control(
                    control, insert_control(instr.control, instruction_to_jcz(Instruction.H(instr.target)))
                )
            case InstructionKind.CU:
                yield from insert_control(control, decompose_cu(instr))
            case InstructionKind.CNOT:
                yield Instruction.CCX(target=instr.target, controls=(control, instr.control))
            case InstructionKind.CJ:
                yield from insert_control(control, decompose_cj(instr))
            case InstructionKind.CCX:
                yield from insert_control(control, decompose_ccx(instr))
            case InstructionKind.RZZ:
                yield from insert_control(control, decompose_rzz(instr))
            case InstructionKind.SWAP:
                yield Instruction.CSWAP(control=control, targets=instr.targets)
            case (
                InstructionKind.S
                | InstructionKind.SDG
                | InstructionKind.T
                | InstructionKind.TDG
                | InstructionKind.SX
                | InstructionKind.SXDG
                | InstructionKind.CP
                | InstructionKind.CRX
                | InstructionKind.CRY
                | InstructionKind.CRZ
                | InstructionKind.CY
                | InstructionKind.CSWAP
            ):
                yield from insert_control(control, instruction_to_jcz(instr))
            case InstructionKind.GPHASE:
                yield Instruction.P(target=control, angle=instr.angle)
            case InstructionKind.CONDINSTR:
                controlled_instr = insert_control(control, instr.instructions)
                yield Instruction.CONDINSTR(instr.domain, tuple(controlled_instr))
            case _:
                assert_never(instr.kind)


def instruction_to_jcz(
    instr: InstructionTypeWithoutM,
) -> Iterator[Instruction.J | Instruction.CZ | Instruction.GPHASE]:
    """Yield a J-∧z decomposition of the instruction.

    Parameters
    ----------
        instr: the instruction to decompose.

    Returns
    -------
        the decomposition.

    """
    match instr.kind:
        case InstructionKind.J | InstructionKind.CZ:
            yield instr
        case InstructionKind.I:
            return
        case InstructionKind.H:
            yield Instruction.J(instr.target, 0)
        # Global phases are kept so that the decomposition remains
        # correct when it is controlled (see `insert_control`).
        case InstructionKind.S:
            yield from instructions_to_jcz(decompose_p(Instruction.P(instr.target, ANGLE_PI / 2)))
        case InstructionKind.SDG:
            yield from instructions_to_jcz(decompose_p(Instruction.P(instr.target, -ANGLE_PI / 2)))
        case InstructionKind.T:
            yield from instructions_to_jcz(decompose_p(Instruction.P(instr.target, ANGLE_PI / 4)))
        case InstructionKind.TDG:
            yield from instructions_to_jcz(decompose_p(Instruction.P(instr.target, -ANGLE_PI / 4)))
        case InstructionKind.SX:
            # SX = e^{iπ/4} Rx(π/2)
            yield from decompose_rx(Instruction.RX(instr.target, ANGLE_PI / 2))
            yield Instruction.GPHASE(ANGLE_PI / 4)
        case InstructionKind.SXDG:
            # SXDG = e^{-iπ/4} Rx(-π/2)
            yield from decompose_rx(Instruction.RX(instr.target, -ANGLE_PI / 2))
            yield Instruction.GPHASE(-ANGLE_PI / 4)
        case InstructionKind.X:
            # X = i Rx(π)
            yield from decompose_rx(Instruction.RX(instr.target, ANGLE_PI))
            yield Instruction.GPHASE(ANGLE_PI / 2)
        case InstructionKind.Y:
            yield from instructions_to_jcz(decompose_y(instr))
        case InstructionKind.Z:
            # Z = i Rz(π)
            yield from decompose_rz(Instruction.RZ(instr.target, ANGLE_PI))
            yield Instruction.GPHASE(ANGLE_PI / 2)
        case InstructionKind.RX:
            yield from decompose_rx(instr)
        case InstructionKind.RY:
            yield from decompose_ry(instr)
        case InstructionKind.RZ:
            yield from decompose_rz(instr)
        case InstructionKind.P:
            yield from instructions_to_jcz(decompose_p(instr))
        case InstructionKind.U:
            yield from decompose_u(instr)
        case InstructionKind.CCX:
            yield from instructions_to_jcz(decompose_ccx(instr))
        case InstructionKind.RZZ:
            yield from instructions_to_jcz(decompose_rzz(instr))
        case InstructionKind.CNOT:
            yield from instructions_to_jcz(decompose_cnot(instr))
        case InstructionKind.SWAP:
            yield from instructions_to_jcz(decompose_swap(instr))
        case InstructionKind.CY:
            yield from instructions_to_jcz(insert_control(instr.control, decompose_y(Instruction.Y(instr.target))))
        case InstructionKind.CH:
            yield from instructions_to_jcz(
                insert_control(instr.control, instruction_to_jcz(Instruction.H(instr.target)))
            )
        case InstructionKind.CJ:
            yield from instructions_to_jcz(decompose_cj(instr))
        case InstructionKind.CP:
            yield from instructions_to_jcz(
                insert_control(instr.control, decompose_p(Instruction.P(instr.target, instr.angle)))
            )
        case InstructionKind.CRX:
            yield from instructions_to_jcz(
                insert_control(instr.control, decompose_rx(Instruction.RX(instr.target, instr.angle)))
            )
        case InstructionKind.CRY:
            yield from instructions_to_jcz(
                insert_control(instr.control, decompose_ry(Instruction.RY(instr.target, instr.angle)))
            )
        case InstructionKind.CRZ:
            yield from instructions_to_jcz(
                insert_control(instr.control, decompose_rz(Instruction.RZ(instr.target, instr.angle)))
            )
        case InstructionKind.CU:
            yield from instructions_to_jcz(decompose_cu(instr))
        case InstructionKind.CSWAP:
            yield from instructions_to_jcz(
                insert_control(instr.control, decompose_swap(Instruction.SWAP(instr.targets)))
            )
        case InstructionKind.GPHASE:
            yield instr
        case InstructionKind.CONDINSTR:
            raise NotImplementedError(
                "Direct transpilation of conditional instructions is not supported. First remove conditional instructions with the `Circuit.transpile_condinstr()` method."
            )
        case _:
            assert_never(instr.kind)


def instructions_to_jcz(
    instrs: Iterable[InstructionTypeWithoutM],
) -> Iterator[Instruction.J | Instruction.CZ | Instruction.GPHASE]:
    """Yield a J-∧z decomposition of the instructions.

    Parameters
    ----------
        instr: the instructions to decompose.

    Returns
    -------
        the decomposition.
    """
    for instr in instrs:
        yield from instruction_to_jcz(instr)


def normalize_angle(angle: ParameterizedAngle) -> ParameterizedAngle:
    r"""Return an equivalent angle in range :math:`[0, 2 \cdot \pi)` if ``angle`` is instantiated.

    Parameters
    ----------
    angle: ParameterizedAngle
        An angle.

    Returns
    -------
    ParameterizedAngle
        An equivalent angle in range :math:`[0, 2 \cdot \pi)` if ``angle`` is instantiated.
        If ``angle`` is parameterized, ``angle`` is returned unchanged.
    """
    if isinstance(angle, float):
        return angle % (2 * ANGLE_PI)
    return angle


def transpile_to_plus(ancilla_state: State) -> tuple[Callable[[int], InstructionType], ...]:
    r"""Return instructions that transform an ancilla state to :math:`|+\rangle`.

    Parameters
    ----------
    ancilla_state : State
        Initial state of the ancilla.

    Returns
    -------
    tuple[Callable[[int], InstructionType], ...]
        Instructions that transform ``ancilla_state`` to :math:`|+\rangle`.

    Raises
    ------
    NotImplementedError
        If ``ancilla_state`` is not a supported basic state.
    """
    match ancilla_state:
        case BasicStates.PLUS:
            return ()
        case BasicStates.MINUS:
            return (Instruction.Z,)
        case BasicStates.ZERO:
            return (Instruction.H,)
        case BasicStates.ONE:
            return (Instruction.H, Instruction.X)
        case BasicStates.PLUS_I:
            return (Instruction.S,)
        case BasicStates.MINUS_I:
            return (Instruction.S, Instruction.Z)
        case _:
            raise _unsupported_ancilla_state(ancilla_state)


def transpile_to_zero(ancilla_state: State) -> tuple[Callable[[int], InstructionType], ...]:
    r"""Return instructions that transform an ancilla state to :math:`|0\rangle`.

    Parameters
    ----------
    ancilla_state : State
        Initial state of the ancilla.

    Returns
    -------
    tuple[Callable[[int], InstructionType], ...]
        Instructions that transform ``ancilla_state`` to :math:`|0\rangle`.

    Raises
    ------
    NotImplementedError
        If ``ancilla_state`` is not a supported basic state.
    """
    match ancilla_state:
        case BasicStates.PLUS:
            return (Instruction.H,)
        case BasicStates.MINUS:
            return (Instruction.H, Instruction.Z)
        case BasicStates.ZERO:
            return ()
        case BasicStates.ONE:
            return (Instruction.X,)
        case BasicStates.PLUS_I:
            return (Instruction.H, Instruction.S)
        case BasicStates.MINUS_I:
            return (Instruction.H, Instruction.S, Instruction.Z)
        case _:
            raise _unsupported_ancilla_state(ancilla_state)


def _unsupported_ancilla_state(ancilla_state: State) -> NotImplementedError:
    return NotImplementedError(f"Transpilation only supports `BasicStates` ancillas. Ancilla state is {ancilla_state}")


@dataclass(frozen=True)
class TranspileSwapsResult:
    """The result returned by :func:`transpile_swaps`."""

    circuit: Circuit
    """Circuit without SWAP gates."""

    outputs: tuple[OutputIndex, ...]
    """
    Tuple which has the same width as the circuit and which for
    every qubit of the original circuit provides the index of the
    corresponding qubit in the output of the swapped circuit
    (either measured or not).
    """

    def extract_outputs(self, kind: OutputKind) -> tuple[int, ...]:
        """Return the sequence of outputs of the given kind."""
        return tuple(output.index for output in self.outputs if output.kind == kind)

    def extract_output_node_indices(self) -> tuple[int, ...]:
        """Return for each output node, sorted in the order of the original circuit, the index of the corresponding output node in the order of the swapped circuit.

        This method returns a permutation of ``range(number_of_output_qubits)``.
        """
        qubit_indices = self.extract_outputs(OutputKind.Qubit)
        rank = {q: i for i, q in enumerate(sorted(qubit_indices))}
        return tuple(rank[q] for q in qubit_indices)

    def swap_output_nodes(self, output_nodes: Sequence[Node]) -> tuple[Node, ...]:
        """Reorder the output nodes of a pattern obtained from a swapped circuit to restore the qubit ordering of the original circuit."""
        return tuple(output_nodes[index] for index in self.extract_output_node_indices())

    def swap_classical_outputs(self, classical_outputs: Sequence[Node]) -> tuple[int, ...]:
        """Reorder the classical outpus of a pattern obtained from a swapped circuit to restore the output ordering of the original circuit."""
        return tuple(classical_outputs[index] for index in self.extract_outputs(OutputKind.Bit))


class OutputKind(Enum):
    """Specify whether a qubit is measured or not."""

    Qubit = enum.auto()
    Bit = enum.auto()


@dataclass(frozen=True)
class OutputIndex:
    """Index of a swapped qubit.

    If the qubit is measured, ``kind`` equals to `OutputKind.Bit` and
    ``index`` is the index of the measurement.

    If the qubit is not measured, ``kind`` equals to `OutputKind.qubit`
    and ``index`` is the index of the qubit in the swapped circuit.
    """

    kind: OutputKind
    index: int


class _TranspileSwapVisitor(InstructionVisitor):
    outputs: list[OutputIndex]

    def __init__(self, width: int) -> None:
        self.outputs = [OutputIndex(OutputKind.Qubit, index) for index in range(width)]

    @override
    def visit_qubit(self, qubit: int) -> int:
        target = self.outputs[qubit]
        if target.kind == OutputKind.Bit:
            raise RuntimeError(f"Qubit {qubit} has already been measured.")
        return target.index


def transpile_swaps(circuit: Circuit, *, copy: bool = False) -> TranspileSwapsResult:
    """Return a new circuit equivalent to the original one but without SWAP gates.

    Parameters
    ----------
    circuit : Circuit
        The original circuit

    copy : bool, optional
        If ``True``, the current pattern remains unchanged, and a
        new pattern is returned. The default is ``False``, meaning
        that changes are performed in place.

    Returns
    -------
    TranspileSwapsResult
        The field ``circuit`` contains an equivalent circuit without
        SWAP gates. Equal to ``self`` if ``copy`` is ``False``.

        The field ``outputs`` contains a tuple which has
        the same width as the circuit. For every qubit of the original
        circuit, either the qubit is not measured, and ``outputs``
        provides the index of the corresponding qubit in the output of
        the returned circuit; or the qubit has been measured, and
        ``outputs`` provides the index of the measurement.
    """
    new_circuit = Circuit(circuit.width, ancillas=circuit.ancillas, ancilla_state=circuit.ancilla_state)
    visitor = _TranspileSwapVisitor(circuit.nqubit)
    measurement_index = 0
    for instr in circuit.instruction:
        if instr.kind == InstructionKind.SWAP:
            u, v = instr.targets
            # We apply the visitor to check that the qubits have not been measured.
            visitor.visit_qubit(u)
            visitor.visit_qubit(v)
            visitor.outputs[u], visitor.outputs[v] = visitor.outputs[v], visitor.outputs[u]
        elif instr.kind == InstructionKind.M:
            old_target = instr.target
            discard = instr.discard
            new_circuit.add(instr.visit(visitor, copy=copy))
            if discard:
                visitor.outputs[old_target] = OutputIndex(OutputKind.Bit, measurement_index)
            measurement_index += 1
        else:
            new_circuit.add(instr.visit(visitor, copy=copy))
    if not copy:
        circuit.instruction = new_circuit.instruction
        circuit._visitor = new_circuit._visitor
        new_circuit = circuit
    return TranspileSwapsResult(new_circuit, tuple(visitor.outputs))


# Alias `_transpile_swaps` to call the function in `Circuit.transpile`
# method where `transpile_swaps` is shadowed by the keyword parameter.
_transpile_swaps = transpile_swaps


class _TranspileDiscardVisitor(InstructionVisitor):
    """Renumber the qubits of the tail of a circuit."""

    qubits: list[int]
    """Index of the qubit that currently holds each qubit of the original circuit."""

    def __init__(self, nqubit: int) -> None:
        self.qubits = list(range(nqubit))

    @override
    def visit_qubit(self, qubit: int) -> int:
        return self.qubits[qubit]


def _has_measurements_without_discard(circuit: Circuit) -> bool:
    return any(instr.kind == InstructionKind.M and not instr.discard for instr in circuit.instruction)


def _prepare_eigenstate(qubit: int, axis: Axis, bit: int) -> Iterator[InstructionType]:
    r"""Yield instructions that prepare ``qubit``, initially in :math:`|+\rangle`, in the eigenstate of ``axis`` for the outcome ``bit``."""
    match axis:
        case Axis.X:
            yield Instruction.CONDINSTR({bit}, (Instruction.Z(qubit),))
        case Axis.Y:
            yield Instruction.S(qubit)
            yield Instruction.CONDINSTR({bit}, (Instruction.Z(qubit),))
        case Axis.Z:
            yield Instruction.H(qubit)
            yield Instruction.CONDINSTR({bit}, (Instruction.X(qubit),))
        case _:
            assert_never(axis)


@overload
def _initialize_backend(
    backend: StatevectorBackend | Literal["statevector"],
    branch_selector: BranchSelector | None,
    width: int,
) -> StatevectorBackend: ...


@overload
def _initialize_backend(
    backend: DensityMatrixBackend | Literal["densitymatrix"],
    branch_selector: BranchSelector | None,
    width: int,
) -> DensityMatrixBackend: ...


@overload
def _initialize_backend(
    backend: DenseStateBackend[_DenseStateT],
    branch_selector: BranchSelector | None,
    width: int,
) -> DenseStateBackend[_DenseStateT]: ...


def _initialize_backend(
    backend: DenseStateBackend[_DenseStateT] | _DenseStateBackendLiteral,
    branch_selector: BranchSelector | None,
    width: int,
) -> _BuiltinDenseStateBackend | DenseStateBackend[_DenseStateT]:
    """Initialize backend for circuit simulation.

    Parameters
    ----------
    backend: :class:`graphix.sim.base_backend.DenseStateBackend[_DenseStateT]`, 'statevector', or 'densitymatrix'
        Simulation backend
    branch_selector: :class:`BranchSelector`
        Branch selector used for measurements. Can only be specified if ``backend`` is not an already instantiated :class:`Backend` object.  If ``None``, it defaults to :class:`RandomBranchSelector`.
    width : int
        Number of qubits in circuit. It is required to initialize the :class:`StatevectorBackend` with the appropriate
        capacity.

    Returns
    -------
    :class:`DenseStateBackend`
        matching the appropriate backend
    """
    if isinstance(backend, DenseStateBackend):
        if branch_selector is not None:
            raise ValueError("`branch_selector` cannot be specified if `backend` is already instantiated.")
        return backend

    if branch_selector is None:
        branch_selector = RandomBranchSelector()

    match backend:
        case "statevector":
            return StatevectorBackend.with_capacity(width, branch_selector=branch_selector)
        case "densitymatrix":
            return DensityMatrixBackend(branch_selector=branch_selector)
        case _:
            raise ValueError(f"Unknown backend {backend}.")


def simulate_instructions(
    instructions: Iterable[InstructionType],
    backend: _BuiltinDenseStateBackend | DenseStateBackend[_DenseStateT],
    rng: Generator | None,
    classical_outputs: list[Outcome],
    *,
    stacklevel: int = 1,
) -> None:
    """Simulate a sequence of quantum instructions.

    Parameters
    ----------
    instructions : Iterable[InstructionType]
        Sequence of instructions to simulate.
    backend : _BuiltinDenseStateBackend or DenseStateBackend[_DenseStateT]
        Backend containing the quantum state.
    rng : Generator or None
        Random number generator used for stochastic measurements. If ``None``, the backend's default random number generation behavior is used.
    classical_outputs : list[Outcome]
        List of measurement outcomes, indexed by classical bit. This list is updated in place as measurement instructions are simulated.
    stacklevel : int, default=1
        Stack level used when reporting warnings generated during measurement.
    """

    def evolve_single(op: Matrix, target: int) -> None:
        backend.state.evolve_single(op, backend.node_index.index(target))

    def evolve(op: Matrix, qargs: Iterable[int]) -> None:
        backend.state.evolve(op, [backend.node_index.index(qarg) for qarg in qargs])

    # Mimics `MeasureMethod.check_domain`
    def check_domain(domain: set[int]) -> bool:
        return sum(classical_outputs[j] for j in domain) % 2 == 1

    for instr in instructions:
        match instr.kind:
            case InstructionKind.CNOT:
                evolve(Ops.CNOT, [instr.control, instr.target])
            case InstructionKind.SWAP:
                u, v = instr.targets
                backend.state.swap((backend.node_index.index(u), backend.node_index.index(v)))
            case InstructionKind.CY:
                evolve(Ops.CY, [instr.control, instr.target])
            case InstructionKind.CZ:
                backend.state.entangle(
                    (backend.node_index.index(instr.control), backend.node_index.index(instr.target))
                )
            case InstructionKind.I:
                pass
            case InstructionKind.S:
                evolve_single(Ops.S, instr.target)
            case InstructionKind.SDG:
                evolve_single(Ops.SDG, instr.target)
            case InstructionKind.T:
                evolve_single(Ops.T, instr.target)
            case InstructionKind.TDG:
                evolve_single(Ops.TDG, instr.target)
            case InstructionKind.SX:
                evolve_single(Ops.SX, instr.target)
            case InstructionKind.SXDG:
                evolve_single(Ops.SXDG, instr.target)
            case InstructionKind.H:
                evolve_single(Ops.H, instr.target)
            case InstructionKind.X:
                evolve_single(Ops.X, instr.target)
            case InstructionKind.Y:
                evolve_single(Ops.Y, instr.target)
            case InstructionKind.Z:
                evolve_single(Ops.Z, instr.target)
            case InstructionKind.P:
                evolve_single(Ops.p(instr.angle), instr.target)
            case InstructionKind.RX:
                evolve_single(Ops.rx(instr.angle), instr.target)
            case InstructionKind.RY:
                evolve_single(Ops.ry(instr.angle), instr.target)
            case InstructionKind.RZ:
                evolve_single(Ops.rz(instr.angle), instr.target)
            case InstructionKind.J:
                evolve_single(Ops.j(instr.angle), instr.target)
            case InstructionKind.CJ:
                evolve(Ops.cj(instr.angle), [instr.control, instr.target])
            case InstructionKind.CH:
                evolve(Ops.CH, [instr.control, instr.target])
            case InstructionKind.U:
                evolve_single(Ops.u(instr.theta, instr.phi, instr.lambda_), instr.target)
            case InstructionKind.CU:
                evolve(Ops.cu(instr.theta, instr.phi, instr.lambda_, instr.gamma), [instr.control, instr.target])
            case InstructionKind.CP:
                evolve(Ops.cp(instr.angle), [instr.control, instr.target])
            case InstructionKind.CRX:
                evolve(Ops.crx(instr.angle), [instr.control, instr.target])
            case InstructionKind.CRY:
                evolve(Ops.cry(instr.angle), [instr.control, instr.target])
            case InstructionKind.CRZ:
                evolve(Ops.crz(instr.angle), [instr.control, instr.target])
            case InstructionKind.RZZ:
                evolve(Ops.rzz(instr.angle), [instr.control, instr.target])
            case InstructionKind.CCX:
                evolve(Ops.CCX, [instr.controls[0], instr.controls[1], instr.target])
            case InstructionKind.CSWAP:
                evolve(Ops.CSWAP, [instr.control, instr.targets[0], instr.targets[1]])
            case InstructionKind.M:
                result = backend.measure(instr.target, PauliMeasurement(instr.axis), rng=rng, stacklevel=stacklevel + 1)
                classical_outputs.append(result)
                if not instr.discard:
                    # The measured qubit is re-added in the post-measurement state.
                    backend.add_nodes([instr.target], Pauli.from_axis(instr.axis).eigenstate(result))
            case InstructionKind.GPHASE:
                # Global phase is currently ignored
                pass
            case InstructionKind.CONDINSTR:
                if check_domain(instr.domain):
                    simulate_instructions(
                        instr.instructions, backend, rng, classical_outputs, stacklevel=stacklevel + 1
                    )
            case _:
                assert_never(instr.kind)


def transpile_condinstr(
    instr: Instruction.CONDINSTR,
    measurements: list[Instruction.M],
    holders: tuple[tuple[int, AbstractSet[int], bool], ...] = (),
) -> Iterator[InstructionTypeWithoutCONDINSTR]:
    r"""Yield the deferred-measurement transpilation of a (possibly nested) conditional instruction.

    The parity of the domain is accumulated into one qubit of the domain (the *holder*) with CNOT gates,
    which is used as the control of the conditioned instructions. The CNOT gates are then reversed.
    Nested conditional instructions are transpiled recursively, and are also controlled by the holders of
    the enclosing domains, so that they are applied only if *all* the enclosing conditions hold.

    Parameters
    ----------
    instr : Instruction.CONDINSTR
        The conditional instruction to transpile. Its instructions are already controlled by the ``holders``.
    measurements : list[Instruction.M]
        Measurements of the circuit, indexed by classical bit. The measurements of the bits in the domain
        are replaced in place by :math:`Z`-axis measurements, since the corresponding basis rotation
        is yielded.
    holders : tuple[tuple[int, AbstractSet[int], bool], ...], optional
        Holders of the enclosing domains, outermost first. Each holder is given with the other qubits of its
        domain, whose parity has been added to it, and whether it has been negated with an :math:`X` gate.

    Yields
    ------
    InstructionTypeWithoutCONDINSTR
        Basis rotations, CNOT gates and controlled instructions, without conditional instructions.

    Notes
    -----
    The innermost instructions are applied if the parity (XOR) of *each* enclosing domain is ``1``, i.e. the
    logical AND of the parities. This is implemented as follows.

    - **AND by stacking controls.** The parity of a domain is accumulated into a *holder* qubit of the domain
      with CNOT gates from the other domain qubits, and undone afterwards. The conditioned instructions are
      controlled by the holder (:func:`insert_control`), which also controls nested conditional instructions
      before they are transpiled recursively. The innermost gates are thus controlled by all the holders.
    - **Only holders are modified**, so nested domains can read all the other qubits.
    - **Rewriting overlapping domains.** Write :math:`\mathrm{xor}(S)` for the XOR of the raw bits of the
      qubits in the set :math:`S`. The holder ``holder`` of an enclosing domain, whose other qubits are
      ``rest``, does not contain its raw bit :math:`b_\mathrm{holder}` anymore, but
      :math:`\mathrm{xor}(\{\mathrm{holder}\} \cup \mathrm{rest}) \oplus \mathrm{negated}`, where ``negated``
      is :math:`1` if the holder was negated with an :math:`X` gate. Nested instructions are controlled by
      the holder, so they are applied only where this content is :math:`1`, hence

      .. math::
         b_\mathrm{holder} = \mathrm{xor}(\mathrm{rest}) \oplus (1 \oplus \mathrm{negated}). \tag{1}

      A nested ``domain`` containing ``holder`` cannot read :math:`b_\mathrm{holder}`, but by (1)

      .. math::
         \mathrm{xor}(\mathrm{domain})
         = \mathrm{xor}(\mathrm{domain} \setminus \{\mathrm{holder}\}) \oplus b_\mathrm{holder}
         = \mathrm{xor}((\mathrm{domain} \setminus \{\mathrm{holder}\}) \mathbin{\Delta} \mathrm{rest})
         \oplus (1 \oplus \mathrm{negated}). \tag{2}

      The last step uses :math:`\mathrm{xor}(A) \oplus \mathrm{xor}(B) = \mathrm{xor}(A \mathbin{\Delta} B)`:
      a qubit in both sets is counted twice and cancels, since :math:`x \oplus x = 0`. So ``domain`` is replaced
      by :math:`(\mathrm{domain} \setminus \{\mathrm{holder}\}) \mathbin{\Delta} \mathrm{rest}`, and the constant
      :math:`1 \oplus \mathrm{negated}` is accumulated in ``negate``. When ``negate`` is set, the new holder is
      surrounded by :math:`X` gates, so that it contains :math:`\mathrm{xor}(\mathrm{domain}) \oplus \mathrm{negate}`.
      If the rewritten ``domain`` is empty, the instructions are never applied (``negate`` unset) or always
      applied given the enclosing conditions (``negate`` set).

    For example, let the domains be :math:`D_\mathrm{top} = \{a\}`, :math:`D_\mathrm{mid} = \{a, c\}` and
    :math:`D_\mathrm{down} = \{c\}`, where :math:`a, c` denote the qubits of the corresponding bits.
    The top holder is :math:`a`. Inside it, :math:`a \oplus c = \lnot c`, so the middle domain is rewritten
    as :math:`\{c\}` with negation: the holder is :math:`c`, surrounded by :math:`X` gates. Inside it,
    the content of :math:`c` is :math:`\lnot c`, so :math:`c = 0` and the down domain is rewritten as the
    empty set with ``negate`` unset: nothing is emitted. Indeed :math:`a \land \lnot c \land c` is never true.
    """
    domain: set[int] = set()
    for cbit in instr.domain:
        meas_instr = measurements[cbit]
        if meas_instr.axis == Axis.X:
            yield Instruction.H(meas_instr.target)
        elif meas_instr.axis == Axis.Y:
            yield Instruction.RX(meas_instr.target, ANGLE_PI / 2)
        measurements[cbit] = Instruction.M(meas_instr.target, Axis.Z)  # Record updated measurement
        domain.add(meas_instr.target)

    negate = False
    for holder, rest, negated in holders:
        if holder in domain:
            # Equation (2) in the Notes: the holder is replaced by `rest`, and the constant is moved to `negate`.
            domain ^= rest  # `holder` is not in `rest`, so `holder` is still in `domain`...
            domain.remove(holder)  # ... and this gives (domain \ {holder}) Δ rest.
            negate ^= not negated  # 1 ⊕ negated

    flip: list[Instruction.X] = []
    cnot_instr: list[Instruction.CNOT] = []
    instrs: Iterable[InstructionTypeWithoutM] = instr.instructions
    if domain:
        holder = domain.pop()
        cnot_instr = [Instruction.CNOT(control=control, target=holder) for control in domain]
        flip = [Instruction.X(holder)] if negate else []
        instrs = insert_control(holder, instrs)
        holders = (*holders, (holder, domain, negate))
    elif not negate:
        return  # The parity of the empty domain is 0: the instructions are never applied.

    yield from cnot_instr
    yield from flip
    for controlled_instr in instrs:
        match controlled_instr.kind:
            case InstructionKind.CONDINSTR:
                yield from transpile_condinstr(controlled_instr, measurements, holders)
            case _:
                yield controlled_instr
    yield from flip
    yield from reversed(cnot_instr)
