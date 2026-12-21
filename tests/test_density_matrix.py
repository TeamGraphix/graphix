from __future__ import annotations

import copy
import functools
import itertools
import random
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest

import graphix.random_objects as randobj
from graphix import command
from graphix.branch_selector import ConstBranchSelector
from graphix.channels import (
    KrausChannel,
    amplitude_damping_channel,
    dephasing_channel,
    depolarising_channel,
    two_qubit_amplitude_damping_channel,
)
from graphix.fundamentals import ANGLE_PI, Plane
from graphix.ops import Ops
from graphix.random_objects import rand_state_vector
from graphix.sim.density_matrix import DensityMatrix, DensityMatrixBackend
from graphix.sim.statevec import Statevector
from graphix.simulator import DefaultMeasureMethod
from graphix.states import BasicStates, PlanarState
from graphix.transpiler import Circuit
from tests.test_statevec import permute_with_swap

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.random import Generator

    from graphix.measurements import Outcome
    from graphix.pattern import Pattern

CZ_TENSOR = np.array(
    [[[[1, 0], [0, 0]], [[0, 1], [0, 0]]], [[[0, 0], [1, 0]], [[0, 0], [0, -1]]]],
    dtype=np.complex128,
)
CNOT_TENSOR = np.array(
    [[[[1, 0], [0, 0]], [[0, 1], [0, 0]]], [[[0, 0], [0, 1]], [[0, 0], [1, 0]]]],
    dtype=np.complex128,
)
SWAP_TENSOR = np.array(
    [[[[1, 0], [0, 0]], [[0, 0], [1, 0]]], [[[0, 1], [0, 0]], [[0, 0], [0, 1]]]],
    dtype=np.complex128,
)


def _randstate_raw(nqubits: int, rng: Generator) -> npt.NDArray[np.complex128]:
    size = (2**nqubits,)
    return rng.uniform(size=size) + rng.uniform(size=size) * 1j


def _randdm_raw(nqubits: int, rng: Generator) -> npt.NDArray[np.complex128]:
    size = (2**nqubits, 2**nqubits)
    return rng.uniform(size=size) + rng.uniform(size=size) * 1j


class TestDensityMatrix:
    """Test for DensityMatrix class."""

    def test_init_without_data_fail(self) -> None:
        with pytest.raises(ValueError):
            DensityMatrix(nqubit=-2)

    def test_init_with_invalid_data_fail(self, fx_rng: Generator) -> None:
        # Length is not a power of two
        with pytest.raises(ValueError):
            DensityMatrix([1, 2, 3])

        # check with hermitian dm but not unit trace
        with pytest.raises(ValueError):
            DensityMatrix(data=randobj.rand_herm(2 ** int(fx_rng.integers(2, 5)), fx_rng))
        # check with non hermitian dm but unit trace
        tmp = _randdm_raw(int(fx_rng.integers(2, 5)), fx_rng)
        with pytest.raises(ValueError):
            DensityMatrix(data=tmp / np.trace(tmp))
        # check with non hermitian dm and not unit trace
        with pytest.raises(ValueError):
            DensityMatrix(data=_randdm_raw(int(fx_rng.integers(2, 5)), fx_rng))
        # check not square matrix
        with pytest.raises(ValueError):
            # l = 2 ** fx_rng.integers(2, 5) # fx_rng.integers(2, 20)
            DensityMatrix(data=fx_rng.uniform(size=(3, 2)))
        # check higher dimensional matrix
        with pytest.raises(ValueError):
            DensityMatrix(data=fx_rng.uniform(size=(2, 2, 3)))
        # check square and hermitian but with incorrect dimension (non-qubit type)
        data = randobj.rand_herm(5, fx_rng)
        data /= np.trace(data)
        with pytest.raises(ValueError):
            # not really a dm since not PSD but ok.
            DensityMatrix(data=data)

    @pytest.mark.parametrize("n", range(3))
    def test_init_without_data_success(self, n: int) -> None:
        dm = DensityMatrix(nqubit=n)
        expected_density_matrix = np.outer(np.ones((2,) * n), np.ones((2,) * n)) / 2**n
        assert dm.nqubit == n
        assert dm.rho.shape == (2**n, 2**n)
        assert np.allclose(dm.rho, expected_density_matrix)

        dm = DensityMatrix(data=BasicStates.ZERO, nqubit=n)
        expected_density_matrix = np.zeros((2**n, 2**n))
        expected_density_matrix[0, 0] = 1
        assert dm.nqubit == n
        assert dm.rho.shape == (2**n, 2**n)
        assert np.allclose(dm.rho, expected_density_matrix)

    # TODO: Use pytest.mark.parametrize after refactoring randobj.rand_herm
    def test_init_with_data_success(self, fx_rng: Generator) -> None:
        # don't use rand_dm here since want to check
        for n in range(3):
            _data = randobj.rand_herm(2**n, fx_rng)

    def test_init_with_state_sucess(self, fx_rng: Generator) -> None:
        # both "numerical" statevec and Statevector object
        # relies on Statevector constructor validation

        nqb = int(fx_rng.integers(2, 5))
        print(f"nqb is {nqb}")
        rand_angles = fx_rng.random(nqb) * 2 * ANGLE_PI
        rand_planes = fx_rng.choice(np.array(Plane), nqb)
        states = [PlanarState(plane=i, angle=j) for i, j in zip(rand_planes, rand_angles, strict=True)]
        vec = Statevector(data=states)
        # flattens input!
        expected_dm = np.outer(
            vec.psi.astype(np.complex128, copy=False), vec.psi.conj().astype(np.complex128, copy=False)
        )

        # input with a State object
        dm = DensityMatrix(data=states)
        assert dm.dims() == (2**nqb, 2**nqb)
        assert np.allclose(dm.rho, expected_dm)

    def test_init_with_state_fail(self, fx_rng: Generator) -> None:
        nqb = 2
        rand_angles = fx_rng.random(nqb) * 2 * ANGLE_PI
        rand_planes = fx_rng.choice(np.array(Plane), nqb)
        states = [PlanarState(plane=i, angle=j) for i, j in zip(rand_planes, rand_angles, strict=True)]

        with pytest.raises(ValueError):
            _dm = DensityMatrix(nqubit=1, data=states)

        with pytest.raises(ValueError):
            _dm = DensityMatrix(nqubit=3, data=states)

    def test_init_with_statevec_sucess(self, fx_rng: Generator) -> None:
        # both "numerical" statevec and Statevector object
        # relies on Statevector constructor validation

        nqb = int(fx_rng.integers(2, 5))
        rand_angles = fx_rng.random(nqb) * 2 * ANGLE_PI
        rand_planes = fx_rng.choice(np.array(Plane), nqb)
        states = [PlanarState(plane=i, angle=j) for i, j in zip(rand_planes, rand_angles, strict=True)]
        vec = Statevector(data=states)
        # flattens input!
        expected_dm = np.outer(
            vec.psi.astype(np.complex128, copy=False), vec.psi.conj().astype(np.complex128, copy=False)
        )

        # input with a Statevector object
        dm = DensityMatrix(data=vec)
        assert dm.dims() == (2**nqb, 2**nqb)
        assert np.allclose(dm.rho, expected_dm)

        sv_list = [state.to_statevector_numpy() for state in states]
        sv = functools.reduce(np.kron, sv_list)  # type: ignore[arg-type]

        # input with a statevector DATA (not Statevector object)
        dm2 = DensityMatrix(data=sv)

        print("dims", dm.dims())
        assert dm2.dims() == (2**nqb, 2**nqb)
        assert np.allclose(dm2.rho, dm.rho)
        assert np.allclose(dm2.rho, expected_dm)

    def test_init_with_densitymatrix_sucess(self, fx_rng: Generator) -> None:
        # both "numerical" densitymatrix and DensityMatrix object

        nqb = int(fx_rng.integers(2, 5))
        rand_angles = fx_rng.random(nqb) * 2 * ANGLE_PI
        rand_planes = fx_rng.choice(np.array(Plane), nqb)
        print("planes", rand_planes)
        states = [PlanarState(plane=i, angle=j) for i, j in zip(rand_planes, rand_angles, strict=True)]
        vec = Statevector(data=states)
        expected_dm = np.outer(
            vec.psi.astype(np.complex128, copy=False), vec.psi.conj().astype(np.complex128, copy=False)
        )

        # input with a huge density matrix
        dm_list = [state.to_densitymatrix_numpy() for state in states]
        num_dm = functools.reduce(np.kron, dm_list)  # type: ignore[arg-type]

        dm = DensityMatrix(data=num_dm)

        assert dm.dims() == (2**nqb, 2**nqb)
        assert np.allclose(dm.rho, expected_dm)

        # check copying
        dm2 = DensityMatrix(dm)
        assert dm2.dims() == (2**nqb, 2**nqb)
        assert np.allclose(dm2.rho, expected_dm)
        assert np.allclose(dm2.rho, dm.rho)

    def test_evolve_single_fail(self, fx_rng: Generator) -> None:
        dm = DensityMatrix(nqubit=2)
        # generate random 4 x 4 unitary matrix
        op = randobj.rand_unit(4, fx_rng)

        with pytest.raises(AssertionError):
            dm.evolve_single(op, 2)
        with pytest.raises(ValueError):
            dm.evolve_single(op, 1)

    def test_evolve_single_success(self, fx_rng: Generator) -> None:
        # generate random 2 x 2 unitary matrix
        op = randobj.rand_unit(2, fx_rng)

        n = 10
        for i in range(n):
            sv = Statevector(nqubit=n)
            sv.evolve_single(op, i)
            expected_density_matrix = np.outer(
                sv.psi.astype(np.complex128, copy=False), sv.psi.conj().astype(np.complex128, copy=False)
            )
            dm = DensityMatrix(nqubit=n)
            dm.evolve_single(op, i)
            assert np.allclose(dm.rho, expected_density_matrix)

    def test_expectation_single_fail(self, fx_rng: Generator) -> None:
        nqb = 3
        dm = DensityMatrix(nqubit=nqb)

        # wrong dimensions
        # generate random 4 x 4 unitary matrix
        op = randobj.rand_unit(4, fx_rng)

        with pytest.raises(ValueError):
            dm.expectation_single(op, 2)
        with pytest.raises(ValueError):
            dm.expectation_single(op, 1)

        # wrong qubit indices
        op = randobj.rand_unit(2, fx_rng)
        with pytest.raises(ValueError):
            dm.expectation_single(op, -3)
        with pytest.raises(ValueError):
            dm.expectation_single(op, nqb + 3)

    def test_expectation_single_does_not_modify_state(self) -> None:
        dm = DensityMatrix(nqubit=1, data=BasicStates.PLUS)
        # Project on |0>: the density matrix now has trace 1/2.
        dm.evolve_single(np.array([[1, 0], [0, 0]], dtype=np.complex128), 0)
        rho = dm.rho.copy()
        assert np.isclose(dm.expectation_single(Ops.Z, 0), 1)
        assert np.allclose(dm.rho, rho)

    def test_expectation_single_success(self, fx_rng: Generator) -> None:
        """Compare with pure states."""
        nqb = int(fx_rng.integers(1, 4))
        # NOTE a statevector object so can't use its methods
        target_qubit = int(fx_rng.integers(low=0, high=nqb))

        psi = _randstate_raw(nqb, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))

        op = randobj.rand_unit(2, fx_rng)

        dm.expectation_single(op, target_qubit)

        # by hand: copy paste from SV backend

        psi1 = np.tensordot(op, psi.reshape((2,) * nqb), (1, target_qubit))
        psi1 = np.moveaxis(psi1, 0, target_qubit)
        psi1 = psi1.reshape(2**nqb)

        # watch out ordering. Expval unitary is cpx so psi1 on the right to match DM.
        assert np.allclose(np.dot(psi.conjugate(), psi1), dm.expectation_single(op, target_qubit))

    @pytest.mark.parametrize("n", range(3))
    def test_tensor_without_data_success(self, n: int) -> None:
        dm_a = DensityMatrix(nqubit=n)
        dm_b = DensityMatrix(nqubit=n + 1)
        dm_a.tensor(dm_b)
        assert dm_a.nqubit == 2 * n + 1
        assert dm_a.rho.shape == (2 ** (2 * n + 1), 2 ** (2 * n + 1))

    # TODO: Use pytest.mark.parametrize after refactoring randobj.rand_dm
    def test_tensor_with_data_success(self, fx_rng: Generator) -> None:
        for n in range(3):
            data_a = randobj.rand_dm(2**n, rng=fx_rng)
            dm_a = DensityMatrix(data=data_a)

            data_b = randobj.rand_dm(2 ** (n + 1), rng=fx_rng)
            dm_b = DensityMatrix(data=data_b)
            dm_a.tensor(dm_b)
            assert dm_a.nqubit == 2 * n + 1
            assert dm_a.rho.shape == (2 ** (2 * n + 1), 2 ** (2 * n + 1))
            assert np.allclose(dm_a.rho, np.kron(data_a, data_b))

    def test_cnot_fail(self) -> None:
        dm = DensityMatrix(nqubit=2)
        with pytest.raises(ValueError):
            dm.cnot((1, 1))
        with pytest.raises(ValueError):
            dm.cnot((-1, 1))
        with pytest.raises(ValueError):
            dm.cnot((1, -1))
        with pytest.raises(ValueError):
            dm.cnot((1, 2))
        with pytest.raises(ValueError):
            dm.cnot((2, 1))

    def test_cnot_success(self, fx_rng: Generator) -> None:
        dm = DensityMatrix(nqubit=2)
        dm_cnot = copy.copy(dm)
        dm_cnot.cnot((0, 1))
        expected_matrix = np.array([[1, 1, 1, 1] * 4]).reshape((4, 4)) / 4
        assert np.allclose(dm_cnot.rho, expected_matrix)
        dm_cnot.cnot((0, 1))
        assert np.allclose(dm_cnot.rho, dm.rho)

        # test on 2 qubits only
        psi: npt.NDArray[np.complex128] = _randstate_raw(2, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))
        edge = (0, 1)
        dm.cnot(edge)
        psi = psi.reshape((2, 2))
        psi = np.tensordot(CNOT_TENSOR, psi, ((2, 3), edge))
        psi = np.moveaxis(psi, (0, 1), edge)
        expected_matrix2 = np.outer(psi, psi.conj())
        assert np.allclose(dm.rho, expected_matrix2)

        # test on arbitrary number of qubits and random pair
        n = int(fx_rng.integers(2, 4))
        psi = _randstate_raw(n, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))

        # for test only. Sample distinct pairs (== without replacement).
        # https://docs.python.org/2/library/random.html#random.sample

        u, v = tuple(random.sample(range(n), 2))
        edge = (u, v)
        dm.cnot(edge)
        psi = psi.reshape((2,) * n)
        psi = np.tensordot(CNOT_TENSOR, psi, ((2, 3), edge))
        psi = np.moveaxis(psi, (0, 1), edge)
        expected_matrix3 = np.outer(psi, psi.conj())
        assert np.allclose(dm.rho, expected_matrix3)

    def test_swap_fail(self) -> None:
        dm = DensityMatrix(nqubit=2)
        with pytest.raises(ValueError):
            dm.swap((1, 1))
        with pytest.raises(ValueError):
            dm.swap((-1, 1))
        with pytest.raises(ValueError):
            dm.swap((1, -1))
        with pytest.raises(ValueError):
            dm.swap((1, 2))
        with pytest.raises(ValueError):
            dm.swap((2, 1))

    def test_swap_success(self, fx_rng: Generator) -> None:
        dm = DensityMatrix(nqubit=2)
        dm_swap = copy.copy(dm)
        dm_swap.swap((0, 1))
        expected_matrix = np.array([[1, 1, 1, 1] * 4]).reshape((4, 4)) / 4
        assert np.allclose(dm_swap.rho, expected_matrix)
        dm_swap.swap((0, 1))
        assert np.allclose(dm_swap.rho, dm.rho)

        psi = _randstate_raw(2, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))
        edge = (0, 1)
        dm.swap(edge)
        rho = dm.rho
        psi = psi.reshape((2, 2))
        psi = np.tensordot(SWAP_TENSOR, psi, ((2, 3), edge))
        psi = np.moveaxis(psi, (0, 1), edge)
        expected_matrix2 = np.outer(psi, psi.conj())
        assert np.allclose(rho, expected_matrix2)

    def test_entangle_fail(self) -> None:
        dm = DensityMatrix(nqubit=3)
        with pytest.raises(ValueError):
            dm.entangle((1, 1))
        with pytest.raises(ValueError):
            dm.entangle((1, 3))
        # with pytest.raises(ValueError):
        #    dm.entangle((0, 1, 2))

    def test_entangle_success(self, fx_rng: Generator) -> None:
        dm = DensityMatrix(nqubit=2)
        dm_entangle = copy.copy(dm)
        dm_entangle.entangle((0, 1))
        expected_matrix = np.array([[1, 1, 1, -1], [1, 1, 1, -1], [1, 1, 1, -1], [-1, -1, -1, 1]]) / 4
        assert np.allclose(dm_entangle.rho, expected_matrix)
        dm_entangle.entangle((0, 1))
        assert np.allclose(dm_entangle.rho, dm.rho)

        dm1 = DensityMatrix(nqubit=3)
        dm1.entangle((0, 1))
        dm1.entangle((2, 1))
        dm2 = DensityMatrix(nqubit=3)
        dm2.entangle((2, 1))
        dm2.entangle((0, 1))
        assert np.allclose(dm1.rho, dm2.rho)

        psi = _randstate_raw(2, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))
        edge = (0, 1)
        dm.entangle(edge)
        rho = dm.rho
        psi = psi.reshape((2, 2))
        psi = np.tensordot(CZ_TENSOR, psi, ((2, 3), edge))
        psi = np.moveaxis(psi, (0, 1), edge)
        expected_matrix2 = np.outer(psi, psi.conj())
        assert np.allclose(rho, expected_matrix2)

    def test_evolve_success(self, fx_rng: Generator) -> None:
        # single-qubit gate
        # check against evolve_single

        nqubits = int(fx_rng.integers(2, 4))
        nqubits_op = 1

        # random statevector
        psi = _randstate_raw(nqubits, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))

        # density matrix calculation
        init_dm = DensityMatrix(data=np.outer(psi, psi.conj()))

        op = randobj.rand_unit(2**nqubits_op, fx_rng)
        i = int(fx_rng.integers(0, nqubits))

        # need a list format for a single target
        dm = copy.copy(init_dm)
        dm.evolve(op, [i])
        dm_single = copy.copy(init_dm)
        dm_single.evolve_single(op, i)

        assert np.allclose(dm.rho, dm_single.rho)

        # 2-qubit gate

        nqubits = int(fx_rng.integers(2, 4))
        nqubits_op = 2

        # random unitary
        op = randobj.rand_unit(2**nqubits_op, fx_rng)

        # random pair of indices
        edge = tuple(random.sample(range(nqubits), 2))

        # random statevector to compare to
        psi = _randstate_raw(nqubits, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))

        # density matrix calculation
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))
        dm.evolve(op, edge)
        rho = dm.rho

        psi = psi.reshape((2,) * nqubits)
        psi = np.tensordot(op.reshape((2,) * 2 * nqubits_op), psi, ((2, 3), edge))
        psi = np.moveaxis(psi, (0, 1), edge)
        expected_matrix = np.outer(psi, psi.conj())
        assert np.allclose(rho, expected_matrix)

        # 3-qubit gate
        nqubits = int(fx_rng.integers(3, 5))
        nqubits_op = 3

        # random unitary
        op = randobj.rand_unit(2**nqubits_op, fx_rng)

        # 3 random indices
        targets = tuple(random.sample(range(nqubits), 3))

        # random statevector to compare to
        psi = _randstate_raw(nqubits, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))

        # density matrix calculation
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))
        dm.evolve(op, targets)
        rho = dm.rho

        psi = psi.reshape((2,) * nqubits)
        psi = np.tensordot(op.reshape((2,) * 2 * nqubits_op), psi, ((3, 4, 5), targets))
        psi = np.moveaxis(psi, (0, 1, 2), targets)
        expected_matrix = np.outer(psi, psi.conj())
        assert np.allclose(rho, expected_matrix)

    def test_evolve_fail(self, fx_rng: Generator) -> None:
        # test on 3-qubit gate just in case.
        nqubits = int(fx_rng.integers(3, 5))
        nqubits_op = 3

        # random unitary
        op = randobj.rand_unit(2**nqubits_op, fx_rng)
        # 3 random indices
        dm = DensityMatrix(nqubit=nqubits)

        # dimension mismatch
        with pytest.raises(ValueError):
            dm.evolve(op, (1, 1))
        with pytest.raises(ValueError):
            dm.evolve(op, (0, 1, 2, 3))
        # incorrect range
        with pytest.raises(ValueError):
            dm.evolve(op, (-1, 0, 1))
        # repeated index
        with pytest.raises(ValueError):
            dm.evolve(op, (0, 1, 1))

        # check not square matrix
        with pytest.raises(ValueError):
            dm.evolve(fx_rng.uniform(size=(2, 3)).astype(np.complex128), (0, 1))

        # check higher dimensional matrix
        with pytest.raises(ValueError):
            dm.evolve(fx_rng.uniform(size=(2, 2, 3)).astype(np.complex128), (0, 1))

        # check square but with incorrect dimension (non-qubit type)
        with pytest.raises(ValueError):
            dm.evolve(fx_rng.uniform(size=(5, 5)).astype(np.complex128), (0, 1))

    # TODO: the test for normalization is done at initialization with data.
    # Now check that all operations conserve the norm.
    def test_normalize(self, fx_rng: Generator) -> None:
        data = randobj.rand_dm(2 ** int(fx_rng.integers(2, 4)), rng=fx_rng)

        dm = DensityMatrix(data / data.trace())
        dm.normalize()
        assert np.allclose(np.trace(dm.rho), 1)

    def test_ptrace_fail(self) -> None:
        dm = DensityMatrix(nqubit=0)
        with pytest.raises(AssertionError):
            dm.ptrace((0,))
        dm = DensityMatrix(nqubit=2)
        with pytest.raises(AssertionError):
            dm.ptrace((2,))

    def test_ptrace(self) -> None:
        psi = np.kron(np.array([1, 0]), np.array([1, 1]) / np.sqrt(2))
        data = np.outer(psi, psi)
        dm = DensityMatrix(data=data)
        dm.ptrace((0,))
        expected_matrix = np.array([[0.5, 0.5], [0.5, 0.5]])
        assert np.allclose(dm.rho, expected_matrix)

        dm = DensityMatrix(data=data)
        dm.ptrace((1,))
        expected_matrix = np.array([[1, 0], [0, 0]])
        assert np.allclose(dm.rho, expected_matrix)

        dm = DensityMatrix(data=data)
        dm.ptrace((0, 1))
        expected_matrix = np.array([1])
        assert np.allclose(dm.rho, expected_matrix)

        dm = DensityMatrix(nqubit=4)
        dm.ptrace((0, 1, 2))
        expected_matrix = np.array([[1, 1], [1, 1]]) / 2
        assert np.allclose(dm.rho, expected_matrix)

        dm = DensityMatrix(nqubit=4)
        dm.ptrace((0, 1, 2, 3))
        expected_matrix = np.array([1])
        assert np.allclose(dm.rho, expected_matrix)

        psi = np.kron(np.kron(np.array([1, np.sqrt(2)]) / np.sqrt(3), np.array([1, 0])), np.array([0, 1]))
        data = np.outer(psi, psi)
        dm = DensityMatrix(data=data)
        dm.ptrace((2,))
        expected_matrix = np.array(
            [[1 / 3, 0, np.sqrt(2) / 3, 0], [0, 0, 0, 0], [np.sqrt(2) / 3, 0, 2 / 3, 0], [0, 0, 0, 0]],
        )
        assert np.allclose(dm.rho, expected_matrix)

    def test_apply_dephasing_channel(self, fx_rng: Generator) -> None:
        # check on single qubit first
        # # create random density matrix
        # data = randobj.rand_herm(2 ** fx_rng.integers(2, 4))
        dm = DensityMatrix(randobj.rand_dm(2, fx_rng))

        # copy of initial dm
        rho_test = dm.rho

        # create dephasing channel
        prob = fx_rng.uniform()
        dephase_channel = dephasing_channel(prob)

        # useless since checked in apply_channel method.
        assert isinstance(dephase_channel, KrausChannel)

        # apply channel. list with single element needed.
        # if Channel.nqubit == 1 use list with single element.
        dm.apply_channel(dephase_channel, [0])
        identity = np.array([[1.0, 0.0], [0.0, 1.0]])

        # compare
        expected_dm = (
            np.sqrt(1 - prob) ** 2 * identity @ rho_test @ identity.conj().T
            + np.sqrt(prob) ** 2 * Ops.Z @ rho_test @ Ops.Z.conj().T
        )

        assert np.allclose(expected_dm.trace(), 1.0)
        assert np.allclose(dm.rho, expected_dm)

        nqubits = int(fx_rng.integers(2, 5))

        i = int(fx_rng.integers(0, nqubits))

        # create random density matrix from statevector

        # random statevector to compare to
        psi = _randstate_raw(nqubits, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))

        # build DensityMatrix
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))

        # create dephasing channel
        prob = fx_rng.uniform()
        dephase_channel = dephasing_channel(prob)

        # useless since checked in apply_channel method.
        assert isinstance(dephase_channel, KrausChannel)

        # apply channel. list with single element needed.
        # if Channel.nqubit == 1 use list with single element.
        dm.apply_channel(dephase_channel, [i])

        # compute on the statevector
        # psi.reshape((2,) * nqubits)
        # tmp = np.zeros(psi.shape)

        identity = np.array([[1.0, 0.0], [0.0, 1.0]])

        # by hand: operator list and gate application
        psi_evolved = np.tensordot(identity, psi.reshape((2,) * nqubits), (1, i))
        psi_evolved = np.moveaxis(psi_evolved, 0, i)

        psi_evolvedb = np.tensordot(Ops.Z, psi.reshape((2,) * nqubits), (1, i))
        psi_evolvedb = np.moveaxis(psi_evolvedb, 0, i)

        # compute final density matrix
        psi_evolved = np.reshape(psi_evolved, (2**nqubits))
        psi_evolvedb = np.reshape(psi_evolvedb, (2**nqubits))
        expected_dm = np.sqrt(1 - prob) ** 2 * np.outer(psi_evolved, psi_evolved.conj()) + np.sqrt(
            prob,
        ) ** 2 * np.outer(psi_evolvedb, psi_evolvedb.conj())

        # compare
        assert np.allclose(expected_dm.trace(), 1.0)
        assert np.allclose(dm.rho, expected_dm)

    def test_apply_depolarising_channel(self, fx_rng: Generator) -> None:
        # check on single qubit first
        # # create random density matrix
        # data = randobj.rand_herm(2 ** fx_rng.integers(2, 4))
        dm = DensityMatrix(randobj.rand_dm(2, fx_rng))

        # copy of initial dm
        rho_test = dm.rho

        # create dephasing channel
        prob = fx_rng.uniform()
        depol_channel = depolarising_channel(prob)

        # useless since checked in apply_channel method.
        assert isinstance(depol_channel, KrausChannel)

        # apply channel. list with single element needed.
        # if Channel.nqubit == 1 use list with single element.
        dm.apply_channel(depol_channel, [0])
        identity = np.array([[1.0, 0.0], [0.0, 1.0]])

        # compare
        expected_dm = (
            np.sqrt(1 - prob) ** 2 * identity @ rho_test @ identity.conj().T
            + np.sqrt(prob / 3.0) ** 2 * Ops.X @ rho_test @ Ops.X.conj().T
            + np.sqrt(prob / 3.0) ** 2 * Ops.Y @ rho_test @ Ops.Y.conj().T
            + np.sqrt(prob / 3.0) ** 2 * Ops.Z @ rho_test @ Ops.Z.conj().T
        )

        assert np.allclose(expected_dm.trace(), 1.0)
        assert np.allclose(dm.rho, expected_dm)

        # chek against statevector backend by hand for now.
        # create random density matrix

        nqubits = int(fx_rng.integers(2, 5))

        # target qubit index
        i = int(fx_rng.integers(0, nqubits))

        # create random density matrix from statevector

        # random statevector to compare to
        psi = _randstate_raw(nqubits, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))

        # build DensityMatrix
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))

        # create dephasing channel
        prob = fx_rng.uniform()
        depol_channel = depolarising_channel(prob)

        # useless since checked in apply_channel method.
        assert isinstance(depol_channel, KrausChannel)

        # apply channel. list with single element needed.
        # if Channel.nqubit == 1 use list with single element.
        dm.apply_channel(depol_channel, [i])

        # compute on the statevector
        # psi.reshape((2,) * nqubits)
        # tmp = np.zeros(psi.shape)

        identity = np.array([[1.0, 0.0], [0.0, 1.0]])

        # by hand: operator list and gate application
        psi_evolved = np.tensordot(identity, psi.reshape((2,) * nqubits), (1, i))
        psi_evolved = np.moveaxis(psi_evolved, 0, i)

        psi_evolvedb = np.tensordot(Ops.X, psi.reshape((2,) * nqubits), (1, i))
        psi_evolvedb = np.moveaxis(psi_evolvedb, 0, i)

        psi_evolvedc = np.tensordot(Ops.Y, psi.reshape((2,) * nqubits), (1, i))
        psi_evolvedc = np.moveaxis(psi_evolvedc, 0, i)

        psi_evolvedd = np.tensordot(Ops.Z, psi.reshape((2,) * nqubits), (1, i))
        psi_evolvedd = np.moveaxis(psi_evolvedd, 0, i)

        # compute final density matrix
        psi_evolved = np.reshape(psi_evolved, (2**nqubits))
        psi_evolvedb = np.reshape(psi_evolvedb, (2**nqubits))
        psi_evolvedc = np.reshape(psi_evolvedc, (2**nqubits))
        psi_evolvedd = np.reshape(psi_evolvedd, (2**nqubits))

        expected_dm = (
            np.sqrt(1 - prob) ** 2 * np.outer(psi_evolved, psi_evolved.conj())
            + np.sqrt(prob / 3.0) ** 2 * np.outer(psi_evolvedb, psi_evolvedb.conj())
            + np.sqrt(prob / 3.0) ** 2 * np.outer(psi_evolvedc, psi_evolvedc.conj())
            + np.sqrt(prob / 3.0) ** 2 * np.outer(psi_evolvedd, psi_evolvedd.conj())
        )

        # compare
        assert np.allclose(expected_dm.trace(), 1.0)
        assert np.allclose(dm.rho, expected_dm)

    def test_apply_amplitude_damping_channel(self, fx_rng: Generator) -> None:
        # check on single qubit first, against the by-hand Kraus sum
        dm = DensityMatrix(randobj.rand_dm(2, fx_rng))
        rho_test = np.asarray(dm.rho, dtype=np.complex128)

        gamma = fx_rng.uniform()
        ad_channel = amplitude_damping_channel(gamma)

        assert isinstance(ad_channel, KrausChannel)

        dm.apply_channel(ad_channel, [0])

        k1 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=np.complex128)
        k2 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
        expected_dm = k1 @ rho_test @ k1.conj().T + k2 @ rho_test @ k2.conj().T

        assert np.allclose(expected_dm.trace(), 1.0)
        assert np.allclose(dm.rho, expected_dm)

        # check embedded in a larger random register
        nqubits = int(fx_rng.integers(2, 5))
        i = int(fx_rng.integers(0, nqubits))

        psi = _randstate_raw(nqubits, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))

        gamma = fx_rng.uniform()
        ad_channel = amplitude_damping_channel(gamma)
        dm.apply_channel(ad_channel, [i])

        expected_dm = np.zeros((2**nqubits, 2**nqubits), dtype=np.complex128)
        for elem in ad_channel:
            psi_evolved = np.tensordot(elem.operator, psi.reshape((2,) * nqubits), (1, i))
            psi_evolved = np.moveaxis(psi_evolved, 0, i).reshape(2**nqubits)
            expected_dm += elem.coef * np.conj(elem.coef) * np.outer(psi_evolved, psi_evolved.conj())

        assert np.allclose(expected_dm.trace(), 1.0)
        assert np.allclose(dm.rho, expected_dm)

    @pytest.mark.parametrize("gamma", [0.0, 0.2, 0.5, 0.9, 1.0])
    def test_amplitude_damping_ground_state_fixed(self, gamma: float) -> None:
        # ``|0><0|`` is a fixed point of amplitude damping for any gamma.
        ket0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
        dm = DensityMatrix(data=BasicStates.ZERO)
        dm.apply_channel(amplitude_damping_channel(gamma), [0])
        assert np.allclose(dm.rho, ket0)

    @pytest.mark.parametrize("gamma", [0.0, 0.2, 0.5, 0.9, 1.0])
    def test_amplitude_damping_excited_state_decays(self, gamma: float) -> None:
        # ``|1><1| -> (1 - gamma)|1><1| + gamma|0><0|`` (directional T1 decay).
        ket0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
        ket1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
        dm = DensityMatrix(data=BasicStates.ONE)
        dm.apply_channel(amplitude_damping_channel(gamma), [0])
        assert np.allclose(dm.rho, (1 - gamma) * ket1 + gamma * ket0)

    @pytest.mark.parametrize("gamma", [0.1, 0.4, 0.8])
    def test_amplitude_damping_coherence_decay(self, gamma: float) -> None:
        # Off-diagonal coherences scale by ``sqrt(1 - gamma)`` (distinct from dephasing).
        dm = DensityMatrix(data=BasicStates.PLUS)
        dm.apply_channel(amplitude_damping_channel(gamma), [0])
        assert np.isclose(dm.rho[0, 1], np.sqrt(1 - gamma) / 2)
        assert np.isclose(dm.rho[1, 0], np.sqrt(1 - gamma) / 2)

    @pytest.mark.parametrize("gamma", [0.0, 0.25, 0.6, 1.0])
    def test_apply_two_qubit_amplitude_damping_channel(self, gamma: float, fx_rng: Generator) -> None:
        # The two-qubit channel equals independent damping on each factor.
        a = _randstate_raw(1, fx_rng)
        a /= np.sqrt(np.sum(np.abs(a) ** 2))
        b = _randstate_raw(1, fx_rng)
        b /= np.sqrt(np.sum(np.abs(b) ** 2))
        rho_a = np.outer(a, a.conj())
        rho_b = np.outer(b, b.conj())

        dm = DensityMatrix(data=np.kron(rho_a, rho_b))
        dm.apply_channel(two_qubit_amplitude_damping_channel(gamma), [0, 1])

        k1 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=np.complex128)
        k2 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)

        def single(rho: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
            return k1 @ rho @ k1.conj().T + k2 @ rho @ k2.conj().T

        expected = np.kron(single(rho_a), single(rho_b))

        assert np.allclose(expected.trace(), 1.0)
        assert np.allclose(dm.rho, expected)

    def test_apply_random_channel_one_qubit(self, fx_rng: Generator) -> None:
        """Test using complex parameters."""
        # check against statevector backend by hand for now.
        # create random density matrix

        nqubits = int(fx_rng.integers(2, 5))
        # identity = np.array([[1.0, 0.0], [0.0, 1.0]])

        # target qubit index
        i = int(fx_rng.integers(0, nqubits))

        # create random density matrix from statevector

        # random statevector to compare to
        psi = _randstate_raw(nqubits, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))

        # build DensityMatrix
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))

        # create random channel
        # random_channel utility already checked for type and such
        # here dim = 2 (single qubit) and rank is between 1 and 4
        nqb = 1
        dim = 2**nqb
        rk = int(fx_rng.integers(1, dim**2 + 1))
        channel = randobj.rand_channel_kraus(dim=dim, rank=rk, rng=fx_rng)

        # apply channel. list with single element needed.
        # if Channel.nqubit == 1 use list with single element.
        dm.apply_channel(channel, [i])

        # compute on the statevector
        # psi.reshape((2,) * nqubits)
        # tmp = np.zeros(psi.shape)

        # initialize. NOT a DM object, just a matrix.
        expected_dm = np.zeros((2**nqubits, 2**nqubits), dtype=np.complex128)

        for elem in channel:  # kraus_ops is a list of dicts
            psi_evolved = np.tensordot(elem.operator, psi.reshape((2,) * nqubits), (1, i))
            psi_evolved = np.moveaxis(psi_evolved, 0, i)
            expected_dm += elem.coef * np.conj(elem.coef) * np.outer(psi_evolved, np.conj(psi_evolved))

        # compare
        assert np.allclose(expected_dm.trace(), 1.0)
        assert np.allclose(dm.rho, expected_dm)

    def test_apply_random_channel_two_qubits(self, fx_rng: Generator) -> None:
        """Test random 2-qubit channel on a rank 1 dm (pure state)."""
        nqubits = int(fx_rng.integers(2, 5))

        # target qubits indices
        qubits = tuple(random.sample(range(nqubits), 2))

        # create random density matrix from statevector
        # random statevector to compare to
        psi = _randstate_raw(nqubits, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        # build DensityMatrix
        dm = DensityMatrix(data=np.outer(psi, psi.conj()))

        # create random channel
        # for 2 qubits, rank between 1 and 16
        # number of qubits it acts on
        nqb = 2
        dim = 2**nqb
        rk = int(fx_rng.integers(1, dim**2 + 1))
        channel = randobj.rand_channel_kraus(dim=dim, rank=rk, rng=fx_rng)

        dm.apply_channel(channel, qubits)

        # initialize. NOT a DM object, just a matrix.
        expected_dm = np.zeros((2**nqubits, 2**nqubits), dtype=np.complex128)
        # reshape statevec since not in tensor format
        for elem in channel:  # kraus_ops is a list of dicts
            psi_evolved = np.tensordot(
                elem.operator.reshape((2,) * 2 * nqb),
                psi.reshape((2,) * nqubits),
                ((2, 3), qubits),
            )
            psi_evolved = np.moveaxis(psi_evolved, (0, 1), qubits)
            expected_dm += elem.coef * np.conj(elem.coef) * np.outer(psi_evolved, np.conj(psi_evolved))

        assert np.allclose(expected_dm.trace(), 1.0)
        assert np.allclose(dm.rho, expected_dm)

    def test_apply_channel_fail(self, fx_rng: Generator) -> None:
        """Test apply a channel that is not a Channel object."""
        nqubits = int(fx_rng.integers(2, 5))
        # i = fx_rng.integers(0, nqubits)

        psi = _randstate_raw(nqubits, fx_rng)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))

        # build DensityMatrix
        DensityMatrix(data=np.outer(psi, psi.conj()))

        # with pytest.raises(TypeError):
        #    dm.apply_channel("a", [i])


class TestDensityMatrixBackend:
    """Test for DensityMatrixBackend class."""

    # test initialization only
    def test_init_success(self, fx_rng: Generator, hadamardpattern: Pattern, randpattern: Pattern, nqb: int) -> None:
        # plus state (default)
        backend = DensityMatrixBackend()
        backend.add_nodes(hadamardpattern.input_nodes)
        dm = DensityMatrix(nqubit=1)
        assert np.allclose(dm.rho, backend.state.rho)
        # assert backend.state.nqubit == 1
        assert backend.state.dims() == (2, 2)

        # minus state
        backend = DensityMatrixBackend()
        backend.add_nodes(randpattern.input_nodes, data=BasicStates.MINUS)
        dm = DensityMatrix(nqubit=nqb, data=BasicStates.MINUS)
        assert np.allclose(dm.rho, backend.state.rho)
        # assert backend.state.nqubit == 1
        assert backend.state.dims() == (2**nqb, 2**nqb)

        rand_angles = fx_rng.random(nqb) * 2 * ANGLE_PI
        rand_planes = fx_rng.choice(np.array(Plane), nqb)
        states = [PlanarState(plane=i, angle=j) for i, j in zip(rand_planes, rand_angles, strict=True)]

        expected_dm = DensityMatrix(data=states).rho

        backend = DensityMatrixBackend()
        backend.add_nodes(randpattern.input_nodes, data=states)
        dm = backend.state

        assert dm.dims() == (2**nqb, 2**nqb)
        assert np.allclose(dm.rho, expected_dm)
        assert backend.nqubit == nqb

    def test_init_fail(self, fx_rng: Generator, nqb: int, randpattern: Pattern) -> None:
        rand_angles = fx_rng.random(nqb + 1) * 2 * ANGLE_PI
        rand_planes = fx_rng.choice(np.array(Plane), nqb + 1)
        states = [PlanarState(plane=i, angle=j) for i, j in zip(rand_planes, rand_angles, strict=True)]

        # test init from State Iterable with incorrect size
        backend = DensityMatrixBackend()
        with pytest.raises(ValueError):
            backend.add_nodes(randpattern.input_nodes, data=states)

    def test_init_success_2(self) -> None:
        circ = Circuit(1)
        circ.rx(0, ANGLE_PI / 2)
        pattern = circ.transpile().pattern
        backend = DensityMatrixBackend()
        backend.add_nodes(pattern.input_nodes)
        assert list(backend.node_index) == [0]
        assert backend.nqubit == 1

    def test_add_nodes(self) -> None:
        circ = Circuit(1)
        pattern = circ.transpile().pattern
        backend = DensityMatrixBackend()
        backend.add_nodes(pattern.input_nodes)
        backend.add_nodes([1])
        expected_matrix = np.array([0.25] * 16).reshape(4, 4)
        assert np.allclose(backend.state.rho, expected_matrix)

    def test_entangle_nodes(self) -> None:
        circ = Circuit(1)
        pattern = circ.transpile().pattern
        backend = DensityMatrixBackend()
        backend.add_nodes(pattern.input_nodes)
        backend.add_nodes([1])
        backend.entangle_nodes((0, 1))
        expected_matrix = np.array([[1, 1, 1, -1], [1, 1, 1, -1], [1, 1, 1, -1], [-1, -1, -1, 1]]) / 4
        assert np.allclose(backend.state.rho, expected_matrix)

        backend.entangle_nodes((0, 1))
        assert np.allclose(backend.state.rho, np.array([0.25] * 16).reshape(4, 4))

    @pytest.mark.parametrize("outcome", [0, 1])
    def test_measure(self, outcome: Outcome) -> None:
        measure_method = DefaultMeasureMethod()
        backend = DensityMatrixBackend(branch_selector=ConstBranchSelector(outcome))
        backend.add_nodes([0])
        backend.add_nodes([1, 2])
        backend.entangle_nodes((0, 1))
        backend.entangle_nodes((1, 2))
        measure_method.measure(backend, command.M(0))
        expected_matrix = (
            np.kron(np.array([[0, 0], [0, 1]]), np.array([[0.5, -0.5], [-0.5, 0.5]]))
            if outcome
            else np.kron(np.array([[1, 0], [0, 0]]), np.ones((2, 2)) / 2)
        )
        assert np.allclose(backend.state.rho, expected_matrix)


@pytest.mark.parametrize("permutation", tuple(itertools.permutations(range(3))))
def test_permute(fx_rng: Generator, permutation: Sequence[int]) -> None:
    nqubits = len(permutation)
    dm = DensityMatrix(rand_state_vector(nqubits, fx_rng))
    dm_ref = copy.copy(dm)
    dm.permute(permutation)
    permute_with_swap(dm_ref, permutation)
    assert np.array_equal(dm.rho, dm_ref.rho)


def test_permute_bad_permutation() -> None:
    dm = DensityMatrix(nqubit=2)
    with pytest.raises(ValueError, match="Permutation has length"):
        dm.permute([0])
    with pytest.raises(ValueError, match="not a permutation"):
        dm.permute([1, 2])
