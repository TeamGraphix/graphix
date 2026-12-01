from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import graphix.random_objects as randobj
from graphix.channels import (
    KrausChannel,
    KrausData,
    amplitude_damping_channel,
    dephasing_channel,
    depolarising_channel,
    pauli_channel,
    two_qubit_amplitude_damping_channel,
    two_qubit_depolarising_channel,
    two_qubit_depolarising_tensor_channel,
)
from graphix.ops import Ops
from graphix.sim.density_matrix import DensityMatrix

if TYPE_CHECKING:
    from numpy.random import Generator


class TestChannel:
    """Tests for Channel class."""

    def test_init_with_data_success(self, fx_rng: Generator) -> None:
        """Test for successful intialization."""
        prob = fx_rng.uniform()
        mychannel = KrausChannel(
            [
                KrausData(np.sqrt(1 - prob), np.array([[1.0, 0.0], [0.0, 1.0]])),
                KrausData(np.sqrt(prob), np.array([[1.0, 0.0], [0.0, -1.0]])),
            ],
        )
        assert isinstance(mychannel.nqubit, int)
        assert mychannel.nqubit == 1
        assert len(mychannel) == 2

    def test_init_with_data_fail(self, fx_rng: Generator) -> None:
        """Test for unsuccessful intialization."""
        prob = fx_rng.uniform()

        # empty data
        with pytest.raises(ValueError):
            _ = KrausChannel([])

        # incorrect operator dimension
        with pytest.raises(ValueError):
            _ = KrausChannel(
                [
                    KrausData(np.sqrt(1 - prob), np.array([1.0, 0.0])),
                    KrausData(np.sqrt(prob), np.array([[1.0, 0.0], [0.0, -1.0]])),
                ],
            )

        # incorrect operator dimension: square but not qubits
        with pytest.raises(ValueError):
            _ = KrausChannel(
                [
                    KrausData(np.sqrt(1 - prob), fx_rng.uniform(size=(3, 3))),
                    KrausData(np.sqrt(prob), fx_rng.uniform(size=(3, 3))),
                ],
            )

        # doesn't square to 1. Not normalized. Parameter.
        with pytest.raises(ValueError):
            _ = KrausChannel(
                [
                    KrausData(2 * np.sqrt(1 - prob), np.array([[1.0, 0.0], [0.0, 1.0]])),
                    KrausData(np.sqrt(prob), np.array([[1.0, 0.0], [0.0, -1.0]])),
                ],
            )

        # doesn't square to 1. Not normalized. Operator.
        with pytest.raises(ValueError):
            _ = KrausChannel(
                [
                    KrausData(np.sqrt(1 - prob), np.array([[1.0, 0.0], [0.0, 1.0]])),
                    KrausData(np.sqrt(prob), np.array([[1.0, 3.0], [0.0, -1.0]])),
                ],
            )

        # incorrect rank (number of kraus_operators)
        # use a random channel to do that.
        with pytest.raises(ValueError):
            randobj.rand_channel_kraus(dim=2**2, rank=20, rng=fx_rng)

    def test_dephasing_channel(self, fx_rng: Generator) -> None:
        prob = fx_rng.uniform()
        data = [
            KrausData(np.sqrt(1 - prob), np.array([[1.0, 0.0], [0.0, 1.0]])),
            KrausData(np.sqrt(prob), Ops.Z),
        ]
        dephase_channel = dephasing_channel(prob)
        assert isinstance(dephase_channel, KrausChannel)
        assert dephase_channel.nqubit == 1
        assert len(dephase_channel) == 2

        for i in range(len(dephase_channel)):
            assert np.allclose(dephase_channel[i].coef, data[i].coef)
            assert np.allclose(dephase_channel[i].operator, data[i].operator)

    def test_depolarising_channel(self, fx_rng: Generator) -> None:
        prob = fx_rng.uniform()
        data = [
            KrausData(np.sqrt(1 - prob), Ops.I),
            KrausData(np.sqrt(prob / 3.0), Ops.X),
            KrausData(np.sqrt(prob / 3.0), Ops.Y),
            KrausData(np.sqrt(prob / 3.0), Ops.Z),
        ]

        depol_channel = depolarising_channel(prob)

        assert isinstance(depol_channel, KrausChannel)
        assert depol_channel.nqubit == 1
        assert len(depol_channel) == 4

        for i in range(len(depol_channel)):
            assert np.allclose(depol_channel[i].coef, data[i].coef)
            assert np.allclose(depol_channel[i].operator, data[i].operator)

    def test_pauli_channel(self, fx_rng: Generator) -> None:
        px, py, pz = fx_rng.dirichlet([1.0, 1.0, 1.0, 1.0])[:3]
        p_i = 1.0 - (px + py + pz)
        data = [
            KrausData(np.sqrt(p_i), Ops.I),
            KrausData(np.sqrt(px), Ops.X),
            KrausData(np.sqrt(py), Ops.Y),
            KrausData(np.sqrt(pz), Ops.Z),
        ]

        channel = pauli_channel(px, py, pz)

        assert isinstance(channel, KrausChannel)
        assert channel.nqubit == 1
        assert len(channel) == 4

        for i in range(len(channel)):
            assert np.allclose(channel[i].coef, data[i].coef)
            assert np.allclose(channel[i].operator, data[i].operator)

        dm = DensityMatrix(data=np.array([np.cos(0.3), np.sin(0.3) * np.exp(1j * 0.7)]))
        rho = dm.rho.astype(np.complex128)
        dm.apply_channel(channel, [0])
        expected = p_i * rho + px * (Ops.X @ rho @ Ops.X) + py * (Ops.Y @ rho @ Ops.Y) + pz * (Ops.Z @ rho @ Ops.Z)
        assert np.allclose(dm.rho, expected)

        # Boundary and silent-normalization cases
        max_mixed_channel = pauli_channel(0.25, 0.25, 0.25)
        for item in max_mixed_channel:
            assert np.allclose(item.coef, 0.5)
        dm_max_mixed = DensityMatrix(data=rho)
        dm_max_mixed.apply_channel(max_mixed_channel, [0])
        assert np.allclose(dm_max_mixed.rho, 0.5 * Ops.I)

        identity_channel = pauli_channel(0.0, 0.0, 0.0)
        assert np.allclose(identity_channel[0].coef, 1.0)

        unit_sum_channel = pauli_channel(0.1, 0.2, 0.7)
        assert np.allclose(unit_sum_channel[0].coef, 0.0)

        with pytest.raises(ValueError, match="sum of probabilities"):
            pauli_channel(0.5, 0.5, 0.5)

        with pytest.raises(ValueError, match="probability"):
            pauli_channel(-0.1, 0.2, 0.2)

    def test_2_qubit_depolarising_channel(self, fx_rng: Generator) -> None:
        prob = fx_rng.uniform()
        data = [
            KrausData(np.sqrt(1 - prob), np.kron(Ops.I, Ops.I)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.X, Ops.X)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.Z, Ops.Z)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.X, Ops.I)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.Y, Ops.Y)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.Y, Ops.I)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.Z, Ops.I)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.I, Ops.X)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.I, Ops.Y)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.I, Ops.Z)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.X, Ops.Y)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.X, Ops.Z)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.Y, Ops.X)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.Y, Ops.Z)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.Z, Ops.Y)),
            KrausData(np.sqrt(prob / 15.0), np.kron(Ops.Z, Ops.X)),
        ]

        depol_channel_2_qubit = two_qubit_depolarising_channel(prob)

        assert isinstance(depol_channel_2_qubit, KrausChannel)
        assert depol_channel_2_qubit.nqubit == 2
        assert len(depol_channel_2_qubit) == 16

        for i in range(len(depol_channel_2_qubit)):
            assert np.allclose(depol_channel_2_qubit[i].coef, data[i].coef)
            assert np.allclose(depol_channel_2_qubit[i].operator, data[i].operator)

    def test_2_qubit_depolarising_tensor_channel(self, fx_rng: Generator) -> None:
        prob = fx_rng.uniform()
        data = [
            KrausData(1 - prob, np.kron(Ops.I, Ops.I)),
            KrausData(prob / 3.0, np.kron(Ops.X, Ops.X)),
            KrausData(prob / 3.0, np.kron(Ops.Y, Ops.Y)),
            KrausData(prob / 3.0, np.kron(Ops.Z, Ops.Z)),
            KrausData(np.sqrt(1 - prob) * np.sqrt(prob / 3.0), np.kron(Ops.X, Ops.I)),
            KrausData(np.sqrt(1 - prob) * np.sqrt(prob / 3.0), np.kron(Ops.Y, Ops.I)),
            KrausData(np.sqrt(1 - prob) * np.sqrt(prob / 3.0), np.kron(Ops.Z, Ops.I)),
            KrausData(np.sqrt(1 - prob) * np.sqrt(prob / 3.0), np.kron(Ops.I, Ops.X)),
            KrausData(np.sqrt(1 - prob) * np.sqrt(prob / 3.0), np.kron(Ops.I, Ops.Y)),
            KrausData(np.sqrt(1 - prob) * np.sqrt(prob / 3.0), np.kron(Ops.I, Ops.Z)),
            KrausData(prob / 3.0, np.kron(Ops.X, Ops.Y)),
            KrausData(prob / 3.0, np.kron(Ops.X, Ops.Z)),
            KrausData(prob / 3.0, np.kron(Ops.Y, Ops.X)),
            KrausData(prob / 3.0, np.kron(Ops.Y, Ops.Z)),
            KrausData(prob / 3.0, np.kron(Ops.Z, Ops.X)),
            KrausData(prob / 3.0, np.kron(Ops.Z, Ops.Y)),
        ]

        depol_tensor_channel_2_qubit = two_qubit_depolarising_tensor_channel(prob)

        assert isinstance(depol_tensor_channel_2_qubit, KrausChannel)
        assert depol_tensor_channel_2_qubit.nqubit == 2
        assert len(depol_tensor_channel_2_qubit) == 16

        for i in range(len(depol_tensor_channel_2_qubit)):
            assert np.allclose(depol_tensor_channel_2_qubit[i].coef, data[i].coef)
            assert np.allclose(depol_tensor_channel_2_qubit[i].operator, data[i].operator)

    def test_amplitude_damping_channel(self, fx_rng: Generator) -> None:
        gamma = fx_rng.uniform()
        data = [
            KrausData(1.0, np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=np.complex128)),
            KrausData(1.0, np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)),
        ]

        ad_channel = amplitude_damping_channel(gamma)

        assert isinstance(ad_channel, KrausChannel)
        assert ad_channel.nqubit == 1
        assert len(ad_channel) == 2

        for i in range(len(ad_channel)):
            assert np.allclose(ad_channel[i].coef, data[i].coef)
            assert np.allclose(ad_channel[i].operator, data[i].operator)

    def test_2_qubit_amplitude_damping_channel(self, fx_rng: Generator) -> None:
        gamma = fx_rng.uniform()
        k1 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=np.complex128)
        k2 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
        data = [
            KrausData(1.0, np.kron(k1, k1)),
            KrausData(1.0, np.kron(k1, k2)),
            KrausData(1.0, np.kron(k2, k1)),
            KrausData(1.0, np.kron(k2, k2)),
        ]

        ad_channel_2_qubit = two_qubit_amplitude_damping_channel(gamma)

        assert isinstance(ad_channel_2_qubit, KrausChannel)
        assert ad_channel_2_qubit.nqubit == 2
        assert len(ad_channel_2_qubit) == 4

        for i in range(len(ad_channel_2_qubit)):
            assert np.allclose(ad_channel_2_qubit[i].coef, data[i].coef)
            assert np.allclose(ad_channel_2_qubit[i].operator, data[i].operator)
