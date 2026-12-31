from collections.abc import Iterator, Mapping, Sequence
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
from cotengra.oe import PathOptimizer
from matplotlib.axes import Axes
from quimb import oset

class Tensor:
    data: npt.NDArray[np.generic]

    def __init__(
        self,
        data: float | Tensor | npt.NDArray[np.generic] = 1.0,
        inds: Sequence[str] = (),
        tags: Sequence[str] | None = None,
        left_inds: Sequence[str] | None = None,
    ) -> None: ...
    def add_tag(self, tag: str) -> None: ...
    def draw(self, legend: bool | str = "auto", title: str | None = None, ax: Axes | None = None) -> None: ...
    def reindex(self, retag_map: Mapping[str, str], inplace: bool = False) -> Tensor: ...
    def retag(self, retag_map: Mapping[str, str], inplace: bool = False) -> Tensor: ...
    def split(
        self,
        left_inds: str | Sequence[str],
        max_bond: int | None = None,
        bond_ind: str | None = None,
        right_inds: str | Sequence[str] | None = None,
    ) -> TensorNetwork: ...
    @property
    def H(self) -> Tensor: ...  # noqa: N802

class TensorNetwork:
    tensor_map: dict[str, Tensor]
    tag_map: dict[str, str]

    def __init__(
        self,
        ts: Sequence[Tensor | TensorNetwork] | TensorNetwork = (),
        *,
        virtual: bool = False,
        check_collisions: bool = True,
    ) -> None: ...
    def _get_tids_from_tags(
        self, tags: Sequence[str] | str | int | None, which: Literal["all", "any", "!all", "!any"] = "all"
    ) -> oset[str]: ...
    def _get_tids_from_inds(
        self, inds: Sequence[str] | str | int | None, which: Literal["all", "any", "!all", "!any"] = "all"
    ) -> oset[str]: ...
    def _get_subgraph_tids(self, tids: oset[str]) -> oset[str]: ...
    def _select_tids(self, tids: oset[str], virtual: bool = True) -> Self: ...
    def __iter__(self) -> Iterator[Tensor]: ...
    def add(
        self,
        t: Tensor | TensorNetwork | Sequence[Tensor | TensorNetwork],
        virtual: bool = False,
        check_collisions: bool = True,
    ) -> None: ...
    def add_tensor(self, tensor: Tensor, tid: str | None = None, virtual: bool = False) -> None: ...
    def add_tensor_network(self, tn: TensorNetwork, virtual: bool = False, check_collisions: bool = False) -> None: ...
    def conj(self) -> TensorNetwork: ...
    def contract(
        self,
        *others: Sequence[TensorNetwork],
        output_inds: Sequence[str] | None = None,
        optimize: str | PathOptimizer | None = None,
    ) -> float: ...
    def copy(self, virtual: bool = False, deep: bool = False) -> TensorNetwork: ...
    def draw(
        self,
        color: list[str] | None = None,
        *,
        show_inds: bool | None = None,
        show_tags: bool | None = None,
        legend: bool | str = "auto",
        iterations: int | Literal["auto"] = "auto",
        k: float | None = None,
        title: str | None = None,
        ax: Axes | None = None,
    ) -> None: ...
    def full_simplify(
        self,
        seq: str = "ADCR",
        output_inds: Sequence[str] | None = None,
        atol: float = 1e-12,
        equalize_norms: bool = False,
        inplace: bool = False,
        progbar: bool = False,
    ) -> Self: ...
    def reindex(self, index_map: Mapping[str, str], inplace: bool = False) -> Self: ...
    def split(
        self,
        left_inds: str | Sequence[str],
        max_bond: int | None = None,
        bond_ind: str | None = None,
        right_inds: str | Sequence[str] | None = None,
    ) -> TensorNetwork: ...
    def to_dense(
        self, *inds_seq: Sequence[str], optimize: str | PathOptimizer | None = None
    ) -> npt.NDArray[np.generic]: ...
    @property
    def tensors(self) -> tuple[Tensor, ...]: ...

def rand_uuid(base: str = "") -> str: ...
def rand_tensor(shape: Sequence[int], inds: Sequence[str] | str) -> Tensor: ...
