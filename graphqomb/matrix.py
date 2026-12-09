"""Matrix utilities.

This module provides:

- `is_unitary`: check if a matrix is unitary.
- `is_hermitian`: check if a matrix is Hermitian.
- `Gf2Span`: incremental span of bit vectors over GF(2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def is_unitary(mat: NDArray[np.number[Any]]) -> bool:
    r"""Check if a matrix is unitary.

    Parameters
    ----------
    mat : `numpy.typing.NDArray`\[`numpy.number`\]
        matrix to check

    Returns
    -------
    `bool`
        `True` if unitary, `False` otherwise
    """
    if mat.shape[0] != mat.shape[1]:
        return False
    return np.allclose(np.eye(mat.shape[0]), mat @ mat.T.conj())


def is_hermitian(mat: NDArray[np.number[Any]]) -> bool:
    r"""Check if a matrix is Hermitian.

    Parameters
    ----------
    mat : `numpy.typing.NDArray`\[`numpy.number`\]
        matrix to check

    Returns
    -------
    `bool`
        `True` if Hermitian, `False` otherwise
    """
    return np.allclose(mat, mat.T.conj())


class Gf2Span:
    r"""Incremental span of bit vectors over GF(2) that remembers how each vector was combined.

    A vector is an `int` whose bits are its coordinates. Every vector is
    added together with a combination, a second bit vector that is XORed
    along with it during elimination: for example the set of generators that
    the vector is a sum of, or the right-hand side of a linear equation.

    Attributes
    ----------
    dependent : `list`\[`int`\]
        The combination left of each added vector that was a sum of the
        vectors added before it, in order of addition.

    Examples
    --------
    >>> span = Gf2Span()
    >>> span.add(0b011, 0b01)  # generator 0
    >>> span.add(0b110, 0b10)  # generator 1
    >>> span.solve(0b101)  # the sum of generators 0 and 1
    3
    >>> span.solve(0b001) is None
    True
    >>> span.reduce(0b111)
    1
    """

    def __init__(self) -> None:
        # Highest set bit of a basis vector -> that vector and its combination.
        self._basis: dict[int, tuple[int, int]] = {}
        self.dependent: list[int] = []

    def add(self, vector: int, combination: int) -> None:
        r"""Add a vector to the span.

        A vector that is a sum of the vectors added before leaves the span
        unchanged; the XOR of its combination with theirs is appended to
        dependent.

        Parameters
        ----------
        vector : `int`
            Bit vector to add.
        combination : `int`
            Bit vector combined along with it.
        """
        while vector:
            pivot = vector.bit_length() - 1
            if pivot not in self._basis:
                self._basis[pivot] = (vector, combination)
                return
            basis_vector, basis_combination = self._basis[pivot]
            vector ^= basis_vector
            combination ^= basis_combination
        self.dependent.append(combination)

    def solve(self, target: int) -> int | None:
        r"""Write a vector as a sum of the added vectors.

        Parameters
        ----------
        target : `int`
            Bit vector to express.

        Returns
        -------
        `int` | `None`
            XOR of the combinations of added vectors that sum to target, or
            `None` if target is not in the span.
        """
        combination = 0
        while target:
            pivot = target.bit_length() - 1
            if pivot not in self._basis:
                return None
            basis_vector, basis_combination = self._basis[pivot]
            target ^= basis_vector
            combination ^= basis_combination
        return combination

    def reduce(self, vector: int) -> int:
        r"""Reduce a vector modulo the span.

        Parameters
        ----------
        vector : `int`
            Bit vector to reduce.

        Returns
        -------
        `int`
            The vector that differs from the given one by an element of the
            span and has none of the leading bits of the basis set. Two
            vectors reduce to the same value exactly if their sum is in the span.
        """
        for pivot in sorted(self._basis, reverse=True):
            if vector >> pivot & 1:
                vector ^= self._basis[pivot][0]
        return vector
