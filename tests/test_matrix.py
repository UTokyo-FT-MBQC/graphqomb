"""Tests for matrix utilities."""

from __future__ import annotations

import numpy as np
import pytest

from graphqomb.matrix import Gf2Span, is_hermitian, is_unitary


def test_is_unitary_and_is_hermitian_tell_the_pauli_matrices_from_a_projector() -> None:
    pauli_y = np.array([[0, -1j], [1j, 0]])
    projector = np.array([[1, 0], [0, 0]])

    assert is_unitary(pauli_y)
    assert is_hermitian(pauli_y)
    assert not is_unitary(projector)
    assert is_hermitian(projector)
    assert not is_unitary(np.ones((2, 3)))
    assert not is_hermitian(np.array([[0, 1], [0, 0]]))


def test_gf2_span_solves_for_the_generators_of_a_vector() -> None:
    generators = [0b0011, 0b0110, 0b1100]
    span = Gf2Span()
    for index, generator in enumerate(generators):
        span.add(generator, 1 << index)

    assert span.solve(0) == 0
    assert span.solve(0b0101) == 0b011
    assert span.solve(0b1010) == 0b110
    assert span.solve(0b1111) == 0b101
    assert span.solve(0b0001) is None
    assert not span.dependent


def test_gf2_span_records_the_relation_of_a_dependent_vector() -> None:
    span = Gf2Span()
    span.add(0b011, 0b001)
    span.add(0b110, 0b010)
    # The third vector is the sum of the first two.
    span.add(0b101, 0b100)
    span.add(0, 0b1000)

    assert span.dependent == [0b111, 0b1000]
    assert span.solve(0b101) == 0b011


def test_gf2_span_reduces_vectors_to_one_representative_per_coset() -> None:
    span = Gf2Span()
    span.add(0b0110, 0)
    span.add(0b1100, 0)

    assert span.reduce(0b0110) == 0
    assert span.reduce(0b1010) == 0
    assert span.reduce(0b0111) == span.reduce(0b1101) == 0b0001
    assert span.reduce(0b0010) == span.reduce(0b1000) != 0


def _sum(vectors: list[int], subset: int) -> int:
    """XOR of the vectors whose index is a set bit of subset."""
    total = 0
    for index, vector in enumerate(vectors):
        if subset >> index & 1:
            total ^= vector
    return total


@pytest.mark.parametrize("seed", range(20))
def test_gf2_span_agrees_with_enumeration_of_the_span(seed: int) -> None:
    rng = np.random.default_rng(seed)
    width = 6
    vectors = [int(value) for value in rng.integers(0, 2**width, size=int(rng.integers(1, 6)))]
    span = Gf2Span()
    for index, vector in enumerate(vectors):
        span.add(vector, 1 << index)
    in_span = {_sum(vectors, subset) for subset in range(2 ** len(vectors))}

    for target in range(2**width):
        combination = span.solve(target)
        assert (combination is not None) == (target in in_span)
        assert (span.reduce(target) == 0) == (target in in_span)
        if combination is not None:
            assert _sum(vectors, combination) == target
        assert all(span.reduce(target ^ other) == span.reduce(target) for other in in_span)
    # Each vector that was a sum of earlier ones leaves one relation among the vectors.
    assert len(span.dependent) == len(vectors) - (len(in_span).bit_length() - 1)
    assert all(relation and _sum(vectors, relation) == 0 for relation in span.dependent)
