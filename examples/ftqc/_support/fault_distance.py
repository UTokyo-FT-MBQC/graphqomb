"""Fault distance of a noisy Stim circuit, from Stim alone."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import stim

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import NDArray

    # Sets of one size: hashed detection events, observable masks in 64-bit words, and members of each set.
    Level = tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.intp]]

_WORD_BITS = 64
_HASH_SEED = 2603
# Message of the ValueError that Stim's truncated search raises when it finds no logical error.
_NO_LOGICAL_ERROR_FOUND = "Failed to find any logical errors"


def drop_detectors(circuit: stim.Circuit, tag: str) -> stim.Circuit:
    """Remove the detectors carrying an instruction tag, as if they were not read.

    A fault distance counts every detector as a check that a logical error
    must leave unflipped, so the distance without some detectors tells what
    the other checks achieve on their own. The cat-ancilla example drops the
    flag checks of the cat rings this way: the distance then falls back to
    that of single ancillas, which shows that the flags restore it.

    Returns
    -------
    `stim.Circuit`
        Flattened circuit without the tagged detectors.
    """
    kept = stim.Circuit()
    for instruction in circuit.flattened():
        if instruction.name != "DETECTOR" or instruction.tag != tag:
            kept.append(instruction)
    return kept


def fault_distance_bounds(circuit: stim.Circuit, *, exhaustive_weight: int = 4) -> tuple[int, int | None]:
    r"""Bound the fewest error mechanisms that flip an observable without a detection event.

    Error mechanisms are those of the circuit's detector error model, without
    decomposition into graphlike parts. Every set of at most exhaustive_weight
    mechanisms is examined by matching the detection events of two smaller
    sets, so a logical error of that weight is found with certainty. When none
    exists, the lower bound is ``exhaustive_weight + 1`` and the upper bound
    comes from ``stim.Circuit.search_for_undetectable_logical_errors``, which
    returns an actual logical error but not necessarily a smallest one. That
    search is truncated and can find none, for instance when the circuit has
    no logical error at all; the upper bound is then `None`.

    Parameters
    ----------
    circuit : `stim.Circuit`
        Noisy circuit with detectors and observables.
    exhaustive_weight : `int`, optional
        Largest weight decided with certainty. The search lists every set of
        up to half that many mechanisms, rounded up, so its time and memory
        grow with that power of the number of mechanisms. By default 4,
        which lists the pairs.

    Returns
    -------
    `tuple`\[`int`, `int` | `None`\]
        Lower and upper bound; they agree when the distance is determined,
        and the upper bound is `None` when the search finds no logical error.

    Raises
    ------
    ValueError
        If exhaustive_weight is negative.
    """
    if exhaustive_weight < 0:
        msg = "exhaustive_weight must not be negative."
        raise ValueError(msg)
    mechanisms = error_mechanisms(circuit)
    singles = _singles(mechanisms, circuit.num_detectors, circuit.num_observables)
    # The empty set: no detection event, no observable flip, no member.
    empty = np.zeros(1, dtype=np.uint64), np.zeros((1, singles[1].shape[1]), dtype=np.uint64)
    levels: list[Level] = [(*empty, np.empty((1, 0), dtype=np.intp))]
    for weight in range(1, exhaustive_weight + 1):
        # Larger sets are built only when a weight needs them; a lighter logical error returns before that.
        while len(levels) <= (weight + 1) // 2:
            levels.append(_larger_sets(levels[-1], singles))
        if _has_logical_error(mechanisms, levels[(weight + 1) // 2], levels[weight // 2]):
            return weight, weight
    try:
        found = circuit.search_for_undetectable_logical_errors(
            dont_explore_detection_event_sets_with_size_above=6,
            dont_explore_edges_with_degree_above=6,
            dont_explore_edges_increasing_symptom_degree=True,
        )
    except ValueError as error:
        if _NO_LOGICAL_ERROR_FOUND not in str(error):
            raise
        return exhaustive_weight + 1, None
    return exhaustive_weight + 1, len(found)


def error_mechanisms(circuit: stim.Circuit) -> list[tuple[frozenset[int], int]]:
    r"""List the distinct error mechanisms as detector sets and observable bit masks.

    Returns
    -------
    `list`\[`tuple`\[`frozenset`\[`int`\], `int`\]\]
        Mechanisms that flip at least one detector or observable.
    """
    distinct: set[tuple[frozenset[int], int]] = set()
    for instruction in circuit.detector_error_model().flattened():
        if not isinstance(instruction, stim.DemInstruction) or instruction.type != "error":
            continue
        detectors: set[int] = set()
        observables = 0
        for target in instruction.targets_copy():
            # A repeated target cancels, as in a decomposed error.
            if isinstance(target, stim.DemTarget) and target.is_relative_detector_id():
                detectors ^= {target.val}
            elif isinstance(target, stim.DemTarget) and target.is_logical_observable_id():
                observables ^= 1 << target.val
        if detectors or observables:
            distinct.add((frozenset(detectors), observables))
    return sorted(distinct, key=lambda mechanism: (sorted(mechanism[0]), mechanism[1]))


def _singles(mechanisms: list[tuple[frozenset[int], int]], num_detectors: int, num_observables: int) -> Level:
    r"""Hash the detection events of every single mechanism.

    Returns
    -------
    `Level`
        Per mechanism, its hashed detection events, its observable mask, and its index.
    """
    keys = np.random.default_rng(_HASH_SEED).integers(1, 2**63, size=max(num_detectors, 1), dtype=np.uint64)
    events = np.zeros(len(mechanisms), dtype=np.uint64)
    for index, (detectors, _) in enumerate(mechanisms):
        events[index] = np.bitwise_xor.reduce(keys[sorted(detectors)], initial=np.uint64(0))
    words = max(1, -(-num_observables // _WORD_BITS))
    observables = np.array(
        [[mask >> (_WORD_BITS * word) & (2**_WORD_BITS - 1) for word in range(words)] for _, mask in mechanisms],
        dtype=np.uint64,
    ).reshape(len(mechanisms), words)
    return events, observables, np.arange(len(mechanisms), dtype=np.intp)[:, np.newaxis]


def _larger_sets(sets: Level, singles: Level) -> Level:
    """Add to every set each mechanism that follows all of its members.

    Returns
    -------
    `Level`
        Every set with one more member, each listed once with its members in increasing order.
    """
    events, observables, members = sets
    first = members[:, -1] + 1 if members.shape[1] else np.zeros(1, dtype=np.intp)
    repeats = singles[0].size - first
    parent = np.repeat(np.arange(events.size), repeats)
    added = np.arange(parent.size) - np.repeat(np.cumsum(repeats) - repeats, repeats) + first[parent]
    return (
        events[parent] ^ singles[0][added],
        observables[parent] ^ singles[1][added],
        np.concatenate([members[parent], added[:, np.newaxis]], axis=1),
    )


def _has_logical_error(mechanisms: list[tuple[frozenset[int], int]], left: Level, right: Level) -> bool:
    """Find a left set and a right set with equal detection events and different observable flips.

    Equal detection events always hash equally, so no logical error is missed.
    A hash match is confirmed on the detector sets before it is accepted.

    Returns
    -------
    `bool`
        Whether the union of some left set and some right set is an undetectable logical error.
    """
    events, all_observables, members = left
    # Two masks differ exactly if they differ in one of their 64-bit words.
    for word in range(all_observables.shape[1]):
        observables = all_observables[:, word]
        # Sort the right sets by detection events, then by observable mask.
        order = np.lexsort((right[1][:, word], right[0]))
        right_events, right_observables = right[0][order], right[1][order, word]
        start = np.searchsorted(right_events, events, side="left")
        stop = np.searchsorted(right_events, events, side="right")
        matched = np.flatnonzero(start < stop)
        # A group holds a different mask exactly if its first or its last mask differs.
        differs = (right_observables[start[matched]] != observables[matched]) | (
            right_observables[stop[matched] - 1] != observables[matched]
        )
        for candidate in matched[differs]:
            for position in range(int(start[candidate]), int(stop[candidate])):
                if right_observables[position] != observables[candidate] and _cancels(
                    mechanisms, (*members[candidate], *right[2][order[position]])
                ):
                    return True
    return False


def _cancels(mechanisms: list[tuple[frozenset[int], int]], members: Iterable[np.intp]) -> bool:
    """Check on the detector sets that the members leave no detection event.

    Returns
    -------
    `bool`
        Whether every detector is flipped an even number of times.
    """
    remaining: set[int] = set()
    for member in members:
        remaining ^= mechanisms[int(member)][0]
    return not remaining
