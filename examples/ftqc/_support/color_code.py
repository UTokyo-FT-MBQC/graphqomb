"""Triangular color-code memory experiments written with plaquette MPPs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import stim

from graphqomb.common import Axis
from graphqomb.noise_model import DepolarizingNoiseModel, MeasurementFlipNoiseModel
from graphqomb.stim_glue import stim_compile

if TYPE_CHECKING:
    from graphqomb.pattern import Pattern
    from graphqomb.stim_glue import StimImportIR

_MIN_DISTANCE = 3
# Faces of the triangular lattice are the points of one of its three colors.
_FACE_COLOR = 1
_NEIGHBORS = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))


@dataclass(frozen=True)
class TriangularColorCode:
    """Self-dual CSS code: every plaquette is both an X check and a Z check."""

    distance: int
    coordinates: tuple[tuple[int, int], ...]
    plaquettes: tuple[tuple[int, ...], ...]
    logical: tuple[int, ...]


def triangular_color_code(distance: int) -> TriangularColorCode:
    r"""Build the triangular 6.6.6 color code with :math:`(3d^2 + 1)/4` qubits.

    Points :math:`(i, j)` with :math:`i, j \ge 0` and :math:`i + j \le 3(d-1)/2`
    form a triangular lattice colored by :math:`(i - j) \bmod 3`. One color
    holds the plaquettes and the other two the qubits, so a plaquette acts on
    its lattice neighbors: six in the bulk and four on a boundary. The logical
    operator is the boundary :math:`j = 0`.

    Returns
    -------
    `TriangularColorCode`
        Qubit coordinates, plaquette supports in cyclic order, and the logical support.

    Raises
    ------
    ValueError
        If the distance is even or smaller than 3.
    """
    if distance < _MIN_DISTANCE or distance % 2 == 0:
        msg = "The triangular color code needs an odd distance of at least 3."
        raise ValueError(msg)
    size = 3 * (distance - 1) // 2
    points = [(i, j) for i in range(size + 1) for j in range(size + 1 - i)]
    index = {point: qubit for qubit, point in enumerate(p for p in points if (p[0] - p[1]) % 3 != _FACE_COLOR)}
    plaquettes = tuple(
        tuple(index[i + di, j + dj] for di, dj in _NEIGHBORS if (i + di, j + dj) in index)
        for i, j in points
        if (i - j) % 3 == _FACE_COLOR
    )
    return TriangularColorCode(
        distance=distance,
        coordinates=tuple((2 * i + j, 2 * j) for i, j in index),
        plaquettes=plaquettes,
        logical=tuple(qubit for (_, j), qubit in index.items() if j == 0),
    )


def memory_circuit(code: TriangularColorCode, rounds: int, basis: Axis = Axis.Z) -> stim.Circuit:
    """Write a noiseless memory experiment whose rounds are plaquette MPPs.

    Each round measures every X and Z plaquette in one ``MPP`` instruction.
    Detectors compare consecutive rounds, the first round and the final data
    readout check the plaquettes of the memory basis, and observable 0 is the
    logical operator of that basis.

    Returns
    -------
    `stim.Circuit`
        Circuit to import with ``mpp_ancilla="single"`` or ``"cat"``.

    Raises
    ------
    ValueError
        If rounds is not positive or basis is not X or Z.
    """
    if rounds < 1:
        msg = "A memory experiment needs at least one round."
        raise ValueError(msg)
    if basis not in {Axis.X, Axis.Z}:
        msg = "The memory basis must be X or Z."
        raise ValueError(msg)
    num_qubits = len(code.coordinates)
    count = len(code.plaquettes)
    qubits = " ".join(map(str, range(num_qubits)))
    other = Axis.X if basis is Axis.Z else Axis.Z
    products = " ".join(
        "*".join(f"{pauli.name}{qubit}" for qubit in plaquette)
        for pauli in (other, basis)
        for plaquette in code.plaquettes
    )
    # Stim names the Z-basis reset and measurement R and M, and the X-basis ones RX and MX.
    suffix = "X" if basis is Axis.X else ""
    lines = [f"QUBIT_COORDS({x}, {y}) {qubit}" for qubit, (x, y) in enumerate(code.coordinates)]
    lines.append(f"R{suffix} {qubits}")
    for round_index in range(rounds):
        lines.extend(("TICK", f"MPP {products}"))
        # This round's records: the other type first, then the memory type.
        for plaquette in range(count):
            memory = plaquette - count
            if round_index == 0:
                lines.append(f"DETECTOR rec[{memory}]")
            else:
                lines.extend(
                    (
                        f"DETECTOR rec[{memory - count}] rec[{memory - 3 * count}]",
                        f"DETECTOR rec[{memory}] rec[{memory - 2 * count}]",
                    )
                )
    lines.extend(("TICK", f"M{suffix} {qubits}"))
    for plaquette, support in enumerate(code.plaquettes):
        data = " ".join(f"rec[{qubit - num_qubits}]" for qubit in support)
        lines.append(f"DETECTOR rec[{plaquette - count - num_qubits}] {data}")
    lines.append("OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{qubit - num_qubits}]" for qubit in code.logical))
    return stim.Circuit("\n".join(lines))


def cat_node_chains(ir: StimImportIR, *, legs_first: bool) -> list[list[tuple[int, int]]]:
    r"""Chain the three edges of every cat node: its two ring edges and its leg.

    Returns
    -------
    `list`\[`list`\[`tuple`\[`int`, `int`\]\]\]
        One chain per cat node for ``Scheduler.order_entanglement``, with
        the leg before the ring edges if legs_first and after them otherwise.
    """
    chains: list[list[tuple[int, int]]] = []
    for record, ring in ir.mpp_cat_rings.items():
        for position, leg in enumerate(ir.mpp_legs[record]):
            cat_node = ring.cat_nodes[position]
            ring_edges = [(ring.connectors[position - 1], cat_node), (cat_node, ring.connectors[position])]
            chains.append([leg, *ring_edges] if legs_first else [*ring_edges, leg])
    return chains


def noisy_circuit(pattern: Pattern, p: float = 1e-3) -> stim.Circuit:
    """Export a pattern with depolarizing noise after each preparation and CZ, and measurement flips.

    Parameters
    ----------
    pattern : `Pattern`
        Pattern to export.
    p : `float`, optional
        Strength of every noise channel: the depolarizing probability after a
        preparation and after a CZ, and the flip probability of a measurement
        outcome. By default 1e-3.

    Returns
    -------
    `stim.Circuit`
        Noisy circuit with the pattern's detectors and observables.
    """
    noise_models = [DepolarizingNoiseModel(p1=p, p2=p), MeasurementFlipNoiseModel(p=p)]
    return stim.Circuit(stim_compile(pattern, backpropagate=False, noise_models=noise_models))
