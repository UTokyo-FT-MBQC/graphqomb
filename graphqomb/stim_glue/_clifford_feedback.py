"""Single-qubit Clifford feedback for Clifft import and export."""

from __future__ import annotations

import re
from functools import cache

import numpy as np
import stim

from graphqomb import clifford_algebra as ca
from graphqomb.stim_glue._parse import iter_instructions
from graphqomb.stim_glue._t_gates import parse_t_circuit

_PREFIX = "graphqomb.internal.feedback."
_CONDITIONED: dict[str, str] = {
    "C" + name: name
    for name, gate in stim.gate_data().items()
    if gate.is_single_qubit_gate and gate.is_unitary and name != "I"
}
_CONTROL_LINE = re.compile(r"(C[A-Z_]+)\s+(.+)")
_RECORD = re.compile(r"(!?)rec\[(-\d+)\]")

# Stim gates for each transversal coset, in application order.
COSET_GATES: dict[ca.C1Element, tuple[str, ...]] = {
    ca.IDENTITY: (),
    ca.S: ("S",),
    ca.H: ("H",),
    ca.SH: ("H", "S"),
    ca.HS: ("S", "H"),
    ca.HSH: ("H", "S", "H"),
}


@cache
def _element(name: str) -> ca.C1Element:
    matrix = stim.gate_data(name).unitary_matrix
    if matrix is None:
        msg = f"Missing Clifford matrix for {name}."
        raise ValueError(msg)
    return ca.from_matrix(np.asarray(matrix, dtype=np.complex128))


@cache
def _inverse_name(name: str) -> str:
    inverse = ca.inverse(_element(name))
    return next(gate for gate in _CONDITIONED.values() if _element(gate) == inverse)


def parse_feedback_tag(tag: str) -> tuple[str, ca.C1Element] | None:
    """Decode the private tag on a record-controlled CZ.

    Returns
    -------
    tuple or None
        Clifft instruction name and gate, or None for a regular Stim instruction.
    """
    if not tag.startswith(_PREFIX):
        return None
    name = tag.removeprefix(_PREFIX).partition(".")[0]
    return "C" + name, _element(name)


def parse_clifft_circuit(text: str) -> stim.Circuit:
    """Encode non-Pauli controls as tagged CZs without changing record offsets.

    Returns
    -------
    ``stim.Circuit``
        Intermediate circuit for the Clifft importer only.

    Raises
    ------
    ValueError
        If the input contains reserved tags or invalid feedback operands.
    """
    if _PREFIX in text:
        msg = "Input text must not contain private Clifford feedback transport tags."
        raise ValueError(msg)
    lines: list[str] = []
    for line in text.splitlines():
        match = _CONTROL_LINE.fullmatch(line.partition("#")[0].strip())
        if not match or match[1] not in _CONDITIONED or (match[1] in {"CX", "CY", "CZ"} and "!rec[" not in match[2]):
            lines.append(line)
            continue
        gate, operands = _CONDITIONED[match[1]], match[2].split()
        for index in range(0, len(operands), 2):
            control = _RECORD.fullmatch(operands[index])
            if not control or index + 1 == len(operands) or not operands[index + 1].isdecimal():
                msg = f"{match[1]} requires pairs of a measurement record and a qubit."
                raise ValueError(msg)
            qubit = operands[index + 1]
            # U^(1-b) = (U^-1)^b U. Keep the unconditional gate at this position.
            name = gate
            if control[1]:
                lines.append(f"{gate} {qubit}")
                name = _inverse_name(gate)
            head = f"C{name}" if name in {"X", "Y", "Z"} else f"CZ[{_PREFIX}{name}.{len(lines)}]"
            lines.append(f"{head} rec[{control[2]}] {qubit}")
    return parse_t_circuit("\n".join(lines))


class LocalFeedbackRequiredError(Exception):
    """A group of corrections cannot be deferred to the graph boundary."""

    def __init__(self, tags: set[str]) -> None:
        self.tags = tags
        super().__init__(f"Feedback needs local lowering at {sorted(tags)}.")


def _append_local(result: stim.Circuit, element: ca.C1Element, record: stim.GateTarget, target: int) -> None:
    """Apply a conditional Clifford in place using only Pauli feedback."""
    coset, x, z = ca.decompose(element)
    if z:
        result.append("CZ", [record, target])
    if x:
        result.append("CX", [record, target])
    for name in COSET_GATES[coset]:
        if name == "S":
            # X^b T^dag X^b T = S^b up to a branch phase.
            result.append("I", [target], tag="graphqomb.internal.T")
            result.append("CX", [record, target])
            result.append("I", [target], tag="graphqomb.internal.T_DAG")
            result.append("CX", [record, target])
        elif name == "H":
            # V Z^b V^dag = H^b for V = Ry(pi/4).
            for rotation in ("T_DAG", "T"):
                result.append("SQRT_X", [target])
                result.append("I", [target], tag=f"graphqomb.internal.{rotation}")
                result.append("SQRT_X_DAG", [target])
                if rotation == "T_DAG":
                    result.append("CZ", [record, target])


def lower_local_feedback(circuit: stim.Circuit, tags: set[str]) -> stim.Circuit:
    """Keep feedback at its circuit position when frame deferral is unsafe.

    Returns
    -------
    ``stim.Circuit``
        Circuit with the selected controls expanded and all record offsets intact.
    """
    result = stim.Circuit()
    for op in iter_instructions(circuit.flattened()):
        if op.tag in tags and (feedback := parse_feedback_tag(op.tag)) is not None:
            for record, qubit in op.target_groups():
                _append_local(result, feedback[1], record, qubit.value)
        else:
            result.append(op)
    return result
