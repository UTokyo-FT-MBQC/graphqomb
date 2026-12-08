"""Local extraction of closed Pauli probes, preserving successive instruments.

This pass never uses a known data state or a detector relation to delete a
measurement. Its default algebraic domain is a layer of independent
controlled-Pauli probes. Other blocks are copied, including their residual
quantum action.

With ``interacting_probes=True`` a window rejected by that algebra is analyzed
through its stabilizer flows instead. Probes may then interact with each
other, as in superdense extraction where two probes of a plaquette share a
Bell pair. Such a window is rewritten as data MPPs followed by Pauli gates
controlled by the new records, and only when the two circuits have identical
flow groups.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, NamedTuple

import stim

from graphqomb.stim_glue._parse import iter_instructions, remap_qubit_target
from graphqomb.stim_glue._t_gates import T_ANGLES

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

_RESETS = {"R": "Z", "RX": "X", "RY": "Y"}
_MEASUREMENTS = {"M": "Z", "MX": "X", "MY": "Y"}
_METADATA = {"QUBIT_COORDS", "SHIFT_COORDS", "TICK", "DETECTOR", "OBSERVABLE_INCLUDE"}
_READOUT_NAMES = {"Z": "M", "X": "MX", "Y": "MY"}
_PAULI_X = 1
_PAULI_Y = 2
_PAULI_Z = 3


@dataclass(frozen=True)
class RoundRewriteResult:
    """Time-ordered circuit and source-to-output absolute record permutation.

    ``retained_reasons`` explains blocks with reset/readout candidates that
    did not fit the local algebra. Coordinates are never used as role labels.
    ``eliminated_probes`` counts lifetimes, not distinct physical qubit IDs.
    ``rewritten_rounds`` counts measurement-delimited windows, not inferred
    QEC rounds. Each window ends with a group of single-qubit readouts.
    """

    circuit: stim.Circuit
    record_map: tuple[int, ...]
    rewritten_rounds: int
    eliminated_probes: int
    retained_reasons: tuple[str, ...]


@cache
def _gate_tableau(name: str) -> stim.Tableau:
    return stim.Tableau.from_named_gate(name)


def _referenced_qubits(instruction: stim.CircuitInstruction) -> set[int]:
    """Return quantum and Pauli-observable targets, excluding coordinates and pad bits.

    Returns
    -------
    set[int]
        Physical qubit IDs referenced by the instruction.
    """
    if instruction.name in {"QUBIT_COORDS", "MPAD"}:
        return set()
    return {target.value for target in instruction.targets_copy() if target.qubit_value is not None}


def _remove_unused_probe_coordinates(circuit: stim.Circuit, eliminated: set[int]) -> stim.Circuit:
    """Remove coordinates only for eliminated IDs with no remaining reference.

    Returns
    -------
    stim.Circuit
        Circuit with unused eliminated-probe coordinate targets removed.
    """
    if not eliminated:
        return circuit
    unused = eliminated.copy()
    for inst in iter_instructions(circuit):
        unused.difference_update(_referenced_qubits(inst))
    if not unused:
        return circuit
    output = stim.Circuit()
    for inst in iter_instructions(circuit):
        if inst.name == "QUBIT_COORDS":
            targets = [target for target in inst.targets_copy() if target.value not in unused]
            if targets:
                output.append(inst.name, targets, inst.gate_args_copy(), tag=inst.tag)
        else:
            output.append(inst)
    return output


def rewrite_syndrome_rounds(  # ruff: ignore[complex-structure, too-many-branches, too-many-locals, too-many-statements]
    circuit: stim.Circuit,
    *,
    interacting_probes: bool = False,
) -> RoundRewriteResult:
    """Replace closed extraction layers with successive data MPPs.

    Each probe must have an explicit reset, a final single-qubit measurement,
    and no subsequent quantum use before another reset (or circuit end). A
    qubit that shares no gate with another qubit after its last reset in the
    window is not a candidate: its reset and its readout are retained like
    those of a data qubit.
    Within a candidate layer, its interactions must share one control axis,
    its prepared/readout axes must match and be transverse to that control,
    and the collected data products must form a commuting Hermitian layer
    without a residual inter-probe phase. Data Clifford gates and preparation
    operations are retained. A rejected readout layer is retried with its
    leading readout instructions: those before the first candidate that
    shares a gate with an earlier candidate of the layer, then the first
    instruction alone. This keeps the products when data qubits prepared in
    the same window are read after the probes. If no group is accepted, the
    entire block is unchanged. This default rule uses no runtime channel
    comparison or flow-generator check.

    The resulting instrument on all remaining wires and the complete record
    vector are preserved for arbitrary block input. Only closed probe outputs
    are discarded. This is a structural compilation policy, not inference of
    the intended logical subsystem. Existing MPPs are barriers, not optimized.

    The targets of each emitted MPP are listed in the order in which its probe
    interacts with the data qubits. With interacting_probes, where several
    probes measure one product, the order is that in which the data qubits
    first share a gate with any probe of the window. A factor that only a
    data gate moved onto its qubit follows these in ascending qubit order.
    The importer reads this order as the leg order of the product, see
    `StimImportIR.mpp_legs`. The rewrite preserves the ideal instrument, not
    the way a fault spreads in the source extraction circuit.

    Coordinates of eliminated probes are removed only if no operation or
    Pauli observable anywhere in the rewritten circuit still references them.
    T and T_DAG transport gates are barriers and are copied unchanged.

    Parameters
    ----------
    circuit : stim.Circuit
        Ideal Clifford circuit. Explicit noise must be removed by the caller.
    interacting_probes : bool, optional
        Also rewrite windows whose probes interact with each other or change
        their control axis, such as superdense extraction with a Bell pair per
        plaquette. Both rules analyze a complete readout layer; the retry
        with leading readouts uses the default rule only. Probes of one
        window read in successive ticks are analyzed together first. Each
        probe record must measure a Pauli product after the leading data
        preparations, and the remaining action must be the retained data
        operations followed by Pauli gates controlled by the probe records.
        The rewrite is emitted
        only if its stabilizer flows and those of the source window generate
        the same group, so it preserves the same instrument. Probes with a
        deterministic record are not extracted. Leading data resets precede
        the rewritten products, including in the first syndrome round.
        Every emitted MPP keeps the tag of its readout. By default False.

    Returns
    -------
    RoundRewriteResult
        Import ``result.circuit`` with ``stim_circuit_to_pattern``. Its record
        references already include the permutation. Pauli feedback is retained
        for lowering to the importer's xflow/zflow.

    Raises
    ------
    ValueError
        If noise is present.
    """
    instructions = [inst for inst in circuit.flattened() if isinstance(inst, stim.CircuitInstruction)]
    width = circuit.num_qubits
    # Whether each measured coordinate's next reference is a reset. Pauli
    # observables protect their qubits; coordinates and record bits do not.
    next_use: dict[int, str] = {}
    closed: dict[int, set[int]] = {}
    for index in range(len(instructions) - 1, -1, -1):
        inst = instructions[index]
        name = inst.name
        data = stim.gate_data(name)
        noiseless_measurements = {*_MEASUREMENTS, "MR", "MRX", "MRY", "MPP", "MXX", "MYY", "MZZ"}
        if data.is_noisy_gate and (name not in noiseless_measurements or any(inst.gate_args_copy())):
            msg = "rewrite_syndrome_rounds requires ideal input; remove noise explicitly."
            raise ValueError(msg)
        qubits = _referenced_qubits(inst)
        if name in _MEASUREMENTS:
            closed[index] = {q for q in qubits if q not in next_use or next_use[q] in _RESETS}
        for q in qubits:
            next_use[q] = name

    output = stim.Circuit()
    record_map: dict[int, int] = {}
    source_count = 0
    output_count = 0
    pending: list[stim.CircuitInstruction] = []
    rounds = probes = 0
    eliminated: set[int] = set()
    reasons: list[str] = []

    def emit(inst: stim.CircuitInstruction, before: int, origins: list[int] | None = None) -> None:
        nonlocal output_count
        targets = [
            stim.target_rec(record_map[before + t.value] - output_count) if t.is_measurement_record_target else t
            for t in inst.targets_copy()
        ]
        count = inst.num_measurements
        output.append(inst.name, targets, inst.gate_args_copy(), tag=inst.tag)
        record_map.update(
            zip(
                range(before, before + count) if origins is None else origins,
                range(output_count, output_count + count),
                strict=True,
            )
        )
        output_count += count

    def emit_window(window: _WindowRewrite, readout_group: Sequence[stim.CircuitInstruction], before: int) -> int:
        tick = stim.CircuitInstruction("TICK")
        for inst in window.before_products:
            emit(inst, before)
        emit(tick, before)
        for offset, product in window.products:
            emit(product, before, [before + offset])
        emit(tick, before)
        for retained in window.after_products:
            emit(retained, before)
        if window.after_products and window.finals:
            emit(tick, before)
        for offset, readout in window.finals:
            emit(readout, before, [before + offset])
        if window.feedback:
            emit(tick, before)
            # Lookbacks already count back from the last record of the window.
            for feedback in window.feedback:
                output.append(feedback)
            emit(tick, before)
        for inst in readout_group:
            if inst.name not in _MEASUREMENTS:
                emit(inst, before)
            before += inst.num_measurements
        return before

    def closed_readouts(start: int, stop: int) -> set[int]:
        return {q for i in range(start, stop) for q in closed.get(i, ())}

    def extract_readouts(
        prepared: set[int], start: int, stop: int, *, interacting: bool
    ) -> tuple[_WindowRewrite | None, str]:
        candidates = prepared & closed_readouts(start, stop)
        return _rewrite_window(pending, instructions[start:stop], candidates, width, interacting_probes=interacting)

    index = 0
    while index < len(instructions):
        inst = instructions[index]
        count = inst.num_measurements
        if inst.name in _MEASUREMENTS:
            layer = _readout_group_end(instructions, index)
            # Without a prepared probe the window is copied, and nothing looks ahead of its layer.
            prepared = _prepared_probes(pending)
            groups = [layer] if prepared else []
            if prepared and interacting_probes:
                extended = _readout_group_end(instructions, layer - 1, across_ticks=True)
                if extended > layer:
                    # Probes of one window can be read in successive ticks.
                    # Analyze them together first: a layer accepted on its own
                    # would leave the probes of the later ticks in gate form.
                    # Later data readouts alone can only help a rejected layer.
                    groups.insert(0 if prepared & closed_readouts(layer, extended) else 1, extended)
            window, reason = None, ""
            stop = layer
            for end in groups:
                window, detail = extract_readouts(prepared, index, end, interacting=interacting_probes)
                # Report the reason of the group across ticks, if it has one.
                reason = (detail or reason) if end > layer else (reason or detail)
                if window is not None:
                    stop = end
                    break
            # A data qubit reset in the window and read in the layer is a
            # candidate too. Retry the independent-probe rule with the leading
            # readouts of the layer; the flow analysis would turn the probes
            # left out of such a group into data of a partial rewrite.
            if window is None:
                for shorter in _leading_readout_ends(pending, prepared, index, layer, closed):
                    window, _ = extract_readouts(prepared, index, shorter, interacting=False)
                    if window is not None:
                        stop = shorter
                        break
            if window is None:
                for old in pending:
                    emit(old, source_count)
                for readout in instructions[index:stop]:
                    emit(readout, source_count)
                    source_count += readout.num_measurements
                if reason:
                    reasons.append(reason)
            else:
                source_count = emit_window(window, instructions[index:stop], source_count)
                rounds += 1
                probes += len(window.removed)
                eliminated.update(window.removed)
            pending.clear()
            index = stop
            continue
        if count or inst.name in {"MR", "MRX", "MRY", "MPAD"} or inst.tag in T_ANGLES:
            for old in pending:
                emit(old, source_count)
            pending.clear()
            emit(inst, source_count)
        else:
            pending.append(inst)
        source_count += count
        index += 1
    for inst in pending:
        emit(inst, source_count)
    output = _remove_unused_probe_coordinates(output, eliminated)
    return RoundRewriteResult(output, tuple(record_map[i] for i in range(source_count)), rounds, probes, tuple(reasons))


def _refresh_support(
    support_index: dict[int, set[int]],
    product: stim.PauliString,
    probe: int,
    qubits: Iterable[int],
) -> None:
    """Keep ``support_index[q]`` equal to the probes whose data product is non-identity on ``q``.

    Only the qubits a gate or factor touched can change, so refreshing those keeps the index exact.
    """
    for qubit in qubits:
        probes = support_index.setdefault(qubit, set())
        if product[qubit]:
            probes.add(probe)
        else:
            probes.discard(probe)


class _Readout(NamedTuple):
    """One measurement record in source order."""

    qubit: int
    axis: str
    inverted: bool
    tag: str

    def instruction(self) -> stim.CircuitInstruction:
        target = stim.target_inv(self.qubit) if self.inverted else stim.GateTarget(self.qubit)
        return stim.CircuitInstruction(_READOUT_NAMES[self.axis], [target], tag=self.tag)


def _rewrite_window(
    pending: Sequence[stim.CircuitInstruction],
    group: Sequence[stim.CircuitInstruction],
    candidates: set[int],
    width: int,
    *,
    interacting_probes: bool,
) -> tuple[_WindowRewrite | None, str]:
    if not candidates:
        return None, ""
    measured = [
        _Readout(t.value, _MEASUREMENTS[inst.name], t.is_inverted_result_target, inst.tag)
        for inst in group
        if inst.name in _MEASUREMENTS
        for t in inst.targets_copy()
    ]
    if len({readout.qubit for readout in measured}) != len(measured):
        return None, "repeated readout target"
    window, reason = _extract_layer(pending, measured, candidates, width)
    if window is None and interacting_probes:
        interacting, detail = _extract_interacting_window(pending, measured, candidates)
        return interacting, detail or reason
    return window, reason


def _extract_layer(  # ruff: ignore[complex-structure, too-many-branches, too-many-statements, too-many-locals, too-many-return-statements]
    pending: Sequence[stim.CircuitInstruction],
    measured: Sequence[_Readout],
    candidates: set[int],
    width: int,
) -> tuple[_WindowRewrite | None, str]:
    # U = L_A (product_a controlled(P_a)) V_D. Reordering different
    # controls produces CZ phases on A; retain these symbolically until the
    # complete layer has been collected. No state of D enters this identity.
    local = {a: stim.Tableau(1) for a in candidates}
    prepared: dict[int, str] = {}
    pointer: dict[int, stim.PauliString] = {}
    products = {a: stim.PauliString(width) for a in candidates}
    # Data qubits of each probe in the order of its interactions with them.
    contacts: dict[int, list[int]] = {a: [] for a in candidates}
    # data qubit -> probes whose product currently acts on it; conjugation by a
    # data gate and factor multiplication only touch a few qubits, so every
    # product update below is proportional to the gate's locality, not to the
    # number of probes in the layer.
    support_index: dict[int, set[int]] = {}
    phases: set[tuple[int, int]] = set()
    body: list[stim.CircuitInstruction] = []
    touched: set[int] = set()
    for inst in pending:
        name = inst.name
        targets = inst.targets_copy()
        if name in _METADATA:
            if name == "OBSERVABLE_INCLUDE" and any(not t.is_measurement_record_target for t in targets):
                return None, "Pauli-target observable boundary"
            body.append(inst)
            continue
        if any(not t.is_qubit_target for t in targets):
            return None, "classical control or Pauli-product gate inside layer"
        if name in _RESETS:
            keep = []
            for target in targets:
                q = target.value
                if q in touched:
                    return None, "reset after a quantum operation inside layer"
                if q in candidates:
                    if q in prepared:
                        return None, "multiple probe resets inside layer"
                    prepared[q] = _RESETS[name]
                else:
                    keep.append(target)
            if keep:
                body.append(stim.CircuitInstruction(name, keep, tag=inst.tag))
            continue
        data = stim.gate_data(name)
        if not data.is_unitary or data.takes_pauli_targets:
            return None, "operation outside controlled-Pauli layer"
        arity = 1 if data.is_single_qubit_gate else 2
        for start in range(0, len(targets), arity):
            group = targets[start : start + arity]
            qubits = [t.value for t in group]
            touched.update(qubits)
            anc = candidates.intersection(qubits)
            if not anc:
                affected: set[int] = set()
                for q in qubits:
                    affected |= support_index.get(q, set())
                for a in affected:
                    products[a] = products[a].after(_gate_tableau(name), targets=qubits)
                    _refresh_support(support_index, products[a], a, qubits)
                body.append(stim.CircuitInstruction(name, group, tag=inst.tag))
            elif len(anc) > 1:
                return None, "interaction between probe candidates"
            else:
                a = next(iter(anc))
                if a not in prepared:
                    return None, "probe used before reset"
                if arity == 1:
                    local[a] = local[a].then(_gate_tableau(name))
                    continue
                if name not in {"CX", "CY", "CZ"}:
                    return None, "unsupported probe interaction"
                control_axis, data_axis = ("Z", name[-1]) if qubits[0] == a else (name[-1], "Z")
                pulled = local[a].inverse()(stim.PauliString(control_axis))
                if a in pointer and pointer[a] != pulled:
                    return None, "probe control axis changes during extraction"
                pointer[a] = pulled
                if pulled.commutes(stim.PauliString(prepared[a])):
                    return None, "probe preparation not transverse to control"
                d = qubits[1] if qubits[0] == a else qubits[0]
                if d not in contacts[a]:
                    contacts[a].append(d)
                factor = stim.PauliString(width)
                factor[d] = data_axis
                factor_d = factor[d]
                for b in support_index.get(d, ()):
                    if b < a and products[b][d] != factor_d:
                        phases.symmetric_difference_update({(b, a)})
                products[a] = factor * products[a]
                _refresh_support(support_index, products[a], a, (d,))
    if phases:
        return None, "residual phase between probes"
    measurements = []
    finals = []
    for offset, readout in enumerate(measured):
        a = readout.qubit
        if a not in candidates:
            finals.append((offset, readout.instruction()))
            continue
        product = products[a]
        if a not in pointer or product.weight == 0 or product.sign not in {1, -1}:
            return None, "probe has trivial or non-Hermitian data product"
        # Disjoint products commute trivially; compare only against earlier probes sharing support.
        overlapping: set[int] = set()
        for q in product.pauli_indices():
            overlapping |= support_index.get(q, set())
        if any(b < a and not product.commutes(products[b]) for b in overlapping):
            return None, "noncommuting final data products"
        pulled = local[a].inverse()(stim.PauliString(readout.axis))
        positive = stim.PauliString(prepared[a])
        if pulled[0] != positive[0]:
            return None, "residual probe phase requires a quantum correction"
        negative = (product.sign == -1) ^ (pulled.sign == -1) ^ readout.inverted
        targets = _product_targets(product, contacts[a], negative=negative)
        measurements.append((offset, stim.CircuitInstruction("MPP", targets, tag=readout.tag)))
    return _WindowRewrite(body, measurements, (), finals, (), frozenset(candidates)), ""


@dataclass(frozen=True)
class _WindowRewrite:
    """Operations in execution order, with the source record offset of every measurement."""

    before_products: Sequence[stim.CircuitInstruction]
    products: Sequence[tuple[int, stim.CircuitInstruction]]
    after_products: Sequence[stim.CircuitInstruction]
    finals: Sequence[tuple[int, stim.CircuitInstruction]]
    feedback: Sequence[stim.CircuitInstruction]
    removed: frozenset[int]


class _Gf2Span:
    """Incremental span of bit vectors that remembers how each one was combined."""

    def __init__(self) -> None:
        self._basis: dict[int, tuple[int, int]] = {}
        self.dependent: list[int] = []

    def add(self, vector: int, combination: int) -> None:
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
        for pivot in sorted(self._basis, reverse=True):
            if vector >> pivot & 1:
                vector ^= self._basis[pivot][0]
        return vector


def _readout_group_end(
    instructions: Sequence[stim.CircuitInstruction], index: int, *, across_ticks: bool = False
) -> int:
    """Find the end of the single-qubit readouts starting at ``index``, allowing annotations between them.

    A ``TICK`` ends the group unless ``across_ticks`` is set.

    Returns
    -------
    int
        Index following the last readout instruction of the group.
    """
    stop = index + 1
    for position in range(index + 1, len(instructions)):
        name = instructions[position].name
        if name in _MEASUREMENTS:
            stop = position + 1
        elif (
            name not in _METADATA
            or (name == "TICK" and not across_ticks)
            or (
                name == "OBSERVABLE_INCLUDE"
                and any(not t.is_measurement_record_target for t in instructions[position].targets_copy())
            )
        ):
            break
    return stop


def _prepared_probes(pending: Sequence[stim.CircuitInstruction]) -> set[int]:
    """Find the qubits that a window resets and then couples to another qubit.

    Only these can be probes. A qubit that meets single-qubit gates alone
    after its last reset has no data product: it is a prepared wire like a
    data qubit, and the window keeps its reset and its readout. A gate before
    that reset belongs to an earlier lifetime, and a gate controlled by a
    measurement record or a sweep bit couples its target to no qubit.

    Returns
    -------
    set[int]
        Qubits that share a two-qubit gate with another qubit after their
        last reset in the window.
    """
    coupled: set[int] = set()
    prepared: set[int] = set()
    for inst in pending:
        if inst.name in _RESETS:
            qubits = {target.value for target in inst.targets_copy()}
            prepared |= qubits
            coupled -= qubits
        elif stim.gate_data(inst.name).is_two_qubit_gate:
            targets = inst.targets_copy()
            for first, second in zip(targets[::2], targets[1::2], strict=True):
                if first.is_qubit_target and second.is_qubit_target:
                    coupled.update((first.value, second.value))
    return prepared & coupled


def _leading_readout_ends(
    pending: Sequence[stim.CircuitInstruction],
    prepared: set[int],
    start: int,
    stop: int,
    closed: Mapping[int, set[int]],
) -> list[int]:
    """List the shorter readout groups to try when the layer ``[start, stop)`` is rejected.

    A data qubit that is reset in the window and read in the layer is a probe
    candidate, although the probes act on it. The first group ends before the
    first readout instruction with a candidate that shares a gate with a
    candidate read up to that instruction. The second group is the first
    readout instruction alone. The number of retries is therefore independent
    of the number of readout instructions.

    Returns
    -------
    list[int]
        Group ends in decreasing order, each before ``stop``.
    """
    candidates = {position: prepared & closed[position] for position in range(start, stop) if position in closed}
    partners: dict[int, set[int]] = {q: set() for group in candidates.values() for q in group}
    if not partners:
        return []
    for inst in pending:
        if not stim.gate_data(inst.name).is_two_qubit_gate:
            continue
        targets = inst.targets_copy()
        for first, second in zip(targets[::2], targets[1::2], strict=True):
            if first.is_qubit_target and second.is_qubit_target and {first.value, second.value} <= partners.keys():
                partners[first.value].add(second.value)
                partners[second.value].add(first.value)
    independent = start
    read: set[int] = set()
    for position, group in candidates.items():
        read |= group
        if any(partners[q] & read for q in group):
            break
        independent = position + 1
    return [end for end in dict.fromkeys((independent, start + 1)) if start < end < stop]


def _pauli_bits(pauli: stim.PauliString) -> int:
    """Encode a Pauli string with bit ``2q`` for X and bit ``2q + 1`` for Z on qubit ``q``.

    Returns
    -------
    int
        Symplectic bit vector of the Pauli string, without its sign.
    """
    bits = 0
    for qubit in pauli.pauli_indices():
        kind = pauli[qubit]
        if kind in {_PAULI_X, _PAULI_Y}:
            bits |= 1 << (2 * qubit)
        if kind in {_PAULI_Y, _PAULI_Z}:
            bits |= 1 << (2 * qubit + 1)
    return bits


def _flow_is_negative(flow: stim.Flow) -> bool:
    return bool((flow.input_copy().sign * flow.output_copy().sign).real < 0)


def _combine_flows(flows: Sequence[stim.Flow], combination: int) -> stim.Flow | None:
    product: stim.Flow | None = None
    for index, flow in enumerate(flows):
        if combination >> index & 1:
            product = flow if product is None else product * flow
    return product


def _window_suffix_start(pending: Sequence[stim.CircuitInstruction]) -> int:
    """Find where the analyzable part of a window starts.

    A reset of a qubit already used in the window begins a new lifetime, and
    record-controlled or non-unitary operations cannot be moved. Everything
    before the last such position is copied unchanged.

    Returns
    -------
    int
        Number of leading window instructions to copy unchanged.
    """
    start = 0
    touched: set[int] = set()
    for position, inst in enumerate(pending):
        name = inst.name
        if name in _METADATA:
            continue
        qubits = _referenced_qubits(inst)
        targets = inst.targets_copy()
        data = stim.gate_data(name)
        if name in _RESETS:
            if touched & qubits:
                start = position
                touched = set()
        elif not data.is_unitary or data.takes_pauli_targets or any(not t.is_qubit_target for t in targets):
            start = position + 1
            touched = set()
            continue
        touched |= qubits
    return start


def _local_instruction(inst: stim.CircuitInstruction, local: Mapping[int, int]) -> stim.CircuitInstruction:
    targets = [remap_qubit_target(target, local) for target in inst.targets_copy()]
    return stim.CircuitInstruction(inst.name, targets, inst.gate_args_copy())


def _without_probes(inst: stim.CircuitInstruction, probes: frozenset[int]) -> stim.CircuitInstruction | None:
    """Drop the probe resets and every gate application touching a probe.

    Returns
    -------
    stim.CircuitInstruction | None
        The remaining instruction, or None if nothing remains.
    """
    targets = inst.targets_copy()
    arity = 1 if inst.name in _RESETS or stim.gate_data(inst.name).is_single_qubit_gate else 2
    keep: list[stim.GateTarget] = []
    for start in range(0, len(targets), arity):
        group = targets[start : start + arity]
        if probes.isdisjoint(t.value for t in group):
            keep.extend(group)
    return stim.CircuitInstruction(inst.name, keep, inst.gate_args_copy(), tag=inst.tag) if keep else None


def _product_targets(
    product: stim.PauliString,
    contacts: Sequence[int],
    *,
    negative: bool,
    qubits: Sequence[int] | None = None,
) -> list[stim.GateTarget]:
    """List the MPP targets of a Pauli product in the order of the probe interactions.

    contacts lists qubit positions of the product in the order in which the
    probes meet them. Their factors come first, in that order. The other
    factors, which only a data gate moved onto their qubits, follow in
    ascending order. qubits maps a position of the product to the qubit of
    its target; by default the position is the qubit.

    Returns
    -------
    list[stim.GateTarget]
        Targets joined by combiners, with the sign on the first one.
    """
    rank = {position: index for index, position in enumerate(contacts)}
    targets: list[stim.GateTarget] = []
    for position in sorted(product.pauli_indices(), key=lambda index: (rank.get(index, len(rank)), index)):
        if targets:
            targets.append(stim.target_combiner())
        qubit = position if qubits is None else qubits[position]
        targets.append(stim.target_pauli(qubit, "_XYZ"[product[position]], invert=negative and not targets))
    return targets


def _first_probe_contacts(
    operations: Iterable[stim.CircuitInstruction], probes: frozenset[int], local: Mapping[int, int]
) -> list[int]:
    """List the non-probe qubits in the order in which they first share a gate with a probe.

    Returns
    -------
    list[int]
        Local positions of those qubits.
    """
    contacts: list[int] = []
    for inst in operations:
        if inst.name in _RESETS or not stim.gate_data(inst.name).is_two_qubit_gate:
            continue
        targets = inst.targets_copy()
        for start in range(0, len(targets), 2):
            pair = [target.value for target in targets[start : start + 2]]
            if probes.isdisjoint(pair):
                continue
            contacts.extend(local[qubit] for qubit in pair if qubit not in probes and local[qubit] not in contacts)
    return contacts


def _extract_interacting_window(  # ruff: ignore[complex-structure, too-many-branches, too-many-statements, too-many-locals, too-many-return-statements]
    pending: Sequence[stim.CircuitInstruction],
    measured: Sequence[_Readout],
    closed: set[int],
) -> tuple[_WindowRewrite | None, str]:
    r"""Rewrite a window with interacting probes as MPPs plus Pauli feedback.

    Let the window act on its non-probe wires as the instrument
    :math:`\{K_m\}`. The accepted form is
    :math:`K_m \propto B(m)\,V\,\prod_a (I + (-1)^{m_a} P_a)/2`, where the
    :math:`P_a` are commuting Pauli products after the leading data preparations, :math:`V` is
    the retained non-probe part of the window, and :math:`B(m)` is a Pauli
    operator linear in the probe records. The products are read from the
    stabilizer flows that map an input Pauli to a single probe record, and
    :math:`B` from the record terms by which the remaining flows differ from
    those of the measurements alone. The candidate is accepted only if its
    flow generators are flows of the source window and conversely, so both
    circuits generate the same flow group.

    Returns
    -------
    tuple[_WindowRewrite | None, str]
        The rewrite, or None with the reason for retaining the window.
    """
    start = _window_suffix_start(pending)
    suffix = pending[start:]
    for inst in suffix:
        if inst.name == "OBSERVABLE_INCLUDE" and any(not t.is_measurement_record_target for t in inst.targets_copy()):
            return None, "Pauli-target observable boundary"
    reset_qubits = {t.value for inst in suffix if inst.name in _RESETS for t in inst.targets_copy()}
    probes = frozenset(reset_qubits & closed)
    if not probes:
        return None, ""

    # Factor leading data preparations out of the instrument. Probe resets
    # stay in the flow comparison, including ones sharing a Stim instruction
    # with data resets. No reset moves past a quantum gate.
    prefix = list(pending[:start])
    probe_resets = []
    first_gate = 0
    while first_gate < len(suffix):
        inst = suffix[first_gate]
        if inst.name in _RESETS:
            retained = _without_probes(inst, probes)
            if retained is not None:
                prefix.append(retained)
            targets = [t for t in inst.targets_copy() if t.value in probes]
            if targets:
                probe_resets.append(stim.CircuitInstruction(inst.name, targets, tag=inst.tag))
        elif inst.name in _METADATA:
            prefix.append(inst)
        else:
            break
        first_gate += 1
    suffix = [*probe_resets, *suffix[first_gate:]]
    readouts = [readout.instruction() for readout in measured]
    operations = [inst for inst in suffix if inst.name not in _METADATA]
    qubits = sorted({q for inst in (*operations, *readouts) for q in _referenced_qubits(inst)})
    local = {qubit: position for position, qubit in enumerate(qubits)}
    width = len(qubits)
    record_count = len(measured)
    probe_offsets = [offset for offset, readout in enumerate(measured) if readout.qubit in probes]
    contacts = _first_probe_contacts(operations, probes, local)

    # Both circuits end by resetting the probes, whose outputs are discarded.
    tail = stim.Circuit()
    tail.append("I", [width - 1])
    tail.append("R", sorted(local[probe] for probe in probes))
    source = stim.Circuit()
    for inst in (*operations, *readouts):
        source.append(_local_instruction(inst, local))
    source += tail
    source_flows = source.flow_generators()
    out_shift, record_shift = 2 * width, 4 * width

    def record_bits(flow: stim.Flow, record_of: Sequence[int] | None = None) -> int:
        bits = 0
        for record in flow.measurements_copy():
            offset = record % record_count
            bits ^= 1 << (offset if record_of is None else record_of[offset])
        return bits

    # Input products: flows from an input Pauli to exactly one probe record.
    by_output_and_record = _Gf2Span()
    for position, flow in enumerate(source_flows):
        key = _pauli_bits(flow.output_copy()) << out_shift | record_bits(flow) << record_shift
        by_output_and_record.add(key, 1 << position)
    products: list[tuple[int, stim.CircuitInstruction]] = []
    for offset in probe_offsets:
        combination = by_output_and_record.solve(1 << (record_shift + offset))
        flow = None if combination is None else _combine_flows(source_flows, combination)
        if flow is None:
            return None, "probe record is not a Pauli product of the window input"
        product = flow.input_copy()
        if product.weight == 0 or product.sign not in {1, -1}:
            return None, "probe has trivial or non-Hermitian data product"
        if any(product[local[probe]] for probe in probes if local[probe] < len(product)):
            return None, "probe product acts on a probe"
        # The flow sign already includes an inverted readout target.
        targets = _product_targets(product, contacts, negative=_flow_is_negative(flow), qubits=qubits)
        # The product keeps the tag of the readout it replaces, as in `_extract_layer`.
        products.append((offset, stim.CircuitInstruction("MPP", targets, tag=measured[offset].tag)))

    body: list[stim.CircuitInstruction] = []
    for inst in suffix:
        retained = inst if inst.name in _METADATA else _without_probes(inst, probes)
        if retained is not None:
            body.append(retained)
    finals = [(i, r.instruction()) for i, r in enumerate(measured) if r.qubit not in probes]
    order = [offset for offset, _ in (*products, *finals)]
    emitted_of = {offset: emitted for emitted, offset in enumerate(order)}

    base = stim.Circuit()
    for _, product in products:
        base.append(_local_instruction(product, local))
    for inst in body:
        if inst.name not in _METADATA:
            base.append(_local_instruction(inst, local))
    for _, readout in finals:
        base.append(_local_instruction(readout, local))

    # Byproduct: record and sign terms by which the source flows differ from
    # those of the measurements alone, modulo the deterministic record
    # relations of the source window.
    by_input_and_output = _Gf2Span()
    for position, flow in enumerate(source_flows):
        key = _pauli_bits(flow.input_copy()) | _pauli_bits(flow.output_copy()) << out_shift
        by_input_and_output.add(key, 1 << position)
    relations = _Gf2Span()
    for combination in by_input_and_output.dependent:
        relation = _combine_flows(source_flows, combination)
        if relation is not None:
            relations.add(record_bits(relation) | _flow_is_negative(relation) << record_count, 0)
    system: dict[int, tuple[int, int]] = {}
    for flow in (base + tail).flow_generators():
        output_bits = _pauli_bits(flow.output_copy())
        combination = by_input_and_output.solve(_pauli_bits(flow.input_copy()) | output_bits << out_shift)
        if combination is None:
            return None, "window action is not Pauli products with Pauli feedback"
        matched = _combine_flows(source_flows, combination)
        difference = record_bits(flow, order) | _flow_is_negative(flow) << record_count
        if matched is not None:
            difference ^= record_bits(matched) | _flow_is_negative(matched) << record_count
        difference = relations.reduce(difference)
        # Swapping the X and Z bits turns the symplectic product into a dot product.
        row = (output_bits & int("01" * width, 2)) << 1 | (output_bits >> 1) & int("01" * width, 2)
        while row:
            pivot = row.bit_length() - 1
            if pivot not in system:
                system[pivot] = (row, difference)
                break
            row ^= system[pivot][0]
            difference ^= system[pivot][1]
        if not row and difference:
            return None, "window action is not Pauli products with Pauli feedback"
    for pivot in sorted(system):
        pivot_row, pivot_difference = system[pivot]
        for other in system:
            if other != pivot and system[other][0] >> pivot & 1:
                system[other] = (system[other][0] ^ pivot_row, system[other][1] ^ pivot_difference)
    byproducts = [0] * (record_count + 1)
    for pivot, (_, difference) in system.items():
        for record in range(record_count + 1):
            if difference >> record & 1:
                byproducts[record] |= 1 << pivot
    feedback: list[stim.CircuitInstruction] = []
    for offset, byproduct in enumerate(byproducts):
        if not byproduct:
            continue
        # The last entry is the record-independent part, left by inverted readouts.
        constant = offset == record_count
        if not constant and measured[offset].qubit not in probes:
            return None, "Pauli byproduct controlled by a retained readout"
        for gates, shift in ((("X", "CX"), 0), (("Z", "CZ"), 1)):
            targets = [qubits[q] for q in range(width) if byproduct >> (2 * q + shift) & 1]
            if not probes.isdisjoint(targets):
                return None, "Pauli byproduct acts on a probe"
            if targets and constant:
                feedback.append(stim.CircuitInstruction(gates[0], targets))
            elif targets:
                control = stim.target_rec(emitted_of[offset] - record_count)
                feedback.append(
                    stim.CircuitInstruction(gates[1], [t for q in targets for t in (control, stim.GateTarget(q))])
                )

    for inst in feedback:
        base.append(_local_instruction(inst, local))
    rewritten = base + tail

    def relabeled(flows: Sequence[stim.Flow], record_of: Mapping[int, int] | Sequence[int]) -> list[stim.Flow]:
        return [
            stim.Flow(
                input=flow.input_copy(),
                output=flow.output_copy(),
                measurements=[record_of[record % record_count] for record in flow.measurements_copy()],
            )
            for flow in flows
        ]

    if not source.has_all_flows(relabeled(rewritten.flow_generators(), order)) or not rewritten.has_all_flows(
        relabeled(source_flows, emitted_of)
    ):
        return None, "flow comparison rejected the rewrite"
    return _WindowRewrite(prefix, products, body, finals, feedback, probes), ""
