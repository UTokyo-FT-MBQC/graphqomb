"""Branch Choi comparisons test quantum action, not only record statistics."""

from __future__ import annotations

from itertools import permutations
from typing import TYPE_CHECKING

import numpy as np
import pytest
import stim

from graphqomb.stim_glue import (
    rewrite_syndrome_rounds,
    round_rewriter,
    stim_circuit_to_ir,
    stim_circuit_to_pattern,
    stim_compile,
)
from graphqomb.stim_glue._t_gates import parse_t_circuit

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


def _embed(matrix: NDArray[np.complex128], targets: list[int], width: int) -> NDArray[np.complex128]:
    result = np.zeros((2**width, 2**width), dtype=np.complex128)
    mask = sum(1 << q for q in targets)
    for column in range(2**width):
        local_column = sum(((column >> q) & 1) << k for k, q in enumerate(targets))
        for local_row in range(2 ** len(targets)):
            row = (column & ~mask) | sum(((local_row >> k) & 1) << q for k, q in enumerate(targets))
            result[row, column] = matrix[local_row, local_column]
    return result


def _instruments(  # ruff: ignore[complex-structure, too-many-branches, too-many-statements, too-many-locals]
    circuit: stim.Circuit,
    width: int,
    data: list[int],
) -> dict[tuple[int, ...], NDArray[np.complex128]]:
    """Independent dense Kraus oracle with ancilla trace, arbitrary data input."""
    initial = np.zeros((2**width, 2 ** len(data)), dtype=np.complex128)
    for column in range(2 ** len(data)):
        initial[sum(((column >> k) & 1) << q for k, q in enumerate(data)), column] = 1
    branches: dict[tuple[int, ...], list[NDArray[np.complex128]]] = {(): [initial]}
    identity = np.eye(2**width, dtype=np.complex128)
    for inst in circuit.flattened():  # ruff: ignore[too-many-nested-blocks]
        assert isinstance(inst, stim.CircuitInstruction)
        name = inst.name
        targets = inst.targets_copy()
        if name in {"TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS"}:
            continue
        if name in {"R", "RX", "RY", "M", "MX", "MY", "MPP"}:
            observables = []
            if name == "MPP":
                for group in inst.target_groups():
                    p = stim.PauliString(width)
                    for t in group:
                        if t.is_combiner:
                            continue
                        p[t.value] = "X" if t.is_x_target else "Y" if t.is_y_target else "Z"
                        if t.is_inverted_result_target:
                            p *= -1
                    observables.append(p)
            else:
                for t in targets:
                    p = stim.PauliString(width)
                    p[t.value] = name[-1] if len(name) > 1 else "Z"
                    if t.is_inverted_result_target:
                        p *= -1
                    observables.append(p)
            for index, p in enumerate(observables):
                matrix = np.asarray(p.to_unitary_matrix(endian="little"), dtype=np.complex128)
                following: dict[tuple[int, ...], list[NDArray[np.complex128]]] = {}
                for record, kraus in branches.items():
                    for bit in (0, 1):
                        operation = (identity + (-1) ** bit * matrix) / 2
                        if name.startswith("R"):
                            if bit:
                                flip = stim.PauliString(width)
                                flip[targets[index].value] = "Z" if name == "RX" else "X"
                                operation = flip.to_unitary_matrix(endian="little") @ operation
                            key = record
                        else:
                            key = (*record, bit)
                        following.setdefault(key, []).extend(operation @ k for k in kraus)
                branches = following
        else:
            arity = 1 if stim.gate_data(name).is_single_qubit_gate else 2
            for start in range(0, len(targets), arity):
                group = targets[start : start + arity]
                feedback = group[0].is_measurement_record_target
                unitary = stim.Tableau.from_named_gate(name[-1] if feedback else name).to_unitary_matrix(
                    endian="little"
                )
                matrix = _embed(
                    np.asarray(unitary, dtype=np.complex128),
                    [t.value for t in (group[1:] if feedback else group)],
                    width,
                )
                branches = {
                    record: [matrix @ k if not feedback or record[group[0].value] else k for k in kraus]
                    for record, kraus in branches.items()
                }
    ancillas = sorted(set(range(width)) - set(data))
    result = {}
    for record, kraus in branches.items():
        choi = np.zeros((4 ** len(data), 4 ** len(data)), dtype=np.complex128)
        for a in range(2 ** len(ancillas)):
            rows = [
                sum(((a >> k) & 1) << q for k, q in enumerate(ancillas))
                | sum(((d >> k) & 1) << q for k, q in enumerate(data))
                for d in range(2 ** len(data))
            ]
            for k in kraus:
                vector = k[rows].reshape(-1)
                choi += np.outer(vector, vector.conj())
        result[record] = choi
    return result


def _assert_instrument(text: str, data: list[int], *, interacting_probes: bool = False) -> None:
    source = stim.Circuit(text)
    result = rewrite_syndrome_rounds(source, interacting_probes=interacting_probes)
    expected = _instruments(source, source.num_qubits, data)
    actual = _instruments(result.circuit, source.num_qubits, data)
    actual = {tuple(record[i] for i in result.record_map): choi for record, choi in actual.items()}
    assert expected.keys() == actual.keys()
    for record in expected:
        np.testing.assert_allclose(actual[record], expected[record], atol=2e-6, rtol=2e-6, err_msg=str(record))


@pytest.mark.parametrize(
    "text",
    [
        "R 1\nCX 0 1\nM 1",
        "RX 1\nCZ 1 0\nH 0\nMX 1",
        "RY 1\nCX 1 0\nMY !1",
        "R 1\nH 1\nCZ 1 0\nH 1\nX 1\nM 1",
        "RX 1\nCX 1 0\nCZ 1 0\nCX 1 0\nMX 1",  # negative product
        "RX 1\nCZ 1 0\nS 1\nMX 1",  # residual S dagger: must retain
        "R 1\nCX 0 1\nM 1\nH 0\nR 1\nCX 0 1\nM 1",  # noncommuting rounds
        "RX 1\nCZ 1 0\nMX 1\nCZ rec[-1] 0\nH 0",  # retained Pauli feedback
        "RX 1\nCZ 1 0\nMX !0 1\nCX rec[-1] 0\nMX 0",  # record permutation
    ],
)
def test_arbitrary_input_quantum_instrument(text: str) -> None:
    _assert_instrument(text, [0])


@pytest.mark.parametrize("interactions", list(permutations(["CX 2 0", "CX 2 1", "CZ 3 0", "CZ 3 1"])))
def test_interleaved_probe_phases(interactions: tuple[str, ...]) -> None:
    text = "RX 2 3\n" + "\n".join(interactions) + "\nMX 2 3"
    _assert_instrument(text, [0, 1])


@pytest.mark.parametrize(
    "text",
    [
        "RX 2\nCY 2 0\nCX 0 1\nS 1\nMX 2",
        "RX 2\nX 2\nCZ 2 0\nCZ 2 1\nX 2\nMX 2",
        "R 0\nRY 2\nCX 2 0\nH 0\nCZ 0 1\nMY 2",
    ],
)
def test_data_cliffords_and_preparation_survive_factorization(text: str) -> None:
    assert rewrite_syndrome_rounds(stim.Circuit(text)).rewritten_rounds == 1
    _assert_instrument(text, [0, 1])


def test_inter_probe_phase_cannot_be_dropped_even_when_products_commute() -> None:
    ordinary = stim.Circuit("RX 2 3\nCX 2 0\nCX 2 1\nCZ 3 0\nCZ 3 1\nMX 2 3")
    crossed = stim.Circuit("RX 2 3\nCX 2 0\nCZ 3 0\nCZ 3 1\nCX 2 1\nMX 2 3")
    assert rewrite_syndrome_rounds(ordinary).rewritten_rounds == 1
    result = rewrite_syndrome_rounds(crossed)
    assert result.circuit == crossed
    assert result.retained_reasons == ("residual phase between probes",)


def test_ambiguous_fresh_readout_pair_is_retained() -> None:
    source = stim.Circuit("R 0 1\nCX 0 1\nM 0 1")
    result = rewrite_syndrome_rounds(source)
    assert result.circuit == source
    assert result.retained_reasons == ("interaction between probe candidates",)


def test_repeat_is_expanded_without_merging_measurement_layers() -> None:
    result = rewrite_syndrome_rounds(stim.Circuit("REPEAT 3 {\nR 1\nCX 0 1\nM 1\n}"))
    assert result.rewritten_rounds == 3
    assert sum(inst.name == "MPP" for inst in result.circuit) == 3
    assert result.record_map == (0, 1, 2)


@pytest.mark.parametrize("interacting_probes", [False, True])
def test_surface_code_measure_resets_rewrite_every_round(interacting_probes: bool) -> None:
    source = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
    result = rewrite_syndrome_rounds(source, interacting_probes=interacting_probes)
    assert result.rewritten_rounds == 3
    assert result.eliminated_probes == 24
    assert [inst.num_measurements for inst in result.circuit if inst.name == "MPP"] == [8, 8, 8]
    assert result.record_map == tuple(range(source.num_measurements))
    assert result.circuit.has_all_flows(source.flow_generators())
    assert source.has_all_flows(result.circuit.flow_generators())
    ir = stim_circuit_to_ir(result.circuit)
    assert len(ir.record_to_node) == source.num_measurements
    assert len(ir.feedforward.parity_check_group) == source.num_detectors
    assert len(ir.feedforward.logical_observables) == source.num_observables


@pytest.mark.parametrize(
    ("reset", "coupling", "readout", "product"),
    [("R", "CX 0 1", "MRZ", "Z0"), ("RX", "CX 1 0", "MRX", "X0"), ("RY", "CX 1 0", "MRY", "X0")],
)
def test_measure_reset_prepares_the_next_probe_and_keeps_the_final_reset(
    reset: str, coupling: str, readout: str, product: str
) -> None:
    source = stim.Circuit(f"{reset} 1\nREPEAT 2 {{\n{coupling}\n{readout}[check] !1\n}}")
    result = rewrite_syndrome_rounds(source)
    assert result.rewritten_rounds == 2
    assert [str(inst) for inst in result.circuit if inst.name != "TICK"] == [
        f"MPP[check] !{product}",
        f"MPP[check] !{product}",
        f"{reset}[check] 1",
    ]
    assert result.circuit.has_all_flows(source.flow_generators())
    assert source.has_all_flows(result.circuit.flow_generators())


def test_measure_reset_repeated_target_is_reset_before_its_next_readout() -> None:
    # Stim can fuse consecutive MR instructions into a single instruction with repeated targets.
    source = stim.Circuit("X 0\nMR 0 0\nCX 1 0\nMR 0")
    result = rewrite_syndrome_rounds(source)
    assert result.rewritten_rounds == 1
    assert result.record_map == (0, 1, 2)
    assert result.circuit.compile_sampler(seed=1).sample(1).tolist() == [[True, False, False]]


def test_measure_reset_shares_a_layer_only_with_disjoint_readouts() -> None:
    source = stim.Circuit("R 2 3\nCX 0 2 1 3\nMR 2\nM 3\nM[again] 2")
    result = rewrite_syndrome_rounds(source)
    assert result.rewritten_rounds == 1
    assert [str(inst) for inst in result.circuit if inst.name != "TICK"] == ["MPP Z0 Z1", "R 2", "M[again] 2"]


def test_measure_reset_mixed_with_data_remaps_feedback_and_preserves_reuse() -> None:
    source = stim.Circuit("R 1\nCX 0 1\nMR 0 1\nDETECTOR rec[-1] rec[-2]\nCX rec[-1] 0\nM 0 1")
    result = rewrite_syndrome_rounds(source)
    assert result.record_map == (1, 0, 2, 3)
    assert [str(inst) for inst in result.circuit if inst.name != "TICK"] == [
        "MPP Z0",
        "M 0",
        "R 0 1",
        "DETECTOR rec[-2] rec[-1]",
        "CX rec[-2] 0",
        "M 0 1",
    ]


def test_rounds_survive_known_initial_state_and_graph_import() -> None:
    result = rewrite_syndrome_rounds(stim.Circuit("R 0 1\nCX 0 1\nM 1\nR 1\nCX 0 1\nM 1\nDETECTOR rec[-1] rec[-2]"))
    assert result.rewritten_rounds == 2
    assert result.eliminated_probes == 2
    assert sum(inst.name == "MPP" for inst in result.circuit) == 2
    assert str(result.circuit).startswith("R 0\n")
    graph = stim_circuit_to_pattern(result.circuit)
    assert len(graph.pattern.frame.graphstate.nodes) > 2
    exported = stim.Circuit(stim_compile(graph.pattern))
    assert exported.num_detectors == 1
    assert not np.asarray(exported.compile_detector_sampler(seed=7).sample(16)).any()


def test_mixed_readout_annotations_and_feedback_remap() -> None:
    source = stim.Circuit("RX 1\nCZ 1 0\nMX 0 1\nDETECTOR[tag] rec[-1]\nOBSERVABLE_INCLUDE(2) rec[-2]\nCX rec[-1] 0")
    result = rewrite_syndrome_rounds(source)
    assert result.record_map == (1, 0)
    assert "DETECTOR[tag] rec[-2]" in str(result.circuit)
    assert "OBSERVABLE_INCLUDE(2) rec[-1]" in str(result.circuit)
    assert "CX rec[-2] 0" in str(result.circuit)
    imported = stim_circuit_to_pattern(result.circuit)
    assert imported.pattern.frame.xflow


@pytest.mark.parametrize("tail", ["H 1", "M 1", "CX 1 0", "OBSERVABLE_INCLUDE(0) Z1"])
def test_unclosed_probe_is_retained(tail: str) -> None:
    source = stim.Circuit("R 1\nCX 0 1\nM 1\n" + tail)
    result = rewrite_syndrome_rounds(source)
    assert result.circuit == source
    assert result.eliminated_probes == 0


def test_native_mpp_layers_are_untouched() -> None:
    source = stim.Circuit("RX 0 1\nMPP X0*X1\nTICK\nMPP Z0*Z1\nDETECTOR rec[-1] rec[-2]")
    assert rewrite_syndrome_rounds(source).circuit == source


def test_eliminated_probe_coordinates_are_removed_across_all_lifetimes() -> None:
    source = stim.Circuit(
        "QUBIT_COORDS[shared](2, 3) 0 1 2\n"
        "REPEAT 2 {\nR 1\nCX 0 1\nM 1\n}\n"
        "MPAD 1\nDETECTOR rec[-2] rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
        "QUBIT_COORDS[probe](9, 9) 1"
    )
    result = rewrite_syndrome_rounds(source)
    assert result.eliminated_probes == 2
    assert result.record_map == (0, 1, 2)
    # Keep both data and the originally coordinate-only wire, including the tag.
    assert result.circuit.get_final_qubit_coordinates() == {0: [2, 3], 2: [2, 3]}
    assert result.circuit[:1] == stim.Circuit("QUBIT_COORDS[shared](2, 3) 0 2")
    assert result.circuit[-3:] == stim.Circuit("MPAD 1\nDETECTOR rec[-2] rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("H 1\nM 1\n", ""),
        ("", "R 1"),
        ("", "R 1\nMPP X1"),
        ("", "R 1\nCX rec[-1] 1"),
        ("", "RX 1\nCZ 1 0\nS 1\nMX 1"),
        ("OBSERVABLE_INCLUDE(0) Z1\nM 2\n", ""),
    ],
)
def test_probe_coordinates_survive_references_elsewhere(before: str, after: str) -> None:
    source = stim.Circuit("QUBIT_COORDS(1, 2) 1\n" + before + "R 1\nCX 0 1\nM 1\n" + after)
    result = rewrite_syndrome_rounds(source)
    assert result.eliminated_probes == 1
    assert result.circuit.get_final_qubit_coordinates() == {1: [1, 2]}


@pytest.mark.parametrize("noise", ["X_ERROR(0.01) 0", "M(0.01) 0", "MR(0.01) 0", "HERALDED_ERASE(0) 0"])
def test_noise_requires_explicit_caller_decision(noise: str) -> None:
    with pytest.raises(ValueError, match="ideal input"):
        rewrite_syndrome_rounds(stim.Circuit(noise))


def test_data_gate_moves_probe_support_before_phase_check_accepts_commuting_layer() -> None:
    """Support moved onto another data qubit by a data Clifford is seen by the later probe's phase check."""
    source = stim.Circuit("RX 2 3\nCX 2 0\nCZ 0 1\nCZ 1 3\nMX 2 3")
    result = rewrite_syndrome_rounds(source)

    assert result.rewritten_rounds == 1
    assert result.eliminated_probes == 2
    mpps = [str(inst) for inst in result.circuit if inst.name == "MPP"]
    assert mpps == ["MPP X0*Z1 Z1"]


def test_data_gate_moves_probe_support_before_phase_check_rejects_residual_phase() -> None:
    """A later probe anticommuting with the moved support leaves the window unchanged with its reason."""
    source = stim.Circuit("RX 2 3\nCX 2 0\nCZ 0 1\nCX 3 1\nMX 2 3")
    result = rewrite_syndrome_rounds(source)

    assert result.rewritten_rounds == 0
    assert result.retained_reasons == ("residual phase between probes",)
    assert result.circuit == source


@pytest.mark.parametrize(
    ("interactions", "readout", "expected"),
    [
        ("CX 2 4\nCX 0 4\nCX 3 4\nCX 1 4", "M 4", "MPP Z2*Z0*Z3*Z1"),
        ("CX 2 4 0 4 3 4 1 4", "M 4", "MPP Z2*Z0*Z3*Z1"),
        ("CX 1 4\nCX 0 4", "M !4", "MPP !Z1*Z0"),  # the sign stays on the first target
        ("CX 3 4\nCX 2 4\nCX 3 4\nCX 0 4", "M 4", "MPP Z2*Z0"),  # the repeated factor cancels
    ],
)
def test_mpp_targets_follow_the_order_of_the_probe_interactions(interactions: str, readout: str, expected: str) -> None:
    source = stim.Circuit(f"R 4\n{interactions}\n{readout}")
    result = rewrite_syndrome_rounds(source)

    assert result.rewritten_rounds == 1
    assert [str(inst) for inst in result.circuit if inst.name == "MPP"] == [expected]


def test_mpp_targets_list_support_moved_by_a_data_gate_last() -> None:
    # The probe meets qubit 1 only; the data CZ then extends its product to qubit 0.
    result = rewrite_syndrome_rounds(stim.Circuit("RX 2\nCX 2 1\nCZ 1 0\nMX 2"))

    assert [str(inst) for inst in result.circuit if inst.name == "MPP"] == ["MPP X1*Z0"]


def test_interacting_probe_products_follow_the_order_of_first_contact() -> None:
    # Qubit 1 meets a probe before qubit 0 does.
    source = stim.Circuit("RX 2\nR 3\nCX 2 3\nCX 1 3\nCX 0 2\nCX 2 0 3 1\nCX 2 3\nM 3\nMX 2")
    result = rewrite_syndrome_rounds(source, interacting_probes=True)

    assert result.rewritten_rounds == 1
    assert [str(inst) for inst in result.circuit if inst.name == "MPP"] == ["MPP Z1*Z0 X1*X0"]
    _assert_interacting_instrument(str(source), [0, 1])


def test_imported_legs_follow_the_interaction_order_of_the_rewritten_probe() -> None:
    coordinates = "".join(f"QUBIT_COORDS({qubit}, 0) {qubit}\n" for qubit in range(4))
    extraction = "R 4\nTICK\nCX 2 4\nTICK\nCX 0 4\nTICK\nCX 3 4\nTICK\nCX 1 4\nTICK\nM 4\n"
    source = stim.Circuit(f"{coordinates}R 0 1 2 3\nTICK\n{extraction}DETECTOR rec[-1]\nTICK\nM 0 1 2 3")
    result = rewrite_syndrome_rounds(source)
    assert result.rewritten_rounds == 1

    ir = stim_circuit_to_ir(result.circuit)

    assert [round(ir.graph.coordinates[data][0]) for _, data in ir.mpp_legs[0]] == [2, 0, 3, 1]


def _assert_interacting_instrument(text: str, data: list[int]) -> None:
    source = stim.Circuit(text)
    result = rewrite_syndrome_rounds(source, interacting_probes=True)
    assert result.rewritten_rounds == 1
    expected = _instruments(source, source.num_qubits, data)
    actual = _instruments(result.circuit, source.num_qubits, data)
    actual = {tuple(record[i] for i in result.record_map): choi for record, choi in actual.items()}
    assert expected.keys() == actual.keys()
    for record in expected:
        np.testing.assert_allclose(actual[record], expected[record], atol=2e-6, rtol=2e-6, err_msg=str(record))


# A Bell pair of probes measures an X and a Z product of the same data qubits.
_SUPERDENSE_PAIR = "RX 2\nR 3\nCX 2 3\nCX 0 2 1 3\nCX 2 0 3 1\nCX 2 3\nM 3\nMX 2"
_SUPERDENSE_PLAQUETTE = "RX 4\nR 5\nCX 4 5\nCX 0 4 2 5\nCX 1 4 3 5\nCX 4 0 5 2\nCX 4 1 5 3\nCX 4 5\nM 5\nMX 4"


@pytest.mark.parametrize("separator", ["", "TICK\n"])
def test_interacting_measure_resets_share_a_readout_group(separator: str) -> None:
    readouts = f"MR[z] 3\nDETECTOR[z] rec[-1]\n{separator}MRX[x] 2"
    source = stim.Circuit(_SUPERDENSE_PAIR.replace("M 3\nMX 2", readouts))
    result = rewrite_syndrome_rounds(source, interacting_probes=True)
    assert result.eliminated_probes == 2
    assert [str(inst) for inst in result.circuit if inst.name != "TICK"] == [
        "MPP[z] Z0*Z1",
        "MPP[x] X0*X1",
        "CX rec[-2] 1",
        "DETECTOR[z] rec[-2]",
        "R[z] 3",
        "RX[x] 2",
    ]
    assert result.circuit.has_all_flows(source.flow_generators())
    assert source.has_all_flows(result.circuit.flow_generators())


def test_interacting_probes_are_retained_by_default() -> None:
    source = stim.Circuit(_SUPERDENSE_PAIR)
    result = rewrite_syndrome_rounds(source)
    assert result.circuit == source
    assert result.rewritten_rounds == 0


@pytest.mark.parametrize(
    ("text", "data"),
    [
        (_SUPERDENSE_PAIR, [0, 1]),
        (_SUPERDENSE_PAIR.replace("M 3\nMX 2", "M 3\nTICK\nMX 2"), [0, 1]),
        (_SUPERDENSE_PLAQUETTE, [0, 1, 2, 3]),
        ("RX 2\nR 3\nCX 2 3\nCX 2 0 3 1\nCX 0 2 1 3\nCX 2 3\nM 3\nMX 2", [0, 1]),  # X products collected first
        ("H 0\nCX 0 2\n" + _SUPERDENSE_PAIR, [0, 1]),  # probe reused after an earlier lifetime
        ("RX 2\nR 3\nH 0 1\nCX 2 3\nCX 0 2 1 3\nCX 2 0 3 1\nS 1\nCX 2 3\nM !3\nMX !2", [0, 1]),  # data Cliffords, signs
        ("RX 2\nR 3\nCX 2 3\nCX 0 2 1 3\nCX 2 0 3 1\nCZ 0 1\nCX 2 3\nM 3\nMX 2\nM 0", [0, 1]),  # retained readout
    ],
)
def test_interacting_probes_preserve_arbitrary_input_instrument(text: str, data: list[int]) -> None:
    _assert_interacting_instrument(text, data)


@pytest.mark.parametrize("interacting_probes", [False, True])
def test_tagged_readouts_build_the_same_cat_rings_as_a_single_instruction(interacting_probes: bool) -> None:
    body = "R 6 7\nCX 0 6 1 6 2 6 3 7 4 7 5 7\n"
    grouped = rewrite_syndrome_rounds(stim.Circuit(body + "M 6 7"), interacting_probes=interacting_probes)
    tagged = rewrite_syndrome_rounds(
        stim.Circuit(body + "M[a] 6\nDETECTOR[first] rec[-1]\nM[b] 7"), interacting_probes=interacting_probes
    )
    assert [str(inst) for inst in tagged.circuit if inst.name == "MPP"] == ["MPP[a] Z0*Z1*Z2", "MPP[b] Z3*Z4*Z5"]
    assert "DETECTOR[first] rec[-2]" in str(tagged.circuit)
    assert grouped.record_map == tagged.record_map == (0, 1)
    rings = stim_circuit_to_ir(tagged.circuit, mpp_ancilla="cat").mpp_cat_rings
    assert set(rings) == {0, 1}
    assert rings == stim_circuit_to_ir(grouped.circuit, mpp_ancilla="cat").mpp_cat_rings


@pytest.mark.parametrize("interacting_probes", [False, True])
@pytest.mark.parametrize(
    ("syndrome_readout", "products"),
    [
        ("M 3 4", ["MPP Z0*Z1 Z1*Z2"]),
        ("M[a] 3\nM[b] 4", ["MPP[a] Z0*Z1", "MPP[b] Z1*Z2"]),
    ],
)
def test_data_readout_in_the_syndrome_layer_keeps_the_products(
    syndrome_readout: str, products: list[str], interacting_probes: bool
) -> None:
    # One round without a TICK: the data qubits are reset in the same window and read in the same layer.
    text = (
        "R 0 1 2 3 4\nCX 0 3 1 4\nCX 1 3 2 4\n"
        + syndrome_readout
        + "\nDETECTOR[s0] rec[-2]\nDETECTOR[s1] rec[-1]\nM 0 1 2\nDETECTOR[final] rec[-4] rec[-2] rec[-1]"
    )
    result = rewrite_syndrome_rounds(stim.Circuit(text), interacting_probes=interacting_probes)
    assert result.eliminated_probes == 2
    assert result.retained_reasons == ()
    assert result.record_map == (0, 1, 2, 3, 4)
    assert [str(inst) for inst in result.circuit if inst.name == "MPP"] == products
    assert [str(inst) for inst in result.circuit if inst.name in {"R", "M"}] == ["R 0 1 2", "M 0 1 2"]
    assert [str(inst) for inst in result.circuit if inst.name == "DETECTOR"] == [
        "DETECTOR[s0] rec[-2]",
        "DETECTOR[s1] rec[-1]",
        "DETECTOR[final] rec[-4] rec[-2] rec[-1]",
    ]
    assert not np.asarray(result.circuit.compile_detector_sampler(seed=5).sample(32)).any()
    _assert_instrument(text, [0, 1, 2], interacting_probes=interacting_probes)


@pytest.mark.parametrize("interacting_probes", [False, True])
@pytest.mark.parametrize(
    "text",
    [
        "R 4\nRX 5\nCX 0 4\nCX 5 4\nCX 1 4\nCX 5 4\nM 4\nMX 5",  # a flag interacts with the probe
        "R 4\nRX 5\nCX 0 4\nCX 1 4\nCZ 5 1\nS 5\nM 4\nMX 5",  # the second probe leaves a phase on the data
    ],
)
def test_first_readout_instruction_is_extracted_from_a_rejected_layer(text: str, interacting_probes: bool) -> None:
    result = rewrite_syndrome_rounds(stim.Circuit(text), interacting_probes=interacting_probes)
    assert result.eliminated_probes == 1
    assert result.retained_reasons == ()
    assert [str(inst) for inst in result.circuit if inst.name in {"MPP", "MX"}] == ["MPP Z0*Z1", "MX 5"]
    _assert_instrument(text, [0, 1], interacting_probes=interacting_probes)


@pytest.mark.parametrize("interacting_probes", [False, True])
@pytest.mark.parametrize(
    ("readouts", "record_map"),
    [
        ("M 6 7\nM[reference] 8", (0, 1, 2)),
        ("M[a] 6\nM[b] 7\nM[reference] 8", (0, 1, 2)),
        ("M[a] 6\nM[reference] 8\nM[b] 7", (0, 2, 1)),
        ("M[reference] 8\nM[a] 6\nM[b] 7", (2, 0, 1)),
        ("M 6 7 8", (0, 1, 2)),
    ],
)
def test_prepared_qubit_without_a_two_qubit_gate_is_not_a_candidate(
    readouts: str, record_map: tuple[int, ...], interacting_probes: bool
) -> None:
    # Qubit 8 is a reference: it is reset and read, but no gate couples it to another qubit.
    source = stim.Circuit("R 6 7 8\nCX 0 6 1 6 2 6 3 7 4 7 5 7\n" + readouts)
    result = rewrite_syndrome_rounds(source, interacting_probes=interacting_probes)
    assert result.eliminated_probes == 2
    assert result.retained_reasons == ()
    assert result.record_map == record_map
    products = [product for inst in result.circuit if inst.name == "MPP" for product in str(inst).split()[1:]]
    assert products == ["Z0*Z1*Z2", "Z3*Z4*Z5"]
    reference = "M 8" if readouts == "M 6 7 8" else "M[reference] 8"
    assert [str(inst) for inst in result.circuit if inst.name in {"R", "M"}] == ["R 8", reference]
    assert len(stim_circuit_to_ir(result.circuit, mpp_ancilla="cat").mpp_cat_rings) == 2


@pytest.mark.parametrize("interacting_probes", [False, True])
@pytest.mark.parametrize("readouts", ["M[a] 4\nM[b] 5\nM[reference] 6", "M[reference] 6\nM[a] 4\nM[b] 5", "M 4 5 6"])
def test_reference_readout_with_a_random_record_keeps_the_instrument(readouts: str, interacting_probes: bool) -> None:
    text = "R 4 5 6\nH 6\nCX 0 4 1 4 2 5 3 5\n" + readouts
    result = rewrite_syndrome_rounds(stim.Circuit(text), interacting_probes=interacting_probes)
    assert result.eliminated_probes == 2
    _assert_instrument(text, [0, 1, 2, 3], interacting_probes=interacting_probes)


@pytest.mark.parametrize(
    "earlier_use",
    [
        "M 9\nCX rec[-1] 8\n",  # a Pauli gate controlled by a record
        "CX 9 8\n",  # a gate of the lifetime that the reset ends
    ],
)
@pytest.mark.parametrize("readouts", ["M 6 7\nM[reference] 8", "M[reference] 8\nM[a] 6\nM[b] 7", "M 6 7 8"])
def test_use_of_a_reference_qubit_before_its_reset_does_not_make_it_a_candidate(
    earlier_use: str, readouts: str
) -> None:
    # Qubit 8 shares no gate with another qubit after its reset.
    source = stim.Circuit(earlier_use + "R 6 7 8\nCX 0 6 1 6 2 6 3 7 4 7 5 7\n" + readouts)
    result = rewrite_syndrome_rounds(source, interacting_probes=True)
    assert result.eliminated_probes == 2
    assert result.retained_reasons == ()
    products = [product for inst in result.circuit if inst.name == "MPP" for product in str(inst).split()[1:]]
    assert products == ["Z0*Z1*Z2", "Z3*Z4*Z5"]
    lines = str(result.circuit).splitlines()
    assert earlier_use.splitlines()[-1] in lines
    reference = "M 8" if readouts == "M 6 7 8" else "M[reference] 8"
    assert [line for line in lines if line in {"R 8", "M 8", "M[reference] 8"}] == ["R 8", reference]
    assert len(stim_circuit_to_ir(result.circuit, mpp_ancilla="cat").mpp_cat_rings) == 2


@pytest.mark.parametrize("earlier_use", ["M 6\nCX rec[-1] 5\n", "CX 6 5\n"])
@pytest.mark.parametrize("readouts", ["M[a] 3\nM[b] 4\nM[reference] 5", "M[reference] 5\nM[a] 3\nM[b] 4", "M 3 4 5"])
def test_reference_qubit_used_before_its_reset_keeps_the_instrument(earlier_use: str, readouts: str) -> None:
    text = earlier_use + "R 3 4 5\nH 5\nCX 0 3 1 3 1 4 2 4\n" + readouts
    result = rewrite_syndrome_rounds(stim.Circuit(text), interacting_probes=True)
    assert result.eliminated_probes == 2
    _assert_instrument(text, [0, 1, 2, 6], interacting_probes=True)


def test_qubit_coupled_only_before_its_last_reset_is_not_a_candidate() -> None:
    # Qubit 3 is reset twice in the window: it shares a gate in its first lifetime only.
    text = "R 3\nCX 0 3\nR 2 3\nCX 0 2 1 2\nM 2 3"
    result = rewrite_syndrome_rounds(stim.Circuit(text), interacting_probes=True)
    assert result.eliminated_probes == 1
    assert [str(inst) for inst in result.circuit if inst.name in {"MPP", "M"}] == ["MPP Z0*Z1", "M 3"]
    _assert_instrument(text, [0, 1], interacting_probes=True)


@pytest.mark.parametrize(
    "preparation",
    [
        "",  # no reset precedes the readouts
        "R 0\n",  # a prepared qubit without a gate
        "R 0 1 2\nCX 0 1 1 2\n",  # a window with candidates precedes the first readout
    ],
)
def test_readouts_separated_by_ticks_are_scanned_a_bounded_number_of_times(
    preparation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    measurements = 60
    source = stim.Circuit(preparation + "\nTICK\n".join(f"M {qubit}" for qubit in range(measurements)))
    scan = round_rewriter._readout_group_end
    scanned = 0

    def counting_scan(
        instructions: Sequence[stim.CircuitInstruction], index: int, *, across_ticks: bool = False
    ) -> int:
        nonlocal scanned
        stop = scan(instructions, index, across_ticks=across_ticks)
        scanned += stop - index
        return stop

    monkeypatch.setattr(round_rewriter, "_readout_group_end", counting_scan)
    result = rewrite_syndrome_rounds(source, interacting_probes=True)
    assert result.circuit == source
    # One scan per layer, and at most one more over the readouts that follow a window with candidates.
    assert scanned <= 2 * len(source)


@pytest.mark.parametrize("independent_first", [True, False])
def test_readout_order_of_an_independent_probe_and_a_bell_pair(independent_first: bool) -> None:
    body, pair_readouts = _SUPERDENSE_PAIR.split("M 3")
    body += "R 5\nCX 4 5\n"
    pair_readouts = "M[z] 3" + pair_readouts
    readouts = ["M[independent] 5", pair_readouts]
    if not independent_first:
        readouts.reverse()
    result = rewrite_syndrome_rounds(stim.Circuit(body + "\n".join(readouts)), interacting_probes=True)
    assert result.eliminated_probes == 3
    assert {str(inst) for inst in result.circuit if inst.name == "MPP"} == {
        "MPP[z] Z0*Z1",
        "MPP X0*X1",
        "MPP[independent] Z4",
    }


@pytest.mark.parametrize(
    ("text", "data", "probes"),
    [
        # Alone, the first layer would be rewritten with the probe of the next tick as data.
        ("R 2 3\nCX 1 2\nCY 0 3\nCZ 0 3 3 2\nCX 2 3\nCZ 0 1\nM 2\nTICK\nM 3", [0, 1], 2),
        # An independent probe is read one tick before a Bell pair.
        (_SUPERDENSE_PAIR.replace("M 3\nMX 2", "R 5\nCX 4 5\nM[independent] 5\nTICK\nM 3\nMX 2"), [0, 1, 4], 3),
    ],
)
def test_probes_read_in_successive_ticks_are_extracted_together(text: str, data: list[int], probes: int) -> None:
    result = rewrite_syndrome_rounds(stim.Circuit(text), interacting_probes=True)
    assert result.eliminated_probes == probes
    assert not any(inst.name in {"M", "MX"} for inst in result.circuit)
    _assert_interacting_instrument(text, data)


def test_rejected_layer_is_analyzed_with_the_data_readout_of_the_next_tick() -> None:
    # SQRT_X on the probe leaves a diagonal action on data qubit 0, which only its readout absorbs.
    text = "RX 2\nCX 1 2\nCZ 0 2\nSQRT_X 2\nCX 2 1 0 1\nMX 2\nTICK\nM 0"
    result = rewrite_syndrome_rounds(stim.Circuit(text), interacting_probes=True)
    assert result.eliminated_probes == 1
    assert [str(inst) for inst in result.circuit if inst.name in {"MPP", "M", "MX"}] == ["MPP X1*Z0", "M 0"]
    _assert_interacting_instrument(text, [0, 1])


@pytest.mark.parametrize("preparation", ["RX 0 1\n", "R[data] 0 1\nTICK\n"])
def test_superdense_first_round_keeps_data_preparations(preparation: str) -> None:
    # In the RX case Stim coalesces data 0,1 and probe 2 into a single reset.
    text = preparation + _SUPERDENSE_PAIR
    _assert_interacting_instrument(text, [0, 1])
    result = rewrite_syndrome_rounds(stim.Circuit(text), interacting_probes=True)
    assert result.circuit[:1] == stim.Circuit(preparation)[:1]
    assert result.record_map == (0, 1)
    assert result.eliminated_probes == 2


def test_superdense_pair_becomes_products_with_pauli_feedback() -> None:
    result = rewrite_syndrome_rounds(stim.Circuit(_SUPERDENSE_PAIR), interacting_probes=True)
    assert result.eliminated_probes == 2
    assert result.retained_reasons == ()
    assert [str(inst) for inst in result.circuit if inst.name == "MPP"] == ["MPP Z0*Z1 X0*X1"]
    # One probe per data qubit: the collected Z parity kicks back an X on one of them.
    assert [str(inst) for inst in result.circuit if inst.name == "CX"] == ["CX rec[-2] 1"]
    # Two data qubits per probe: the same record still kicks back an X on one probe's pair.
    plaquette = rewrite_syndrome_rounds(stim.Circuit(_SUPERDENSE_PLAQUETTE), interacting_probes=True)
    # The targets follow the order in which the data qubits first meet a probe: 0 and 2, then 1 and 3.
    assert [str(inst) for inst in plaquette.circuit if inst.name != "TICK"] == [
        "MPP Z0*Z2*Z1*Z3 X0*X2*X1*X3",
        "CX rec[-2] 2 rec[-2] 3",
    ]


_SUPERDENSE_HEXAGON = (
    "RX 6\nR 7\nCX 6 7\nCX 0 6 3 7\nCX 1 6 4 7\nCX 2 6 5 7\nCX 6 0 7 3\nCX 6 1 7 4\nCX 6 2 7 5\nCX 6 7\nM 7\nMX 6"
)


def test_superdense_hexagon_flows_match_source() -> None:
    source = stim.Circuit(_SUPERDENSE_HEXAGON)
    assert rewrite_syndrome_rounds(source).rewritten_rounds == 0
    result = rewrite_syndrome_rounds(source, interacting_probes=True)
    assert result.rewritten_rounds == 1
    assert result.record_map == (0, 1)
    assert [str(inst) for inst in result.circuit if inst.name != "TICK"] == [
        "MPP Z0*Z3*Z1*Z4*Z2*Z5 X0*X3*X1*X4*X2*X5",
        "CX rec[-2] 3 rec[-2] 4 rec[-2] 5",
    ]
    flows = [
        stim.Flow("ZZZZZZ -> rec[0]"),
        stim.Flow("XXXXXX -> rec[1]"),
        stim.Flow("1 -> XXXXXX xor rec[1]"),
        # The Z record is removed from the output by the X kickback on three qubits.
        stim.Flow("1 -> ZZZZZZ"),
        stim.Flow("Z____Z -> _ZZZZ_ xor rec[0]"),
    ]
    assert source.has_all_flows(flows)
    assert result.circuit.has_all_flows(flows)


def test_superdense_readout_tags_select_independent_paths_and_preserve_kickback() -> None:
    tagged = _SUPERDENSE_HEXAGON.replace("M 7", "M[gq1.path|6=0,2,4|7=1,3,5] 7").replace(
        "MX 6", "MX[gq1.path|8=0,2,4|9=1,3,5] 6"
    )
    # On |+> inputs the Z record is random. Its feedback restores even Z parity.
    source = stim.Circuit(
        f"RX 0 1 2 3 4 5\nTICK\n{tagged}\nTICK\nM 0 1 2 3 4 5\n"
        "DETECTOR rec[-1] rec[-2] rec[-3] rec[-4] rec[-5] rec[-6]\nDETECTOR rec[-7]"
    )
    rewritten = rewrite_syndrome_rounds(source, interacting_probes=True)
    result = stim_circuit_to_pattern(rewritten.circuit, order_mpp_legs=True)
    z_path, x_path = result.mpp_ancilla_paths[0], result.mpp_ancilla_paths[1]
    assert z_path.labels == (6, 7)
    assert x_path.labels == (8, 9)
    assert set(z_path.ancilla_nodes).isdisjoint(x_path.ancilla_nodes)
    compiled = stim.Circuit(stim_compile(result.pattern))
    assert compiled.num_detectors == 2
    assert compiled.detector_error_model().num_errors == 0
    assert not compiled.reference_detector_and_observable_signs()[0].any()


def test_interacting_readout_group_remaps_annotations_and_imports() -> None:
    second = _SUPERDENSE_PAIR.replace("M 3\nMX 2", "M 3\nDETECTOR[z] rec[-1]\nMX 2\nDETECTOR[x] rec[-1] rec[-3]")
    source = stim.Circuit(_SUPERDENSE_PAIR + "\n" + second)
    result = rewrite_syndrome_rounds(source, interacting_probes=True)
    assert result.rewritten_rounds == 2
    assert result.record_map == (0, 1, 2, 3)
    # Both annotations follow the two products of their readout group.
    assert "DETECTOR[z] rec[-2]" in str(result.circuit)
    assert "DETECTOR[x] rec[-1] rec[-3]" in str(result.circuit)
    assert not np.asarray(result.circuit.compile_detector_sampler(seed=3).sample(32)).any()
    exported = stim.Circuit(stim_compile(stim_circuit_to_pattern(result.circuit).pattern))
    assert exported.num_detectors == source.num_detectors
    assert exported.detector_error_model().num_errors == 0
    assert not np.asarray(exported.compile_detector_sampler(seed=3).sample(32)).any()


def test_interacting_window_keeps_the_tags_of_its_readouts() -> None:
    readouts = "M[ancilla=cat] 3\nMX[ancilla=single] 2\nM[final] 0"
    source = stim.Circuit(_SUPERDENSE_PAIR.replace("M 3\nMX 2", readouts))
    result = rewrite_syndrome_rounds(source, interacting_probes=True)

    assert result.rewritten_rounds == 1
    # Each product carries the tag of the readout it replaces, as in a window without probe interactions.
    assert [str(inst) for inst in result.circuit if inst.name in {"MPP", "M"}] == [
        "MPP[ancilla=cat] Z0*Z1",
        "MPP[ancilla=single] X0*X1",
        "M[final] 0",
    ]
    default_rule = rewrite_syndrome_rounds(stim.Circuit("RX 4 5\nCX 4 0 5 1\nMX[ancilla=cat] 4 5 2"))
    interacting = rewrite_syndrome_rounds(
        stim.Circuit("RX 4 5\nCZ 4 5\nCX 4 0 5 1\nCZ 4 5\nMX[ancilla=cat] 4 5 2"), interacting_probes=True
    )
    assert interacting.rewritten_rounds == 1
    assert [str(inst) for inst in interacting.circuit if inst.name != "TICK"] == [
        str(inst) for inst in default_rule.circuit if inst.name != "TICK"
    ]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("R 0 1\nCX 0 1\nM 0 1", "probe has trivial or non-Hermitian data product"),
        # Without the decoding CX each probe reads a random bit of the Bell pair.
        (
            "RX 2\nR 3\nCX 2 3\nCX 0 2 1 3\nCX 2 0 3 1\nM 3\nMX 2",
            "probe record is not a Pauli product of the window input",
        ),
    ],
)
def test_interacting_probes_outside_the_accepted_form_are_retained(text: str, reason: str) -> None:
    source = stim.Circuit(text)
    result = rewrite_syndrome_rounds(source, interacting_probes=True)
    assert result.circuit == source
    assert result.retained_reasons == (reason,)


@pytest.mark.parametrize("interacting_probes", [False, True])
@pytest.mark.parametrize("text", ["RX 1\nCX 1 0\nT 0\nMX 1", "R 1\nCX 0 1\nT_DAG 0\nM 1"])
def test_t_transport_gate_is_a_barrier(text: str, interacting_probes: bool) -> None:
    source = parse_t_circuit(text)
    result = rewrite_syndrome_rounds(source, interacting_probes=interacting_probes)
    assert result.circuit == source
    assert result.rewritten_rounds == 0
