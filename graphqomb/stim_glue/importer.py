"""Import supported Stim circuits into GraphQOMB IRs and patterns.

This module provides:

- `StimImportResult`: Result of importing a supported Stim circuit.
- `StimImportIR`: Imported graph, feedforward, and source mappings before scheduling.
- `stim_circuit_to_ir`, `stim_text_to_ir`, `stim_file_to_ir`: Import without scheduling.
- `stim_file_to_pattern`: Import a supported Stim file into a GraphQOMB pattern.
- `stim_text_to_pattern`: Import supported Stim text into a GraphQOMB pattern.
- `stim_circuit_to_pattern`: Import a supported Stim circuit into a GraphQOMB pattern.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import combinations, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import stim

from graphqomb import clifford_algebra as ca
from graphqomb.circuit import Circuit, CircuitScheduleStrategy, _circuit2graph_context, _validate_schedule_strategy
from graphqomb.common import Axis, AxisMeasBasis, Initialization, Plane, Sign, determine_pauli_axis, is_close_angle
from graphqomb.feedforward import Feedforward, _normalize_cflow, check_dag, dag_from_flow, pauli_simplification
from graphqomb.gates import CZ, J
from graphqomb.graphstate import GraphState, compose_into, odd_neighbors
from graphqomb.qeccode import StabilizerGraphStateBuildResult, YFoliation, build_graph_state
from graphqomb.qompiler import qompile
from graphqomb.scheduler import Scheduler
from graphqomb.stim_glue._clifford_feedback import local_feedback_circuit, parse_feedback_tag
from graphqomb.stim_glue._parse import (
    DIRECT_MEASUREMENT_AXES,
    MEASURE_RESET_AXES,
    PAIR_MEASUREMENT_AXES,
    RESET_AXES,
    PauliSupport,
    StimMppExtraction,
    collect_record_annotations,
    extract_qubit_coordinates,
    iter_instructions,
    mpp_targets_to_signed_products,
    pauli_products_commute,
    plain_qubit_target,
    record_targets_to_absolute_indices,
    remap_qubit_target,
    stim_mpp_extraction_from_records,
)
from graphqomb.stim_glue._t_gates import T_ANGLES, inject_t_measurements
from graphqomb.stim_glue.transpiler import STIM_GATE_J_ANGLES, UnsupportedInstructionError, transpile

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, MutableMapping, Sequence
    from collections.abc import Set as AbstractSet

    from graphqomb.pattern import Pattern
    from graphqomb.scheduler import ScheduleConfig
    from graphqomb.stim_glue._parse import RecordAnnotations


_PAULI_PRODUCT_MEASUREMENT_GATES = frozenset({"MPP", *PAIR_MEASUREMENT_AXES})
CAT_FLAG_TAG = "graphqomb.cat_flag"
"""Detector tag of the flag checks added by ``mpp_ancilla="cat"``."""
# A product with fewer legs cannot spread one ancilla fault over two data wires.
_MIN_CAT_LEGS = 3
# ``MPP[ancilla=cat]`` and ``MPP[ancilla=single]`` override mpp_ancilla for one instruction.
_MPP_ANCILLA_TAG_PREFIX = "ancilla="
_MPP_PATH_TAG = "gq1.path"
_PAULIS = {Axis.X: ca.X, Axis.Y: ca.Y, Axis.Z: ca.Z}
_PAULI_GATES = frozenset(_PAULIS.values())
_FEEDBACK_AXES = {
    ("CX", 0): Axis.X,
    ("CY", 0): Axis.Y,
    ("CZ", 0): Axis.Z,
    ("CZ", 1): Axis.Z,
    ("XCZ", 1): Axis.X,
    ("YCZ", 1): Axis.Y,
}
_CONTROLLED_PAULI_GATES = frozenset(name for name, _position in _FEEDBACK_AXES)


@dataclass(frozen=True)
class MppCatRing:
    r"""Ring of graph nodes that measures one Pauli product imported with a cat ancilla.

    Attributes
    ----------
    cat_nodes : `tuple`\[`int`, ...\]
        Cat nodes :math:`a_1, \dots, a_w` in the order of the product's
        targets. Cat node i is the ancilla node of leg i of the product, and
        the last one is the record node of the product.
    connectors : `tuple`\[`int`, ...\]
        Connectors :math:`c_1, \dots, c_w`. Connector i joins cat node i to
        cat node i + 1, and the last one closes the ring by joining the last
        cat node to the first.
    """

    cat_nodes: tuple[int, ...]
    connectors: tuple[int, ...]

    @property
    def flag_node(self) -> int:
        """Closing connector, whose corrected record is the flag check of the product."""
        return self.connectors[-1]

    @property
    def edges(self) -> tuple[tuple[int, int], ...]:
        r"""Graph edges of the ring, going around it from the first cat node.

        Returns
        -------
        `tuple`\[`tuple`\[`int`, `int`\], ...\]
            :math:`(a_1, c_1), (c_1, a_2), \dots, (a_w, c_w), (c_w, a_1)`.
        """
        count = len(self.cat_nodes)
        return tuple(
            edge
            for position, connector in enumerate(self.connectors)
            for edge in (
                (self.cat_nodes[position], connector),
                (connector, self.cat_nodes[(position + 1) % count]),
            )
        )


@dataclass(frozen=True)
class MppAncillaPath:
    """Open path of ancillas sharing one Pauli product.

    In path order, ``labels[i]`` is the product-local label of
    ``ancilla_nodes[i]``. That node carries the legs indexed by
    ``leg_indices[i]`` in the product's ``mpp_legs``, in the requested
    entanglement order. A Type I Y factor contributes two consecutive indices.
    Connector i joins ancillas i and i + 1. The last ancilla records the
    product. An open path has no flag check.
    """

    labels: tuple[int, ...]
    ancilla_nodes: tuple[int, ...]
    connectors: tuple[int, ...]
    leg_indices: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class StimImportResult:
    r"""Result of importing a supported Stim circuit.

    stim_to_qubit maps each Stim qubit id to the qubit index of its
    initial (input-side) wire. When a Stim qubit is used again after a direct
    single-qubit measurement or re-initialized by a mid-circuit reset, the
    importer issues a fresh internal qubit index for the new wire;
    qubit_to_stim maps every internal qubit index, including those
    continuation indices, back to its Stim qubit id. That mapping is
    many-to-one, so stim_to_final_qubit names the index of the last
    lifetime of each Stim qubit; the earlier indices of a reset qubit are its
    discarded history, whose wires may remain pattern outputs.

    A mid-circuit reset also issues a fresh *Stim* qubit id for the reset
    lifetime, and that id is what mpp_extractions reports in supports,
    stim_to_column, and column_to_stim. wire_to_stim maps every
    such id back to the original circuit's Stim qubit id; it is the identity
    on qubits that are never reset mid-circuit.

    Attributes
    ----------
    pattern : `Pattern`
        Imported measurement pattern.
    stim_to_qubit : `dict`\[`int`, `int`\]
        Original Stim qubit id to the internal qubit index of its initial wire.
    qubit_to_stim : `dict`\[`int`, `int`\]
        Every internal qubit index to its original Stim qubit id.
    mpp_extractions : `tuple`\[`StimMppExtraction`, ...\]
        Stabilizer data of each imported MPP block, keyed by wire id.
    wire_to_stim : `dict`\[`int`, `int`\]
        Wire (post-split Stim) id to original Stim qubit id.
    stim_to_final_qubit : `dict`\[`int`, `int`\]
        Original Stim qubit id to the internal qubit index of its last
        lifetime.
    record_to_node : `dict`\[`int`, `int`\]
        Absolute source measurement-record index to its graph measurement node.
        Deterministic padding records omitted during idealization have no node.
    preparation_gates : `dict`\[`int`, `str`\]
        Gates preparing scheduled magic resources of injection T lowering, to
        pass to `clifft_compile`. Empty otherwise.
    mpp_legs : `dict`\[`int`, `tuple`\[`tuple`\[`int`, `int`\], ...\]\]
        Absolute source measurement record of each Pauli product to its legs,
        as ``(ancilla node, data node)`` edges in the order of the product's
        targets; see `StimImportIR`.
    mpp_ancilla_paths : `dict`\[`int`, `MppAncillaPath`\]
        Absolute source record of each path-tagged product to its ancilla
        labels, graph nodes, connectors and ordered leg indices.
    mpp_cat_rings : `dict`\[`int`, `MppCatRing`\]
        Absolute source measurement record of each Pauli product measured
        through a cat ring to that ring; see `StimImportIR`.
    """

    pattern: Pattern
    stim_to_qubit: dict[int, int]
    qubit_to_stim: dict[int, int]
    mpp_extractions: tuple[StimMppExtraction, ...]
    wire_to_stim: dict[int, int]
    stim_to_final_qubit: dict[int, int]
    record_to_node: dict[int, int] = field(default_factory=dict)
    preparation_gates: dict[int, str] = field(default_factory=dict)
    mpp_legs: dict[int, tuple[tuple[int, int], ...]] = field(default_factory=dict)
    mpp_cat_rings: dict[int, MppCatRing] = field(default_factory=dict)
    mpp_ancilla_paths: dict[int, MppAncillaPath] = field(default_factory=dict)


@dataclass(frozen=True)
class StimImportIR:
    r"""Imported resource graph and feedforward before scheduling or lowering.

    The dataclass is frozen, but its graph, feedforward, and mappings remain
    mutable. Mapping meanings are those of `StimImportResult`.

    Attributes
    ----------
    graph : `GraphState`
        Resource state with measurement bases, input initializations, and coordinates.
    feedforward : `Feedforward`
        X/Z/Clifford corrections, detector supports and tags, and logical parities.
    stim_to_qubit : `dict`\[`int`, `int`\]
        Original Stim qubit id to the internal index of its initial wire.
    qubit_to_stim : `dict`\[`int`, `int`\]
        Every internal qubit index to its original Stim qubit id.
    mpp_extractions : `tuple`\[`StimMppExtraction`, ...\]
        Stabilizer data of each imported MPP block, keyed by wire id.
    wire_to_stim : `dict`\[`int`, `int`\]
        Wire id to original Stim qubit id.
    stim_to_final_qubit : `dict`\[`int`, `int`\]
        Original Stim qubit id to the internal index of its last lifetime.
    record_to_node : `dict`\[`int`, `int`\]
        Absolute source measurement record to its graph node; zero padding is omitted.
    preparation_gates : `dict`\[`int`, `str`\]
        Scheduled magic-resource gates to pass to `clifft_compile`.
    measurement_order : `tuple`\[`tuple`\[`int`, `int`\], ...\]
        Probe-before-magic dependencies added by `make_scheduler` to limit magic resources.
    mpp_legs : `dict`\[`int`, `tuple`\[`tuple`\[`int`, `int`\], ...\]\]
        Absolute source measurement record of each Pauli product to its legs,
        in the order of the product's targets. A leg is the graph edge
        ``(ancilla node, data node)`` that couples the product to one data
        wire; a Y factor under Type I foliation has a Z leg followed by an X
        leg. With a single ancilla every leg starts at the record node. With a
        cat ancilla each leg starts at its own cat node, and the last cat node
        is the record node. On an open path, each ancilla carries its assigned
        legs. Use ``make_scheduler(order_mpp_legs=True)`` to order legs per ancilla.
    mpp_ancilla_paths : `dict`\[`int`, `MppAncillaPath`\]
        Absolute source record of each path-tagged product to its ancilla
        labels, graph nodes, connectors and ordered leg indices.
    mpp_cat_rings : `dict`\[`int`, `MppCatRing`\]
        Absolute source measurement record of each Pauli product measured
        through a cat ring to the cat nodes and connectors of that ring. A
        product measured through a single ancilla has no entry.
    """

    graph: GraphState
    feedforward: Feedforward
    stim_to_qubit: dict[int, int]
    qubit_to_stim: dict[int, int]
    mpp_extractions: tuple[StimMppExtraction, ...]
    wire_to_stim: dict[int, int]
    stim_to_final_qubit: dict[int, int]
    record_to_node: dict[int, int]
    preparation_gates: dict[int, str]
    measurement_order: tuple[tuple[int, int], ...]
    mpp_legs: dict[int, tuple[tuple[int, int], ...]] = field(default_factory=dict)
    mpp_cat_rings: dict[int, MppCatRing] = field(default_factory=dict)
    mpp_ancilla_paths: dict[int, MppAncillaPath] = field(default_factory=dict)

    def make_scheduler(self, *, order_mpp_legs: bool = False) -> Scheduler:
        """Construct an unsolved scheduler including injection measurement order.

        Parameters
        ----------
        order_mpp_legs : `bool`, optional
            Entangle each single ancilla's legs in target order and each path
            ancilla's legs in its tagged order. No chain crosses ancillas.
            Full cat nodes each have just one leg. Defaults to False.

        Returns
        -------
        `Scheduler`
            Scheduler ready for ``manual_schedule`` or ``solve_schedule``.
        """
        ff = self.feedforward
        scheduler = Scheduler(self.graph, ff.xflow, ff.zflow, cflow=ff.cflow)
        for earlier, later in self.measurement_order:
            scheduler.dag.setdefault(earlier, set()).add(later)
        if order_mpp_legs:
            scheduler.order_entanglement(self._leg_chains())
        return scheduler

    def _leg_chains(self) -> Iterator[tuple[tuple[int, int], ...]]:
        """Yield the data edges to entangle in order on each MPP ancilla.

        The order of contacts on one ancilla affects which data qubits a
        fault can reach. A separate chain per ancilla preserves that order
        while letting the scheduler interleave contacts on other ancillas.
        A single leg imposes no ordering constraint, so full cat rings
        contribute no chains.

        Yields
        ------
        tuple
            Edges in MPP target order for a single ancilla or in the order
            listed for one ancilla in a path tag.
        """
        for record, legs in self.mpp_legs.items():
            path = self.mpp_ancilla_paths.get(record)
            if path is not None:
                for indices in path.leg_indices:
                    if len(indices) > 1:
                        yield tuple(legs[i] for i in indices)
            elif record not in self.mpp_cat_rings and len(legs) > 1:
                yield legs

    def to_pattern(self, scheduler: Scheduler) -> StimImportResult:
        """Lower a scheduled IR, retaining its source mappings and preparation gates.

        Parameters
        ----------
        scheduler : `Scheduler`
            Scheduler for this graph with a manual or solved schedule. Schedule
            validation is performed by `qompile`.

        Returns
        -------
        `StimImportResult`
            Lowered pattern with the IR's source mappings.

        Raises
        ------
        ValueError
            If the scheduler belongs to a different graph or its schedule violates
            the constraints validated by `qompile`.
        """
        if scheduler.graph is not self.graph:
            msg = "The scheduler must belong to this IR's graph."
            raise ValueError(msg)
        return _wrap_pattern(self, qompile(self.graph, self.feedforward, scheduler=scheduler))


def _wrap_pattern(ir: StimImportIR, pattern: Pattern) -> StimImportResult:
    """Attach the IR's source mappings to a lowered pattern.

    Returns
    -------
    `StimImportResult`
        Pattern and source metadata.
    """
    return StimImportResult(
        pattern=pattern,
        stim_to_qubit=ir.stim_to_qubit,
        qubit_to_stim=ir.qubit_to_stim,
        mpp_extractions=ir.mpp_extractions,
        wire_to_stim=ir.wire_to_stim,
        stim_to_final_qubit=ir.stim_to_final_qubit,
        record_to_node=ir.record_to_node,
        preparation_gates=ir.preparation_gates,
        mpp_legs=ir.mpp_legs,
        mpp_cat_rings=ir.mpp_cat_rings,
        mpp_ancilla_paths=ir.mpp_ancilla_paths,
    )


@dataclass(frozen=True)
class _Fragment:
    graph: GraphState
    wire_flow: Feedforward
    record_nodes: dict[int, int]
    # Only unitary fragments can join two continuing inputs by a CZ.
    boundary_czs: tuple[tuple[int, int], ...] = ()
    feedback_targets: tuple[_FeedbackTarget, ...] = ()
    mpp_extractions: tuple[StimMppExtraction, ...] = ()
    # Corrections on re-prepared wires supplement the Z flow derived from
    # wire_flow.xflow after composition and optional wire cancellation.
    continuation_zflow: dict[int, set[int]] = field(default_factory=dict)
    # Record index of each Pauli product measured through a cat ring -> that ring.
    # The corrected record of each closing connector is a parity check.
    cat_rings: dict[int, MppCatRing] = field(default_factory=dict)
    ancilla_paths: dict[int, MppAncillaPath] = field(default_factory=dict)
    # Record index of each Pauli product -> its (ancilla node, data node) legs in target order.
    mpp_legs: dict[int, tuple[tuple[int, int], ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class _ImportContext:
    stim_to_qubit: Mapping[int, int]
    coordinate_by_stim_id: Mapping[int, tuple[float, ...]]
    input_initializations: Mapping[int, Initialization]
    detector_record_indices: Sequence[frozenset[int]]
    detector_tags: Sequence[str]
    logical_observable_record_indices: Mapping[int, frozenset[int]]
    y_foliation: YFoliation
    split_wire_ids: frozenset[int]
    # Inverse of detector_record_indices: record index -> detectors referencing it.
    detectors_by_record: Mapping[int, Sequence[int]] = field(default_factory=dict)
    allow_t: bool = False
    mpp_ancilla: Literal["single", "cat"] = "single"


@dataclass(frozen=True)
class _IdealizedCircuit:
    circuit: stim.Circuit
    zero_record_indices: frozenset[int]


@dataclass(frozen=True)
class _ResetLifetimeSplit:
    circuit: stim.Circuit
    split_to_original: dict[int, int]


@dataclass(frozen=True)
class _AnalyzedInstruction:
    instruction: stim.CircuitInstruction
    record_indices: tuple[int, ...]
    qubit_ids: frozenset[int]
    feedback_corrections: tuple[_FeedbackCorrection, ...]


# Distinguish different occurrences even when record, target and gate match.
@dataclass(frozen=True, eq=False)
class _FeedbackCorrection:
    record_index: int
    stim_id: int
    gate: ca.C1Element


@dataclass(frozen=True)
class _FeedbackTarget:
    record_index: int
    node: int
    gate: ca.C1Element
    past_neighbors: frozenset[int] = frozenset()


@dataclass(frozen=True)
class _DirectMeasurement:
    stim_id: int
    record_index: int
    axis: Axis
    sign: Sign
    # True for measure-reset gates: the wire re-prepares the positive
    # eigenstate of `axis` unconditionally instead of keeping the outcome.
    resets: bool = False
    # Stim instruction tag; carried to the re-prepared continuation only for
    # measure-reset gates, whose reset half exists in the original circuit.
    tag: str = ""


@dataclass(frozen=True)
class _CircuitAnalysis:
    has_clifford_feedback: bool
    blocks: tuple[tuple[_AnalyzedInstruction, ...], ...]
    measurement_count: int
    input_initializations: dict[int, Initialization]
    direct_measurements: tuple[_DirectMeasurement, ...]


@dataclass(frozen=True)
class _FragmentBuildResult:
    fragments: list[_Fragment]
    stim_to_qubit: dict[int, int]
    qubit_to_stim: dict[int, int]


def stim_file_to_ir(  # ruff:ignore[too-many-arguments]
    path: str | Path,
    *,
    coord_dims: int = 2,
    y_foliation: YFoliation = YFoliation.TYPE_I,
    mpp_ancilla: Literal["single", "cat"] = "single",
    merge_safe_ticks: bool = False,
    optimize_wire_teleportations: bool = False,
) -> StimImportIR:
    """Import a supported Stim file without scheduling; see `stim_circuit_to_ir`.

    Returns
    -------
    `StimImportIR`
        Resource graph, feedforward, and source mappings before scheduling.
    """
    return stim_text_to_ir(
        Path(path).read_text(encoding="utf-8"),
        coord_dims=coord_dims,
        y_foliation=y_foliation,
        mpp_ancilla=mpp_ancilla,
        merge_safe_ticks=merge_safe_ticks,
        optimize_wire_teleportations=optimize_wire_teleportations,
    )


def stim_text_to_ir(  # ruff:ignore[too-many-arguments]
    text: str,
    *,
    coord_dims: int = 2,
    y_foliation: YFoliation = YFoliation.TYPE_I,
    mpp_ancilla: Literal["single", "cat"] = "single",
    merge_safe_ticks: bool = False,
    optimize_wire_teleportations: bool = False,
) -> StimImportIR:
    """Import supported Stim text without scheduling; see `stim_circuit_to_ir`.

    Returns
    -------
    `StimImportIR`
        Resource graph, feedforward, and source mappings before scheduling.
    """
    return stim_circuit_to_ir(
        stim.Circuit(text),
        coord_dims=coord_dims,
        y_foliation=y_foliation,
        mpp_ancilla=mpp_ancilla,
        merge_safe_ticks=merge_safe_ticks,
        optimize_wire_teleportations=optimize_wire_teleportations,
    )


def stim_circuit_to_ir(  # ruff:ignore[too-many-arguments]
    circuit: stim.Circuit,
    *,
    coord_dims: int = 2,
    y_foliation: YFoliation = YFoliation.TYPE_I,
    mpp_ancilla: Literal["single", "cat"] = "single",
    merge_safe_ticks: bool = False,
    optimize_wire_teleportations: bool = False,
) -> StimImportIR:
    """Import a Stim circuit before scheduling.

    The input and graph options follow `stim_circuit_to_pattern`. Use
    `StimImportIR.make_scheduler` and `StimImportIR.to_pattern` to supply
    a custom schedule.

    Returns
    -------
    `StimImportIR`
        Resource graph, feedforward, and source mappings.
    """
    return _import_circuit_ir(
        circuit,
        coord_dims=coord_dims,
        y_foliation=y_foliation,
        mpp_ancilla=mpp_ancilla,
        merge_safe_ticks=merge_safe_ticks,
        optimize_wire_teleportations=optimize_wire_teleportations,
    )


def stim_file_to_pattern(  # ruff:ignore[too-many-arguments]
    path: str | Path,
    *,
    coord_dims: int = 2,
    schedule_strategy: CircuitScheduleStrategy = CircuitScheduleStrategy.PARALLEL,
    y_foliation: YFoliation = YFoliation.TYPE_I,
    mpp_ancilla: Literal["single", "cat"] = "single",
    merge_safe_ticks: bool = False,
    optimize_wire_teleportations: bool = False,
    order_mpp_legs: bool = False,
    schedule_config: ScheduleConfig | None = None,
    schedule_timeout: int = 60,
) -> StimImportResult:
    """Import a Stim file with the options of `stim_circuit_to_pattern`.

    Returns
    -------
    `StimImportResult`
        Scheduled pattern and source mappings.
    """
    return stim_text_to_pattern(
        Path(path).read_text(encoding="utf-8"),
        coord_dims=coord_dims,
        schedule_strategy=schedule_strategy,
        y_foliation=y_foliation,
        mpp_ancilla=mpp_ancilla,
        merge_safe_ticks=merge_safe_ticks,
        optimize_wire_teleportations=optimize_wire_teleportations,
        order_mpp_legs=order_mpp_legs,
        schedule_config=schedule_config,
        schedule_timeout=schedule_timeout,
    )


def stim_text_to_pattern(  # ruff:ignore[too-many-arguments]
    text: str,
    *,
    coord_dims: int = 2,
    schedule_strategy: CircuitScheduleStrategy = CircuitScheduleStrategy.PARALLEL,
    y_foliation: YFoliation = YFoliation.TYPE_I,
    mpp_ancilla: Literal["single", "cat"] = "single",
    merge_safe_ticks: bool = False,
    optimize_wire_teleportations: bool = False,
    order_mpp_legs: bool = False,
    schedule_config: ScheduleConfig | None = None,
    schedule_timeout: int = 60,
) -> StimImportResult:
    """Import Stim text with the options of `stim_circuit_to_pattern`.

    Returns
    -------
    `StimImportResult`
        Scheduled pattern and source mappings.
    """
    return stim_circuit_to_pattern(
        stim.Circuit(text),
        coord_dims=coord_dims,
        schedule_strategy=schedule_strategy,
        y_foliation=y_foliation,
        mpp_ancilla=mpp_ancilla,
        merge_safe_ticks=merge_safe_ticks,
        optimize_wire_teleportations=optimize_wire_teleportations,
        order_mpp_legs=order_mpp_legs,
        schedule_config=schedule_config,
        schedule_timeout=schedule_timeout,
    )


def stim_circuit_to_pattern(  # ruff:ignore[too-many-arguments]
    circuit: stim.Circuit,
    *,
    coord_dims: int = 2,
    schedule_strategy: CircuitScheduleStrategy = CircuitScheduleStrategy.PARALLEL,
    y_foliation: YFoliation = YFoliation.TYPE_I,
    mpp_ancilla: Literal["single", "cat"] = "single",
    merge_safe_ticks: bool = False,
    optimize_wire_teleportations: bool = False,
    order_mpp_legs: bool = False,
    schedule_config: ScheduleConfig | None = None,
    schedule_timeout: int = 60,
) -> StimImportResult:
    """Import a Stim circuit and schedule the resulting MBQC pattern.

    Parameters
    ----------
    circuit : ``stim.Circuit``
        Clifford circuit with Pauli resets, measurements, and feedback.
        Import discards :ref:`circuit noise <stim-import-noise>` and
        measurement error probabilities.
    coord_dims : {2, 3}, optional
        Number of components to read from each supplied ``QUBIT_COORDS``.
        The importer uses the first two for XY placement and computes ``z``.
    schedule_strategy : `CircuitScheduleStrategy`, optional
        Accepted for compatibility only. Use ``schedule_config`` to select a strategy.
    y_foliation : `YFoliation`, optional
        Graph construction for Pauli products containing Y factors.
    mpp_ancilla : {"single", "cat"}, optional
        ``"single"`` uses one ancilla per product. ``"cat"`` uses a
        :ref:`cat ring <stim-cat-rings>` for products with at least three
        legs. Instruction tags override this choice and can specify an
        :ref:`open path <stim-ancilla-paths>`.
    merge_safe_ticks : `bool`, optional
        :ref:`Merge TICK blocks <stim-merge-ticks>` for gate optimization
        while keeping MPP blocks separate.
    optimize_wire_teleportations : `bool`, optional
        :ref:`Cancel Hadamard pairs <stim-hadamard-pairs>` on the graph,
        even across MPP blocks.
    order_mpp_legs : `bool`, optional
        Enforce :ref:`entanglement order <stim-leg-order>` independently on
        each ancilla, using MPP target order or the order in its path tag.
    schedule_config : `ScheduleConfig` | `None`, optional
        Scheduler settings. `None` selects greedy ``MINIMIZE_TIME``.
    schedule_timeout : `int`, optional
        CP-SAT time limit in seconds. Greedy scheduling ignores this limit.

    Returns
    -------
    `StimImportResult`
        Scheduled pattern, source mappings, and MPP extraction metadata.
        After a :ref:`mid-circuit reset <stim-wire-reuse>`, use
        ``stim_to_final_qubit`` to identify the live wire.

    Raises
    ------
    ValueError
        If the circuit or options are unsupported or scheduling fails.

    See Also
    --------
    stim_circuit_to_ir : Inspect or modify the imported graph before scheduling.
    """  # ruff:ignore[docstring-extraneous-exception]
    _validate_schedule_strategy(schedule_strategy)
    return _schedule_and_lower(
        stim_circuit_to_ir(
            circuit,
            coord_dims=coord_dims,
            y_foliation=y_foliation,
            mpp_ancilla=mpp_ancilla,
            merge_safe_ticks=merge_safe_ticks,
            optimize_wire_teleportations=optimize_wire_teleportations,
        ),
        order_mpp_legs=order_mpp_legs,
        schedule_config=schedule_config,
        schedule_timeout=schedule_timeout,
    )


def _schedule_and_lower(
    ir: StimImportIR, *, schedule_config: ScheduleConfig | None, schedule_timeout: int, order_mpp_legs: bool
) -> StimImportResult:
    if schedule_config is None and not ir.measurement_order and not order_mpp_legs:
        # Keep qompile's default path: normalize and validate flows before solving,
        # without constructing and validating the same scheduling DAG twice.
        return _wrap_pattern(ir, qompile(ir.graph, ir.feedforward))
    scheduler = ir.make_scheduler(order_mpp_legs=order_mpp_legs)
    if not scheduler.solve_schedule(schedule_config, timeout=schedule_timeout):
        msg = "Scheduling the imported pattern failed with the requested schedule_config."
        raise ValueError(msg)
    return ir.to_pattern(scheduler)


def _import_circuit_ir(  # ruff:ignore[too-many-locals, too-many-arguments]
    circuit: stim.Circuit,
    *,
    coord_dims: int = 2,
    y_foliation: YFoliation = YFoliation.TYPE_I,
    mpp_ancilla: Literal["single", "cat"] = "single",
    merge_safe_ticks: bool = False,
    optimize_wire_teleportations: bool = False,
    t_mode: Literal["measurement", "injection"] | None = None,
) -> StimImportIR:
    if coord_dims not in {2, 3}:
        msg = "coord_dims must be 2 or 3."
        raise ValueError(msg)
    if mpp_ancilla not in {"single", "cat"}:
        msg = f"Unknown MPP ancilla kind: {mpp_ancilla!r}."
        raise ValueError(msg)

    idealized = _idealize_circuit(circuit.flattened())
    reset_split = _split_reused_reset_wires(
        _merge_safe_tick_blocks(idealized.circuit) if merge_safe_ticks else idealized.circuit
    )
    normalized_circuit, stim_ids = _normalize_import_circuit(reset_split.circuit, allow_t=t_mode is not None)
    analysis = _CircuitAnalyzer(allow_clifft=t_mode is not None).analyze(normalized_circuit)
    annotations = collect_record_annotations(normalized_circuit)
    if analysis.measurement_count == 0 and (annotations.detectors or annotations.logical_observables):
        msg = "DETECTOR and OBSERVABLE_INCLUDE require at least one imported measurement instruction."
        raise ValueError(msg)
    coordinate_by_stim_id = _coordinates_with_split_wires(
        idealized.circuit,
        reset_split.split_to_original,
        coord_dims=coord_dims,
    )
    _warn_on_partial_coordinate_coverage(stim_ids, coordinate_by_stim_id)
    stim_to_qubit = {stim_id: qubit for qubit, stim_id in enumerate(sorted(stim_ids))}
    context = _ImportContext(
        stim_to_qubit=stim_to_qubit,
        coordinate_by_stim_id=coordinate_by_stim_id,
        input_initializations=analysis.input_initializations,
        detector_record_indices=annotations.detectors,
        detector_tags=annotations.detector_tags,
        logical_observable_record_indices=annotations.logical_observables,
        y_foliation=y_foliation,
        mpp_ancilla=mpp_ancilla,
        split_wire_ids=frozenset(reset_split.split_to_original),
        detectors_by_record=_detectors_by_record(annotations.detectors),
        allow_t=t_mode is not None,
    )

    blocks = analysis.blocks
    if analysis.has_clifford_feedback:
        blocks = _lower_feedback_blocks(blocks, idealized.zero_record_indices)
    build = _fragments_from_blocks(blocks, context=context)
    fragment = _compose_fragments(build.fragments)
    if optimize_wire_teleportations:
        _optimize_wire_teleportations(fragment)
    fragment = _apply_single_measurements(
        fragment,
        analysis.direct_measurements,
        final_stim_to_qubit=build.stim_to_qubit,
    )
    parity_check_groups, parity_check_tags, logical_observables = _measurement_annotations(
        annotations,
        record_nodes=fragment.record_nodes,
        zero_record_indices=idealized.zero_record_indices,
    )
    for ring in fragment.cat_rings.values():
        parity_check_groups.append({ring.flag_node})
        parity_check_tags.append(CAT_FLAG_TAG)
    xflow, zflow, cflow = _flows_with_feedback(fragment, zero_record_indices=idealized.zero_record_indices)
    preparation_gates: dict[int, str] = {}
    if t_mode == "injection":
        preparation_gates, injection_flow = inject_t_measurements(fragment.graph, xflow, zflow)
        cflow.update(injection_flow)
    feedforward = Feedforward(
        xflow,
        zflow,
        cflow,
        parity_check_group=parity_check_groups,
        parity_check_tags=parity_check_tags,
        logical_observables=logical_observables,
    )
    # Order the commuting ZZ probe before magic X readout, keeping sequential
    # injections from consuming every magic input at the start of the schedule.
    measurement_order = tuple((next(iter(fragment.graph.neighbors(magic))), magic) for magic in preparation_gates)
    return StimImportIR(
        graph=fragment.graph,
        feedforward=feedforward,
        stim_to_qubit={
            stim_id: qubit for stim_id, qubit in stim_to_qubit.items() if stim_id not in reset_split.split_to_original
        },
        qubit_to_stim={
            qubit: reset_split.split_to_original.get(stim_id, stim_id) for qubit, stim_id in build.qubit_to_stim.items()
        },
        mpp_extractions=fragment.mpp_extractions,
        wire_to_stim={wire_id: reset_split.split_to_original.get(wire_id, wire_id) for wire_id in sorted(stim_ids)},
        stim_to_final_qubit=_final_qubit_by_stim_id(build.stim_to_qubit, reset_split.split_to_original),
        record_to_node=fragment.record_nodes,
        preparation_gates=preparation_gates,
        measurement_order=measurement_order,
        mpp_legs=fragment.mpp_legs,
        mpp_cat_rings=fragment.cat_rings,
        mpp_ancilla_paths=fragment.ancilla_paths,
    )


def _detectors_by_record(detector_record_indices: Sequence[frozenset[int]]) -> dict[int, list[int]]:
    r"""Index detectors by the measurement records they reference.

    Returns
    -------
    `dict`\[`int`, `list`\[`int`\]\]
        Ascending detector indices for each record index.
    """
    index: dict[int, list[int]] = {}
    for detector, records in enumerate(detector_record_indices):
        for record in records:
            index.setdefault(record, []).append(detector)
    return index


def _final_qubit_by_stim_id(
    final_stim_to_qubit: Mapping[int, int],
    split_to_original: Mapping[int, int],
) -> dict[int, int]:
    r"""Return the internal qubit index of each Stim qubit's last lifetime.

    Returns
    -------
    `dict`\[`int`, `int`\]
        Original Stim qubit id to internal qubit index.

    Raises
    ------
    RuntimeError
        If a split wire id is not above its original Stim qubit id.
    """
    # `_split_reused_reset_wires` issues wire ids above every original id and
    # in circuit order, so the largest wire id of a Stim qubit is its last
    # reset lifetime; `final_stim_to_qubit` already resolves the
    # measurement-reuse continuations within one wire.
    if any(wire_id <= original_id for wire_id, original_id in split_to_original.items()):
        msg = "Split wire ids must be issued above their original Stim qubit ids; this is a bug."
        raise RuntimeError(msg)
    return {split_to_original.get(wire_id, wire_id): qubit for wire_id, qubit in sorted(final_stim_to_qubit.items())}


def _idealize_circuit(circuit: stim.Circuit) -> _IdealizedCircuit:
    result = stim.Circuit()
    zero_record_indices: set[int] = set()
    measurement_offset = 0

    for instruction in iter_instructions(circuit):
        gate_data = stim.gate_data(instruction.name)
        if instruction.name in DIRECT_MEASUREMENT_AXES:
            # Re-appending by name drops noise arguments but must keep the tag.
            result.append(instruction.name, instruction.targets_copy(), tag=instruction.tag)
        elif instruction.name in _PAULI_PRODUCT_MEASUREMENT_GATES:
            _append_ideal_pauli_measurements(result, instruction)
        elif instruction.name == "MPAD":
            targets = instruction.targets_copy()
            if any(int(target.value) != 0 for target in targets):
                msg = "MPAD 1 records are not supported because detector parity offsets are not represented."
                raise ValueError(msg)
            result.append("MPAD", targets)
            zero_record_indices.update(range(measurement_offset, measurement_offset + instruction.num_measurements))
        elif gate_data.is_noisy_gate and not gate_data.is_reset:
            if gate_data.produces_measurements:
                result.append("MPAD", [0] * instruction.num_measurements)
                zero_record_indices.update(range(measurement_offset, measurement_offset + instruction.num_measurements))
        else:
            result.append(instruction)

        measurement_offset += instruction.num_measurements

    return _IdealizedCircuit(result, frozenset(zero_record_indices))


def _merge_safe_tick_blocks(circuit: stim.Circuit) -> stim.Circuit:
    """Drop every TICK whose removal cannot change the imported semantics.

    Removing a TICK never reorders instructions, and block normalization
    preserves per-qubit instruction order and measurement-record order inside
    one block, so merging blocks only widens the scope of per-block
    optimization: gate runs cancel across the former boundary and single-qubit
    Cliffords fold into adjacent resets and measurements. The one boundary
    kept is between two blocks that both contain ``MPP`` instructions
    (idealization has already rewritten pair measurements into ``MPP``):
    without it the products would join one measurement layer, which merges
    their `StimMppExtraction` blocks and rejects anticommuting products that
    are fine when measured in sequence. The check runs against everything
    merged so far, so an MPP block never coalesces with a later one through
    intervening MPP-free blocks.

    Returns
    -------
    ``stim.Circuit``
        The circuit with only the required TICK boundaries.
    """
    blocks: list[list[stim.CircuitInstruction]] = [[]]
    for instruction in iter_instructions(circuit):
        if instruction.name == "TICK":
            blocks.append([])
        else:
            blocks[-1].append(instruction)

    result = stim.Circuit()
    merged_has_mpp = False
    for block in blocks:
        block_has_mpp = any(instruction.name == "MPP" for instruction in block)
        if merged_has_mpp and block_has_mpp:
            result.append("TICK", [])
            merged_has_mpp = False
        for instruction in block:
            result.append(instruction)
        merged_has_mpp |= block_has_mpp
    return result


def _tracked_qubits(instruction: stim.CircuitInstruction) -> set[int]:
    # Narrower than _parse.ANNOTATION_GATES on purpose: QUBIT_COORDS targets
    # must stay tracked so coordinate-only qubits become wires, while MPAD pad
    # bits are spelled like qubit targets but are not qubits.
    if instruction.name in {"TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "MPAD"}:
        return set()
    return {int(target.qubit_value) for target in instruction.targets_copy() if target.qubit_value is not None}


def _split_reused_reset_wires(circuit: stim.Circuit) -> _ResetLifetimeSplit:
    """Give every reset-started wire lifetime its own Stim qubit id.

    A ``R``/``RX``/``RY`` instruction targeting a qubit that already had a
    quantum operation starts a new wire: the reset and all later instructions
    on that qubit are remapped to a fresh Stim qubit id, so downstream import
    stages see initial resets only. Resets repeated before any quantum use
    keep their wire id, matching the leading-reset rule where the last reset
    determines the initialization axis.

    Returns
    -------
    `_ResetLifetimeSplit`
        Rewritten circuit and the mapping from fresh ids to original ids.
    """
    result = stim.Circuit()
    next_wire = circuit.num_qubits
    wire_of: dict[int, int] = {}
    used_wires: set[int] = set()
    split_to_original: dict[int, int] = {}

    for instruction in iter_instructions(circuit):
        name = instruction.name
        if name in {"QUBIT_COORDS", "MPAD"}:
            # Coordinates stay attached to original ids; MPAD pad bits are
            # spelled like qubit targets and must not be remapped.
            result.append(instruction)
            continue
        if name in RESET_AXES:
            wires: list[int] = []
            for target in instruction.targets_copy():
                stim_id = plain_qubit_target(target, name)
                wire = wire_of.get(stim_id, stim_id)
                if wire in used_wires:
                    wire = next_wire
                    next_wire += 1
                    split_to_original[wire] = stim_id
                    wire_of[stim_id] = wire
                wires.append(wire)
            result.append(name, wires, instruction.gate_args_copy(), tag=instruction.tag)
            continue
        result.append(
            name,
            [remap_qubit_target(target, wire_of) for target in instruction.targets_copy()],
            instruction.gate_args_copy(),
            tag=instruction.tag,
        )
        if _is_quantum_operation(instruction):
            used_wires.update(wire_of.get(stim_id, stim_id) for stim_id in _tracked_qubits(instruction))

    return _ResetLifetimeSplit(result, split_to_original)


def _coordinates_with_split_wires(
    circuit: stim.Circuit,
    split_to_original: Mapping[int, int],
    *,
    coord_dims: int,
) -> dict[int, tuple[float, ...]]:
    r"""Extract qubit coordinates and share each original's XY with its split wires.

    Returns
    -------
    `dict`\[`int`, `tuple`\[`float`, ...\]\]
        Coordinates keyed by Stim qubit id, including split wire ids.
    """
    coordinates = extract_qubit_coordinates(circuit, coord_dims=coord_dims)
    for split_id, original_id in split_to_original.items():
        coord = coordinates.get(original_id)
        if coord is not None:
            coordinates[split_id] = coord
    return coordinates


def _warn_on_partial_coordinate_coverage(
    stim_ids: frozenset[int],
    coordinate_by_stim_id: Mapping[int, tuple[float, ...]],
) -> None:
    """Warn when only some imported wires carry ``QUBIT_COORDS``.

    Fully coordinated and fully uncoordinated circuits are both intentional
    inputs; a mixture usually means coordinate metadata was lost upstream, for
    example on reset lifetimes that were split onto fresh qubit ids by another
    tool, which the importer cannot map back to an original qubit.
    """
    uncoordinated = stim_ids - coordinate_by_stim_id.keys()
    if uncoordinated and uncoordinated != stim_ids:
        shown = sorted(uncoordinated)[:10]
        listing = ", ".join(str(wire) for wire in shown) + (", ..." if len(uncoordinated) > len(shown) else "")
        msg = (
            f"{len(uncoordinated)} of {len(stim_ids)} imported wires have no QUBIT_COORDS (wire ids {listing}); "
            "their pattern nodes get no coordinates. Reset lifetimes split onto fresh qubit ids outside the "
            "importer cannot inherit the original qubit's coordinates."
        )
        warnings.warn(msg, stacklevel=3)


@dataclass
class _TickBlock:
    """One TICK block accumulated during import normalization."""

    circuit: stim.Circuit = field(default_factory=stim.Circuit)
    last_index: int = -1
    has_unitary: bool = False
    has_single_measurement: bool = False
    has_measure_reset: bool = False
    has_mpp: bool = False
    has_feedback: bool = False
    measured_stim_ids: set[int] = field(default_factory=set)

    @property
    def has_measurement(self) -> bool:
        """Whether the block contains a single-qubit measurement or an MPP."""
        return self.has_single_measurement or self.has_mpp

    def add(self, instruction: stim.CircuitInstruction, index: int, instruction_qubits: set[int]) -> None:
        """Append one instruction and update the block's feature flags."""
        self.circuit.append(instruction)
        self.last_index = index
        self.has_unitary |= _is_unitary_instruction(instruction)
        self.has_measure_reset |= instruction.name in MEASURE_RESET_AXES
        self.has_mpp |= instruction.name == "MPP"
        self.has_feedback |= _is_feedback_instruction(instruction)
        if instruction.name in DIRECT_MEASUREMENT_AXES:
            self.has_single_measurement = True
            self.measured_stim_ids.update(instruction_qubits)


def _last_quantum_use_indices(instructions: Sequence[stim.CircuitInstruction]) -> dict[int, int]:
    r"""Return the last instruction index at which each Stim qubit is quantum-used.

    Returns
    -------
    `dict`\[`int`, `int`\]
        Last quantum-operation instruction index keyed by Stim qubit id.
    """
    last_quantum_use: dict[int, int] = {}
    for index, instruction in enumerate(instructions):
        if _is_quantum_operation(instruction):
            for stim_id in _tracked_qubits(instruction):
                last_quantum_use[stim_id] = index
    return last_quantum_use


def _normalize_import_circuit(circuit: stim.Circuit, *, allow_t: bool = False) -> tuple[stim.Circuit, frozenset[int]]:
    instructions = list(iter_instructions(circuit))
    last_quantum_use = _last_quantum_use_indices(instructions)
    result = stim.Circuit()
    block = _TickBlock()
    stim_ids: set[int] = set()
    block_number = 1

    def flush_block() -> None:
        nonlocal block
        parts = _normalize_block(block, last_quantum_use=last_quantum_use, block_number=block_number, allow_t=allow_t)
        for part_index, part in enumerate(parts):
            if part_index:
                result.append("TICK", [])
            result.append(part)
        block = _TickBlock()

    # `_split_reused_reset_wires` runs first, so every reset here is the
    # initial reset of its own wire id.
    for index, instruction in enumerate(instructions):
        instruction_qubits = _tracked_qubits(instruction)
        stim_ids.update(instruction_qubits)
        if instruction.name == "TICK":
            flush_block()
            result.append(instruction)
            block_number += 1
        else:
            block.add(instruction, index, instruction_qubits)

    flush_block()
    return result, frozenset(stim_ids)


def _normalize_block(
    block: _TickBlock,
    *,
    last_quantum_use: Mapping[int, int],
    block_number: int,
    allow_t: bool = False,
) -> list[stim.Circuit]:
    r"""Normalize one TICK block into unitary-only, measurement-only, and feedback-only parts.

    Returns
    -------
    `list`\[``stim.Circuit``\]
        Block parts to be emitted in order, separated by internal TICKs.
    """
    if not block.has_unitary and not block.has_feedback:
        if block.has_measurement or block.has_measure_reset:
            return _split_mixed_block(block.circuit)
        return [block.circuit]
    if not (block.has_measurement or block.has_measure_reset or block.has_feedback):
        return [_transpile_tick_block(block.circuit, block_number=block_number, allow_t=allow_t)]
    if block.has_mpp or block.has_measure_reset or block.has_feedback:
        # MPP, measure-reset, and record-controlled instructions cannot pass
        # through the J/CZ optimizer, so split first and transpile only the
        # purely unitary parts.
        return [
            _transpile_tick_block(part, block_number=block_number, allow_t=allow_t)
            if any(
                isinstance(instruction, stim.CircuitInstruction) and _is_unitary_instruction(instruction)
                for instruction in part
            )
            else part
            for part in _split_mixed_block(block.circuit)
        ]
    # A measurement on a qubit that is quantum-used again later must keep its
    # post-measurement state, so its basis is never folded away.
    preserved_qubits = {
        stim_id for stim_id in block.measured_stim_ids if last_quantum_use.get(stim_id, -1) > block.last_index
    }
    optimized = _transpile_tick_block(
        block.circuit,
        block_number=block_number,
        preserved_measurement_qubits=preserved_qubits,
        allow_t=allow_t,
    )
    return _split_mixed_block(optimized)


def _transpile_tick_block(
    block: stim.Circuit,
    *,
    block_number: int,
    preserved_measurement_qubits: AbstractSet[int] = frozenset(),
    allow_t: bool = False,
) -> stim.Circuit:
    if allow_t and any(instruction.tag in T_ANGLES for instruction in block):
        instructions = list(iter_instructions(block))
        result = stim.Circuit()
        pending = stim.Circuit()
        for index, instruction in enumerate(instructions):
            if instruction.tag in T_ANGLES:
                # Qubits used from this T onward must keep their post-measurement state.
                used_later = {stim_id for later in instructions[index:] for stim_id in _tracked_qubits(later)}
                result += _transpile_tick_block(
                    pending,
                    block_number=block_number,
                    preserved_measurement_qubits=preserved_measurement_qubits | used_later,
                )
                pending = stim.Circuit()
                result.append(instruction)
            else:
                pending.append(instruction)
        result += _transpile_tick_block(
            pending, block_number=block_number, preserved_measurement_qubits=preserved_measurement_qubits
        )
        return result
    try:
        return transpile(
            block,
            optimize=True,
            preserved_measurement_qubits=preserved_measurement_qubits,
        )
    except UnsupportedInstructionError as ex:
        msg = f"Stim unitary TICK block {block_number} failed to transpile: {ex}"
        raise UnsupportedInstructionError(msg) from ex


def _is_quantum_operation(instruction: stim.CircuitInstruction) -> bool:
    return (
        _is_unitary_instruction(instruction)
        or _is_feedback_instruction(instruction)
        or instruction.name in RESET_AXES
        or instruction.name in DIRECT_MEASUREMENT_AXES
        or instruction.name == "MPP"
    )


def _split_mixed_block(  # ruff:ignore[complex-structure, too-many-branches, too-many-locals]
    block: stim.Circuit,
) -> list[stim.Circuit]:
    r"""Split one TICK block into unitary-only, measurement-only, and feedback-only parts.

    Instructions are greedily placed into the earliest compatible part.
    Per-qubit instruction order is preserved: an instruction never lands in an
    earlier part than a previous touch of its qubit, and a single-qubit
    measurement is pushed strictly past a preceding single-qubit measurement
    of the same qubit. (A preceding MPP touch may share the measurement part;
    fragment construction still applies the direct measurement after the MPP.)
    Record-producing and record-consuming instructions (including
    record-controlled feedback) keep their relative order so ``rec[-k]``
    targets stay valid.

    Returns
    -------
    `list`\[``stim.Circuit``\]
        Block parts to be emitted in order, separated by internal TICKs.
    """
    part_kinds: list[str] = []
    part_instructions: list[list[stim.CircuitInstruction]] = []
    last_part_of_qubit: dict[int, int] = {}
    last_touch_is_single_measurement: dict[int, bool] = {}
    record_floor = 0

    for instruction in _atomized_block_instructions(block):
        name = instruction.name
        is_measurement = name == "MPP" or name in DIRECT_MEASUREMENT_AXES
        is_feedback = _is_feedback_instruction(instruction)
        is_quantum = _is_quantum_operation(instruction)
        if is_measurement:
            kind = "measurement"
            allowed_kinds: tuple[str, ...] = ("measurement",)
        elif is_feedback:
            kind = "feedback"
            allowed_kinds = ("feedback",)
        elif _is_unitary_instruction(instruction):
            kind = "unitary"
            allowed_kinds = ("unitary",)
        else:
            kind = "unitary"
            allowed_kinds = ("unitary", "measurement", "feedback")
        is_record_ordered = (
            instruction.num_measurements > 0
            or is_feedback
            or name in {"DETECTOR", "MPAD", "OBSERVABLE_INCLUDE", "SHIFT_COORDS"}
        )

        lower = record_floor if is_record_ordered else 0
        if is_quantum:
            for qubit in _tracked_qubits(instruction):
                last_part = last_part_of_qubit.get(qubit)
                if last_part is None:
                    continue
                bump = 1 if is_measurement and last_touch_is_single_measurement[qubit] else 0
                lower = max(lower, last_part + bump)

        part_index = lower
        while part_index < len(part_kinds) and part_kinds[part_index] not in allowed_kinds:
            part_index += 1
        if part_index == len(part_kinds):
            part_kinds.append(kind)
            part_instructions.append([])
        part_instructions[part_index].append(instruction)

        if is_quantum:
            for qubit in _tracked_qubits(instruction):
                last_part_of_qubit[qubit] = part_index
                last_touch_is_single_measurement[qubit] = name in DIRECT_MEASUREMENT_AXES
        if is_record_ordered:
            record_floor = part_index

    parts: list[stim.Circuit] = []
    for instructions in part_instructions:
        part = stim.Circuit()
        for instruction in instructions:
            part.append(instruction)
        parts.append(part)
    return parts


def _defused_feedback_instructions(instruction: stim.CircuitInstruction) -> Iterator[stim.CircuitInstruction]:
    """Yield a controlled-Pauli instruction split per target group when it carries feedback.

    Stim fuses adjacent same-name instructions, so ``CZ rec[-1] 0`` next to a
    plain ``CZ 0 1`` arrives as one instruction mixing record-controlled and
    unitary target groups. Splitting per group lets the feedback groups take
    the feedback import path while the plain groups stay unitary gates.

    Yields
    ------
    ``stim.CircuitInstruction``
        The original instruction, or one instruction per target group.
    """
    if instruction.name in _CONTROLLED_PAULI_GATES and _is_feedback_instruction(instruction):
        groups = instruction.target_groups()
        if len(groups) > 1:
            gate_args = instruction.gate_args_copy()
            for group in groups:
                yield stim.CircuitInstruction(instruction.name, list(group), gate_args, tag=instruction.tag)
            return
    yield instruction


def _atomized_block_instructions(block: stim.Circuit) -> Iterator[stim.CircuitInstruction]:
    """Yield block instructions split into independently placeable units.

    Stim fuses adjacent same-name instructions, so a repeated measurement of
    one qubit can arrive as a single multi-target instruction (each target is
    one measurement record and must be placed independently), and a
    record-controlled ``CZ rec[-1] 0`` next to a plain ``CZ 0 1`` arrives as
    one instruction mixing feedback and unitary target groups. The split
    places each unit in its own part, and parts are emitted TICK-separated,
    so the units are not re-fused downstream.

    Yields
    ------
    ``stim.CircuitInstruction``
        Original instructions, with single-qubit measurement instructions
        emitted once per target and feedback-carrying controlled-Pauli
        instructions emitted once per target group.
    """
    for instruction in iter_instructions(block):
        if instruction.name in DIRECT_MEASUREMENT_AXES and instruction.num_measurements > 1:
            gate_args = instruction.gate_args_copy()
            for target in instruction.targets_copy():
                yield stim.CircuitInstruction(instruction.name, [target], gate_args, tag=instruction.tag)
        else:
            yield from _defused_feedback_instructions(instruction)


class _CircuitAnalyzer:
    """Mutable state for the single-pass Stim circuit analysis.

    ``DETECTOR`` and ``OBSERVABLE_INCLUDE`` annotations are resolved
    separately by `graphqomb.stim_glue._parse.collect_record_annotations`.
    """

    def __init__(self, *, allow_clifft: bool = False, measurement_count: int = 0) -> None:
        self.allow_clifft = allow_clifft
        self.blocks: list[tuple[_AnalyzedInstruction, ...]] = []
        self.current_block: list[_AnalyzedInstruction] = []
        self.measurement_count = measurement_count
        self.has_clifford_feedback = False
        self.input_initializations: dict[int, Initialization] = {}
        self.direct_measurements: list[_DirectMeasurement] = []
        self.block_has_unitary = False
        self.block_has_pauli_measurement = False

    def analyze(self, circuit: stim.Circuit) -> _CircuitAnalysis:
        for instruction in iter_instructions(circuit):
            self._process_instruction(instruction)
            self.measurement_count += instruction.num_measurements
        self._finish_block()
        return self._result()

    def _process_instruction(self, instruction: stim.CircuitInstruction) -> None:
        if instruction.name == "TICK":
            self._finish_block()
        # Not _parse.ANNOTATION_GATES: TICK is the block boundary handled
        # above, and MPAD still advances measurement_count in analyze() even
        # though it becomes no operation (idealization records its zero bits).
        elif instruction.name not in {"QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "MPAD"}:
            self._record_operation(instruction, _tracked_qubits(instruction))

    def _finish_block(self) -> None:
        self.blocks.append(tuple(self.current_block))
        self.current_block = []
        self.block_has_unitary = False
        self.block_has_pauli_measurement = False

    def _record_operation(self, instruction: stim.CircuitInstruction, instruction_qubits: set[int]) -> None:
        _validate_supported_instruction(instruction)
        record_indices = tuple(range(self.measurement_count, self.measurement_count + instruction.num_measurements))
        feedback_corrections = _feedback_corrections_from_instruction(
            instruction,
            measurement_count=self.measurement_count,
            allow_clifft=self.allow_clifft,
        )
        if self.allow_clifft and feedback_corrections and feedback_corrections[0].gate not in _PAULI_GATES:
            self.has_clifford_feedback = True
        analyzed = _AnalyzedInstruction(
            instruction,
            record_indices,
            frozenset(instruction_qubits),
            feedback_corrections,
        )
        self.current_block.append(analyzed)

        is_unitary = _is_unitary_instruction(instruction)
        is_pauli_measurement = instruction.name == "MPP" or instruction.name in DIRECT_MEASUREMENT_AXES
        self._validate_block_separation(
            is_unitary=is_unitary,
            is_pauli_measurement=is_pauli_measurement,
        )
        reset_axis = RESET_AXES.get(instruction.name)
        if reset_axis is not None:
            # The last leading reset determines the initialization, so it
            # overwrites earlier ones even when its tag is empty.
            initialization = Initialization(axis=reset_axis, tag=instruction.tag)
            self.input_initializations.update(dict.fromkeys(instruction_qubits, initialization))

        if instruction.name in DIRECT_MEASUREMENT_AXES:
            self.direct_measurements.extend(_direct_measurements_from_instruction(analyzed))

    def _validate_block_separation(self, *, is_unitary: bool, is_pauli_measurement: bool) -> None:
        self.block_has_unitary |= is_unitary
        self.block_has_pauli_measurement |= is_pauli_measurement
        if self.block_has_unitary and self.block_has_pauli_measurement:
            msg = "Pauli measurement instructions must be separated from unitary gate instructions by TICK."
            raise ValueError(msg)

    def _result(self) -> _CircuitAnalysis:
        return _CircuitAnalysis(
            has_clifford_feedback=self.has_clifford_feedback,
            blocks=tuple(self.blocks),
            measurement_count=self.measurement_count,
            input_initializations=self.input_initializations,
            direct_measurements=tuple(self.direct_measurements),
        )


def _validate_supported_instruction(instruction: stim.CircuitInstruction) -> None:
    if (
        _is_unitary_instruction(instruction)
        or _is_feedback_instruction(instruction)
        or instruction.name in RESET_AXES
        or instruction.name in DIRECT_MEASUREMENT_AXES
        or instruction.name == "MPP"
    ):
        return
    msg = f"Unsupported Stim instruction(s): {instruction.name}."
    raise ValueError(msg)


def _is_unitary_instruction(instruction: stim.CircuitInstruction) -> bool:
    return bool(stim.gate_data(instruction.name).is_unitary and not _is_feedback_instruction(instruction))


def _is_feedback_instruction(instruction: stim.CircuitInstruction) -> bool:
    return bool(
        stim.gate_data(instruction.name).is_unitary
        and any(target.is_measurement_record_target for target in instruction.targets_copy())
    )


def _feedback_corrections_from_instruction(
    instruction: stim.CircuitInstruction,
    *,
    measurement_count: int,
    allow_clifft: bool,
) -> tuple[_FeedbackCorrection, ...]:
    if not _is_feedback_instruction(instruction):
        return ()

    corrections: list[_FeedbackCorrection] = []
    feedback = parse_feedback_tag(instruction.tag) if allow_clifft else None
    expected_group_size = 2
    for group in instruction.target_groups():
        record_positions = [index for index, target in enumerate(group) if target.is_measurement_record_target]
        if len(group) != expected_group_size or len(record_positions) != 1:
            msg = (
                f"{instruction.name} feedback groups must contain exactly one measurement record and one qubit target."
            )
            raise ValueError(msg)
        record_position = record_positions[0]
        axis = _FEEDBACK_AXES.get((instruction.name, record_position))
        if axis is None:
            msg = f"{instruction.name} does not support a measurement record target at position {record_position}."
            raise ValueError(msg)

        target_position = 1 - record_position
        name, gate = feedback or (instruction.name, _PAULIS[axis])
        stim_id = plain_qubit_target(group[target_position], name)
        record_indices = record_targets_to_absolute_indices(
            (group[record_position],),
            measurement_count=measurement_count,
            instruction_name=name,
        )
        corrections.append(_FeedbackCorrection(next(iter(record_indices)), stim_id, gate))
    return tuple(corrections)


def _direct_measurements_from_instruction(
    analyzed: _AnalyzedInstruction,
) -> list[_DirectMeasurement]:
    instruction = analyzed.instruction
    targets = instruction.targets_copy()
    if len(targets) != len(analyzed.record_indices):
        msg = f"{instruction.name} target count does not match its measurement-record count."
        raise ValueError(msg)

    measurements: list[_DirectMeasurement] = []
    seen_qubits: set[int] = set()
    axis = DIRECT_MEASUREMENT_AXES[instruction.name]
    resets = instruction.name in MEASURE_RESET_AXES
    for target, record_index in zip(targets, analyzed.record_indices, strict=True):
        stim_id = plain_qubit_target(target, instruction.name)
        if stim_id in seen_qubits:
            msg = f"{instruction.name} measures qubit {stim_id} more than once in one instruction."
            raise ValueError(msg)
        seen_qubits.add(stim_id)
        sign = Sign.MINUS if target.is_inverted_result_target else Sign.PLUS
        measurements.append(_DirectMeasurement(stim_id, record_index, axis, sign, resets=resets, tag=instruction.tag))
    return measurements


def _append_ideal_pauli_measurements(
    circuit: stim.Circuit,
    instruction: stim.CircuitInstruction,
) -> None:
    if instruction.name == "MPP":
        circuit.append("MPP", instruction.targets_copy(), tag=instruction.tag)
        return

    targets = instruction.targets_copy()
    if any(target.is_inverted_result_target for target in targets):
        msg = f"Signed {instruction.name} products are not supported; inverted targets cannot be imported."
        raise ValueError(msg)

    axis = PAIR_MEASUREMENT_AXES[instruction.name]
    expected_group_size = 2

    target_factory = {Axis.X: stim.target_x, Axis.Y: stim.target_y, Axis.Z: stim.target_z}[axis]
    for group in instruction.target_groups():
        if len(group) != expected_group_size:
            msg = f"{instruction.name} target group must contain {expected_group_size} qubit(s)."
            raise ValueError(msg)
        product_targets: list[stim.GateTarget] = []
        for index, target in enumerate(group):
            if index:
                product_targets.append(stim.target_combiner())
            product_targets.append(
                target_factory(
                    plain_qubit_target(target, instruction.name),
                )
            )
        circuit.append("MPP", product_targets, tag=instruction.tag)


@dataclass
class _FeedbackPlan:
    """Scan normalized blocks backwards, before constructing any graph.

    On each wire the next J or product measurement blocks non-Z-preserving
    gates. Until then the parity of CZs to each distinct wire endpoint
    determines whether a gate can move. A direct readout ends the wire.
    """

    local: set[_FeedbackCorrection] = field(default_factory=set)
    steps: set[int] = field(default_factory=set)
    epoch: Counter[int] = field(default_factory=Counter)
    edges: dict[int, set[tuple[int, int]]] = field(default_factory=dict)
    pending_x: dict[int, list[_FeedbackCorrection]] = field(default_factory=dict)

    def control(self, correction: _FeedbackCorrection) -> None:
        q, gate = correction.stim_id, correction.gate
        if not ca.is_z_axis_preserving(gate) and (q in self.steps or self.edges.get(q)):
            self.local.add(correction)
        elif gate.x_axis != Axis.X:
            # A preceding J supplies an independent X byproduct.
            self.pending_x.setdefault(q, []).append(correction)

    def advance(self, op: _AnalyzedInstruction) -> None:
        name = op.instruction.name
        if name == "CZ":
            for a, b in op.instruction.target_groups():
                for q, other in ((a.value, b.value), (b.value, a.value)):
                    self.edges.setdefault(q, set()).symmetric_difference_update({(other, self.epoch[other])})
            return
        for q in op.qubit_ids:
            self.epoch[q] += 1
            self.edges.pop(q, None)
            if name in DIRECT_MEASUREMENT_AXES or name in RESET_AXES:
                self.steps.discard(q)
                self.pending_x.pop(q, None)
            else:
                self.steps.add(q)
                if name != "MPP":
                    self.local.update(self.pending_x.pop(q, ()))


def _plan_local_feedback(
    blocks: Sequence[Sequence[_AnalyzedInstruction]], zero_records: frozenset[int]
) -> set[_FeedbackCorrection]:
    """Identify individual controls to expand before building any graphs.

    Returns
    -------
    set
        Controls requiring a local decomposition in the expanded circuit.
    """
    plan = _FeedbackPlan()
    for block in reversed(blocks):
        for op in reversed(block):
            if not op.feedback_corrections:
                plan.advance(op)
                continue
            for control in op.feedback_corrections:
                if control.gate not in _PAULI_GATES and control.record_index not in zero_records:
                    plan.control(control)
    return plan.local


@lru_cache(maxsize=128)
def _normalized_feedback_gadget(gate: ca.C1Element, stim_id: int) -> stim.Circuit:
    """Reuse the same short gate sequence across repetitions.

    Returns
    -------
    stim.Circuit
        Normalized gadget for read-only analysis with a relative record.
    """
    normalized, _ = _normalize_import_circuit(local_feedback_circuit(gate, stim_id), allow_t=True)
    return normalized


def _lower_feedback_blocks(
    blocks: tuple[tuple[_AnalyzedInstruction, ...], ...], zero_records: frozenset[int]
) -> tuple[tuple[_AnalyzedInstruction, ...], ...]:
    """Expand selected controls without rebuilding unrelated circuit blocks.

    Returns
    -------
    tuple
        The original blocks if all controls can use the frame, otherwise
        blocks with local gadgets inserted in the original instruction order.
    """
    local = _plan_local_feedback(blocks, zero_records)
    if not local:
        return blocks
    result: list[tuple[_AnalyzedInstruction, ...]] = []
    for block in blocks:
        if not any(c in local for op in block for c in op.feedback_corrections):
            result.append(block)
            continue
        for op in block:
            if not op.feedback_corrections:
                result.append((op,))
                continue
            for control in op.feedback_corrections:
                if control not in local:
                    single = replace(op, qubit_ids=frozenset({control.stim_id}), feedback_corrections=(control,))
                    result.append((single,))
                    continue
                normalized = _normalized_feedback_gadget(control.gate, control.stim_id)
                # The gadget produces no records. Bind its rec[-1] directly
                # to the original absolute record, even inside a repeat.
                analyzer = _CircuitAnalyzer(measurement_count=control.record_index + 1)
                result.extend(analyzer.analyze(normalized).blocks)
    return tuple(result)


def _fragments_from_blocks(  # ruff:ignore[too-many-locals]
    blocks: Sequence[Sequence[_AnalyzedInstruction]],
    *,
    context: _ImportContext,
) -> _FragmentBuildResult:
    fragments = [_identity_fragment(context)]
    z_base = 0
    stim_to_qubit = dict(context.stim_to_qubit)
    qubit_to_stim = {qubit: stim_id for stim_id, qubit in stim_to_qubit.items()}
    live_stim_ids = set(stim_to_qubit) - context.split_wire_ids
    future_use = _stim_ids_used_after_block(blocks)

    for block_index, block in enumerate(blocks):
        new_wire_ids = sorted(
            {
                stim_id
                for analyzed in block
                if analyzed.instruction.name in RESET_AXES
                for stim_id in analyzed.qubit_ids
                if stim_id in context.split_wire_ids and stim_id not in live_stim_ids
            }
        )
        if new_wire_ids:
            z_base += 1
            fragments.append(_new_wire_fragment(new_wire_ids, z=z_base, stim_to_qubit=stim_to_qubit, context=context))
            live_stim_ids.update(new_wire_ids)

        direct_items = tuple(analyzed for analyzed in block if analyzed.instruction.name in DIRECT_MEASUREMENT_AXES)
        directly_measured_stim_ids = {stim_id for analyzed in direct_items for stim_id in analyzed.qubit_ids}
        reused_measurements = tuple(
            measurement
            for analyzed in direct_items
            for measurement in _direct_measurements_from_instruction(analyzed)
            if measurement.stim_id in future_use[block_index]
        )
        unitary_instructions = tuple(
            analyzed.instruction for analyzed in block if _is_unitary_instruction(analyzed.instruction)
        )
        feedback_corrections = tuple(correction for analyzed in block for correction in analyzed.feedback_corrections)
        if unitary_instructions:
            fragment, z_base = _unitary_fragment(
                unitary_instructions,
                live_stim_ids=live_stim_ids,
                z_base=z_base,
                stim_to_qubit=stim_to_qubit,
                qubit_to_stim=qubit_to_stim,
                context=context,
            )
            fragments.append(fragment)
        else:
            mpp_stim_ids = {
                stim_id for analyzed in block if analyzed.instruction.name == "MPP" for stim_id in analyzed.qubit_ids
            }
            mpp_items = tuple(analyzed for analyzed in block if analyzed.instruction.name == "MPP")
            if mpp_items:
                fragments.append(
                    _mpp_fragment(
                        mpp_items,
                        z_base=z_base,
                        io_stim_ids=(live_stim_ids - directly_measured_stim_ids) | mpp_stim_ids,
                        stim_to_qubit=stim_to_qubit,
                        context=context,
                    )
                )
                z_base += 2
                if reused_measurements:
                    z_base += 1
                    fragments.append(
                        _reuse_fragment(
                            reused_measurements,
                            z=z_base,
                            stim_to_qubit=stim_to_qubit,
                            qubit_to_stim=qubit_to_stim,
                            context=context,
                        )
                    )
            elif feedback_corrections:
                fragments.append(
                    _feedback_fragment(
                        feedback_corrections,
                        stim_to_qubit=stim_to_qubit,
                    )
                )
            elif directly_measured_stim_ids:
                continuing_stim_ids = live_stim_ids - directly_measured_stim_ids
                if continuing_stim_ids or reused_measurements:
                    if reused_measurements:
                        z_base += 1
                    graph = GraphState()
                    _add_relocated_io_nodes(
                        graph,
                        continuing_stim_ids,
                        z=z_base,
                        stim_to_qubit=stim_to_qubit,
                        context=context,
                    )
                    fragments.append(
                        _reuse_fragment(
                            reused_measurements,
                            z=z_base,
                            graph=graph,
                            stim_to_qubit=stim_to_qubit,
                            qubit_to_stim=qubit_to_stim,
                            context=context,
                        )
                    )

        reused_stim_ids = {measurement.stim_id for measurement in reused_measurements}
        live_stim_ids.difference_update(directly_measured_stim_ids - reused_stim_ids)

    return _FragmentBuildResult(
        fragments=fragments,
        stim_to_qubit=stim_to_qubit,
        qubit_to_stim=qubit_to_stim,
    )


def _stim_ids_used_after_block(blocks: Sequence[Sequence[_AnalyzedInstruction]]) -> list[set[int]]:
    future: list[set[int]] = []
    seen: set[int] = set()
    for block in reversed(blocks):
        future.append(set(seen))
        for analyzed in block:
            seen.update(analyzed.qubit_ids)
    future.reverse()
    return future


def _reuse_fragment(  # ruff:ignore[too-many-arguments]
    reused_measurements: Sequence[_DirectMeasurement],
    *,
    z: float,
    stim_to_qubit: dict[int, int],
    qubit_to_stim: dict[int, int],
    context: _ImportContext,
    graph: GraphState | None = None,
) -> _Fragment:
    """Measure reused qubits in place and restart their wires on fresh qubit indices.

    Each reused measurement binds an internal measured node onto the qubit's
    current wire end and opens a continuation wire on a freshly issued qubit
    index. The continuation node reuses the qubit's XY coordinates at z
    and is initialized in the positive eigenstate of the measurement axis.
    After a plain measurement the correction flows condition the continuation
    on the outcome; after a measure-reset gate the re-prepared eigenstate is
    outcome-independent, so no flow entry is added.

    Returns
    -------
    `_Fragment`
        Fragment holding the measured nodes, continuation wires, and flows.

    Raises
    ------
    ValueError
        If a reused plain measurement has an inverted target. (An inverted
        measure-reset target is fine: the reset discards the outcome.)
    """
    if graph is None:
        graph = GraphState()
    xflow: dict[int, set[int]] = {}
    zflow: dict[int, set[int]] = {}
    record_nodes: dict[int, int] = {}

    for measurement in reused_measurements:
        if measurement.sign is Sign.MINUS and not measurement.resets:
            msg = (
                f"Stim qubit {measurement.stim_id} is reused after an inverted single-qubit measurement; "
                "inverted measurement targets are only supported when they end the qubit's lifetime."
            )
            raise ValueError(msg)
        old_qubit = stim_to_qubit[measurement.stim_id]
        new_qubit = len(qubit_to_stim)
        measured_node = graph.add_node()
        graph.register_input(measured_node, old_qubit)
        graph.assign_meas_basis(measured_node, AxisMeasBasis(measurement.axis, measurement.sign))
        coord = context.coordinate_by_stim_id.get(measurement.stim_id)
        continuation_node = graph.add_node(coordinate=_coordinate_at_z(coord, z) if coord is not None else None)
        # Only a measure-reset's re-preparation exists as a reset in the
        # original circuit; a plain measurement's continuation is synthesized,
        # so its measurement tag is not an initialization tag.
        graph.register_input(
            continuation_node,
            new_qubit,
            init=Initialization(axis=measurement.axis, tag=measurement.tag if measurement.resets else ""),
        )
        graph.register_output(continuation_node, new_qubit)
        if measurement.resets:
            # A measure-reset gate re-prepares the positive eigenstate no
            # matter the outcome, so the continuation needs no correction.
            pass
        elif measurement.axis == Axis.Z:
            # The conditional X re-preparing |m> acts before later entangling
            # CZs, so it needs the derived odd-neighbor Z propagation that a
            # regular xflow entry receives.
            xflow[measured_node] = {continuation_node}
        else:
            # X and Y eigenstates are re-prepared by a conditional Z, which
            # commutes with later CZs and stays a bare zflow entry.
            zflow[measured_node] = {continuation_node}
        record_nodes[measurement.record_index] = measured_node
        stim_to_qubit[measurement.stim_id] = new_qubit
        qubit_to_stim[new_qubit] = measurement.stim_id

    return _Fragment(graph=graph, wire_flow=Feedforward(xflow), record_nodes=record_nodes, continuation_zflow=zflow)


def _feedback_fragment(
    corrections: Sequence[_FeedbackCorrection],
    *,
    stim_to_qubit: Mapping[int, int],
) -> _Fragment:
    graph = GraphState()
    node_by_stim_id: dict[int, int] = {}
    for correction in corrections:
        if correction.stim_id in node_by_stim_id:
            continue
        node = graph.add_node()
        qubit = stim_to_qubit[correction.stim_id]
        graph.register_input(node, qubit)
        graph.register_output(node, qubit)
        node_by_stim_id[correction.stim_id] = node

    return _Fragment(
        graph=graph,
        wire_flow=Feedforward({}),
        record_nodes={},
        feedback_targets=tuple(
            _FeedbackTarget(
                record_index=correction.record_index,
                node=node_by_stim_id[correction.stim_id],
                gate=correction.gate,
            )
            for correction in corrections
        ),
    )


def _identity_fragment(context: _ImportContext) -> _Fragment:
    graph = GraphState()
    for stim_id, qubit_index in sorted(context.stim_to_qubit.items()):
        if stim_id in context.split_wire_ids:
            # Split wires start at their reset position, not at the circuit input.
            continue
        coord = context.coordinate_by_stim_id.get(stim_id)
        node = graph.add_node(coordinate=_coordinate_at_z(coord, 0) if coord is not None else None)
        graph.register_input(
            node, qubit_index, init=context.input_initializations.get(stim_id, Initialization(axis=Axis.Z))
        )
        graph.register_output(node, qubit_index)
    return _Fragment(
        graph=graph,
        wire_flow=Feedforward({}),
        record_nodes={},
    )


def _new_wire_fragment(
    stim_ids: Sequence[int],
    *,
    z: int,
    stim_to_qubit: Mapping[int, int],
    context: _ImportContext,
) -> _Fragment:
    """Open fresh wires for reset-started lifetimes at their reset position.

    Each wire reuses its original qubit's XY coordinates at z and is
    initialized in the positive eigenstate of its last leading reset axis.
    The reset discards the previous state, so the wire carries no outcome
    conditioning; the replaced wire simply ends (a measured wire ended at its
    measurement, an unmeasured wire remains a pattern output).

    Returns
    -------
    `_Fragment`
        Fragment holding the fresh input/output wires.
    """
    graph = GraphState()
    for stim_id in stim_ids:
        coord = context.coordinate_by_stim_id.get(stim_id)
        node = graph.add_node(coordinate=_coordinate_at_z(coord, z) if coord is not None else None)
        qubit = stim_to_qubit[stim_id]
        graph.register_input(node, qubit, init=context.input_initializations[stim_id])
        graph.register_output(node, qubit)
    return _Fragment(graph=graph, wire_flow=Feedforward({}), record_nodes={})


def _unitary_fragment(  # ruff:ignore[too-many-arguments]
    block: Sequence[stim.CircuitInstruction],
    *,
    live_stim_ids: set[int],
    z_base: int,
    stim_to_qubit: Mapping[int, int],
    qubit_to_stim: Mapping[int, int],
    context: _ImportContext,
) -> tuple[_Fragment, int]:
    ordered_stim_ids = sorted(live_stim_ids)
    stim_to_local = {stim_id: local_index for local_index, stim_id in enumerate(ordered_stim_ids)}
    local_to_global = {local_index: stim_to_qubit[stim_id] for stim_id, local_index in stim_to_local.items()}
    circuit = Circuit(len(ordered_stim_ids))
    for instruction in block:
        _append_unitary_instruction(circuit, instruction, stim_to_local, allow_t=context.allow_t)

    local = _circuit2graph_context(circuit, CircuitScheduleStrategy.PARALLEL)
    graph, node_map, boundary_czs = _copy_graph_with_qindices(local.graph, local_to_global)
    xflow = _remap_flow(local.gflow, node_map)
    z_span = _apply_unitary_coordinates(
        graph,
        xflow,
        z_base=z_base,
        qubit_to_stim=qubit_to_stim,
        context=context,
    )
    return (
        _Fragment(
            graph=graph,
            wire_flow=Feedforward(xflow),
            record_nodes={},
            boundary_czs=boundary_czs,
        ),
        z_base + z_span,
    )


def _apply_unitary_coordinates(
    graph: GraphState,
    xflow: Mapping[int, set[int]],
    *,
    z_base: int,
    qubit_to_stim: Mapping[int, int],
    context: _ImportContext,
) -> int:
    output_node_by_qubit = {qubit: node for node, qubit in graph.output_node_indices.items()}
    chains: dict[int, list[int]] = {}
    chain_nodes: set[int] = set()
    for input_node, qubit in graph.input_node_indices.items():
        output_node = output_node_by_qubit[qubit]
        chain = [input_node]
        visited = {input_node}
        while chain[-1] != output_node:
            targets = xflow.get(chain[-1])
            if targets is None or len(targets) != 1:
                msg = f"Transpiled unitary wire for qubit {qubit} is not a single X-flow chain."
                raise ValueError(msg)
            next_node = next(iter(targets))
            if next_node in visited:
                msg = f"Transpiled unitary wire for qubit {qubit} contains an X-flow cycle."
                raise ValueError(msg)
            chain.append(next_node)
            visited.add(next_node)
        chains[qubit] = chain
        chain_nodes.update(chain)

    if chain_nodes != graph.nodes:
        msg = "Transpiled unitary graph contains a node outside its data-wire X-flow chains."
        raise ValueError(msg)

    max_chain_depth = max((len(chain) - 1 for chain in chains.values()), default=0)
    z_span = max(1, max_chain_depth)
    for qubit, chain in chains.items():
        coord = context.coordinate_by_stim_id.get(qubit_to_stim[qubit])
        if coord is None:
            continue
        depth = len(chain) - 1
        if depth == 0:
            graph.set_coordinate(chain[0], _coordinate_at_z(coord, z_base + z_span))
            continue
        for layer, node in enumerate(chain):
            z = z_base + z_span * layer / depth
            graph.set_coordinate(node, _coordinate_at_z(coord, z))
    return z_span


def _copy_graph_with_qindices(
    graph: GraphState,
    local_to_global: Mapping[int, int],
) -> tuple[GraphState, dict[int, int], tuple[tuple[int, int], ...]]:
    copied = GraphState()
    node_map = {node: copied.add_node() for node in sorted(graph.nodes)}
    inputs = graph.input_node_indices
    boundary_czs = []
    for node1, node2 in graph.edges:
        a, b = node_map[node1], node_map[node2]
        copied.add_edge(a, b)
        if node1 in inputs and node2 in inputs:
            boundary_czs.append((a, b))
    for node, q_index in graph.input_node_indices.items():
        copied.register_input(node_map[node], local_to_global[q_index])
    for node, q_index in graph.output_node_indices.items():
        copied.register_output(node_map[node], local_to_global[q_index])
    for node, meas_basis in graph.meas_bases.items():
        copied.assign_meas_basis(node_map[node], meas_basis)
    for node, local_clifford in graph.local_cliffords.items():
        copied.apply_local_clifford(node_map[node], local_clifford)
    for node, coordinate in graph.coordinates.items():
        copied.set_coordinate(node_map[node], coordinate)
    return copied, node_map, tuple(boundary_czs)


def _append_unitary_instruction(
    circuit: Circuit,
    instruction: stim.CircuitInstruction,
    stim_to_qubit: Mapping[int, int],
    *,
    allow_t: bool = False,
) -> None:
    for group in instruction.target_groups():
        qubits = [plain_qubit_target(target, instruction.name) for target in group]
        mapped = [stim_to_qubit[qubit] for qubit in qubits]
        j_angle = STIM_GATE_J_ANGLES.get(instruction.name)
        if allow_t and instruction.tag in T_ANGLES:
            circuit.apply_macro_gate(J(mapped[0], T_ANGLES[instruction.tag]))
            circuit.apply_macro_gate(J(mapped[0], 0.0))
        elif j_angle is not None:
            circuit.apply_macro_gate(J(mapped[0], j_angle))
        elif instruction.name == "CZ":
            circuit.apply_macro_gate(CZ((mapped[0], mapped[1])))
        else:
            msg = f"Stim parser emitted unsupported basis instruction: {instruction.name}."
            raise AssertionError(msg)


def _mpp_fragment(
    block: Sequence[_AnalyzedInstruction],
    *,
    z_base: int,
    io_stim_ids: set[int],
    stim_to_qubit: Mapping[int, int],
    context: _ImportContext,
) -> _Fragment:
    signed_products: list[tuple[PauliSupport, Sign]] = []
    cat_rows: set[int] = set()
    path_rows: dict[int, dict[int, tuple[int, ...]]] = {}
    for analyzed in block:
        products = mpp_targets_to_signed_products(analyzed.instruction.targets_copy())
        tag = analyzed.instruction.tag
        rows = range(len(signed_products), len(signed_products) + len(products))
        if tag == _MPP_PATH_TAG or tag.startswith(_MPP_PATH_TAG + "|"):
            groups = _parse_ancilla_path(tag)
            for row, (support, _) in zip(rows, products, strict=True):
                path_rows[row] = _path_leg_indices(groups, support, context.y_foliation)
        elif _mpp_ancilla_kind(tag, context.mpp_ancilla) == "cat":
            cat_rows.update(rows)
        signed_products.extend(products)
    supports = tuple(support for support, _sign in signed_products)
    # `stim_mpp_extraction_from_records` keeps the product order, so product i
    # becomes stabilizer row i and therefore ancilla node `ancilla_nodes[i]`.
    # Type I couples each Y factor through both X and Z legs. Its raw
    # ancilla parity measures (-1)**(n_y * (n_y + 1) // 2) times the
    # Hermitian Pauli product, so compensate before applying the source sign.
    negative_rows = frozenset(
        row
        for row, (support, sign) in enumerate(signed_products)
        if (sign is Sign.MINUS)
        ^ (context.y_foliation is YFoliation.TYPE_I and sum(pauli == "Y" for _, pauli in support) % 4 in {1, 2})
    )
    _validate_commuting_mpp_supports(supports)
    record_indices = tuple(record_index for analyzed in block for record_index in analyzed.record_indices)
    # Only detectors referencing one of this block's records can select a row;
    # the others would be dropped by the extraction anyway, so skip them.
    touched_detectors = sorted(
        {detector for record_index in record_indices for detector in context.detectors_by_record.get(record_index, ())}
    )
    extraction = stim_mpp_extraction_from_records(
        supports,
        record_indices,
        coordinate_by_stim_id=context.coordinate_by_stim_id,
        detector_record_indices=[context.detector_record_indices[detector] for detector in touched_detectors],
        logical_observable_record_indices=context.logical_observable_record_indices,
        detector_tags=[context.detector_tags[detector] for detector in touched_detectors],
    )
    return _mpp_graph_fragment(
        extraction,
        record_indices=record_indices,
        negative_rows=negative_rows,
        cat_rows=cat_rows,
        path_rows=path_rows,
        z_base=z_base,
        io_stim_ids=io_stim_ids,
        stim_to_qubit=stim_to_qubit,
        context=context,
    )


def _parse_ancilla_path(tag: str) -> dict[int, tuple[int, ...]]:
    """Read ancilla labels and zero-based factor positions from a ``gq1.path`` tag.

    In ``gq1.path|6=2,0|7=1``, ancilla 6 comes first on the path and
    touches factor 2 before factor 0. The label is local to each product.
    One Stim instruction can apply this tag to several products of different
    lengths, so `_path_leg_indices` checks coverage for each product separately.

    Returns
    -------
    dict
        Ordered factor positions for each label.

    Raises
    ------
    ValueError
        If the path has missing fields, malformed numbers or repeated labels.
    """
    groups: dict[int, tuple[int, ...]] = {}
    for field_text in tag.split("|")[1:]:
        label, _, indices = field_text.partition("=")
        positions = indices.split(",")
        if not all(part.isascii() and part.isdecimal() for part in (label, *positions)):
            msg = f"Invalid MPP path group {field_text!r}. Expected a label and factor positions such as '6=0,2'."
            raise ValueError(msg)
        if int(label) in groups:
            msg = f"Repeated MPP path ancilla label {label}."
            raise ValueError(msg)
        groups[int(label)] = tuple(map(int, positions))
    if not groups:
        msg = "An MPP path requires at least one group, for example 'gq1.path|6=0,2|7=1,3'."
        raise ValueError(msg)
    return groups


def _path_leg_indices(
    groups: Mapping[int, tuple[int, ...]], support: PauliSupport, foliation: YFoliation
) -> dict[int, tuple[int, ...]]:
    """Validate one product's factor assignment and map it to indices in ``mpp_legs``.

    The tag counts Pauli factors, but a Type I Y factor contributes two
    graph edges. Expanding each factor before applying the tagged order
    keeps its Z and X legs together on one ancilla and accounts for the
    shift in all subsequent leg indices.

    Returns
    -------
    dict
        Ordered leg indices for each ancilla label.

    Raises
    ------
    ValueError
        If any target is missing, repeated or out of range for this product.
    """
    positions = [i for group in groups.values() for i in group]
    if len(positions) != len(support) or set(positions) != set(range(len(support))):
        msg = f"MPP path must cover factor positions 0 through {len(support) - 1} exactly once, got {positions}."
        raise ValueError(msg)
    by_target: list[range] = []
    start = 0
    for _, axis in support:
        stop = start + (2 if axis == "Y" and foliation is YFoliation.TYPE_I else 1)
        by_target.append(range(start, stop))
        start = stop
    return {label: tuple(i for p in group for i in by_target[p]) for label, group in groups.items()}


def _mpp_ancilla_kind(tag: str, default: Literal["single", "cat"]) -> Literal["single", "cat"]:
    r"""Return the ancilla kind a Pauli-product instruction asks for with its tag.

    Only the whole tags ``ancilla=cat`` and ``ancilla=single`` name a kind.
    Stim tags are free text that other tools also write, so any other tag
    keeps default. One that starts with ``ancilla=`` is probably meant for
    this importer and also raises a warning.

    Returns
    -------
    `typing.Literal`\["single", "cat"\]
        The kind named by the tag, or default.
    """
    if tag == _MPP_ANCILLA_TAG_PREFIX + "single":
        return "single"
    if tag == _MPP_ANCILLA_TAG_PREFIX + "cat":
        return "cat"
    if tag.startswith(_MPP_ANCILLA_TAG_PREFIX):
        msg = (
            f"The tag {tag!r} of a Pauli-product measurement names no ancilla kind; only 'ancilla=cat' and "
            f"'ancilla=single' do. Its products use mpp_ancilla={default!r}."
        )
        # Reported at the public import function, as the coordinate warning is.
        warnings.warn(msg, stacklevel=5)
    return default


def _validate_commuting_mpp_supports(supports: Sequence[PauliSupport]) -> None:
    # Anticommutation needs a shared qubit, so only products overlapping on some
    # qubit are compared, in the (left, right) order a full pairwise scan would
    # use; the first anticommuting pair found is the one that scan would report.
    products_by_qubit: dict[int, list[int]] = {}
    for index, support in enumerate(supports):
        for qubit, _pauli in support:
            products_by_qubit.setdefault(qubit, []).append(index)
    for left_index, left in enumerate(supports):
        overlapping = {other for qubit, _pauli in left for other in products_by_qubit[qubit] if other > left_index}
        for right_index in sorted(overlapping):
            if not pauli_products_commute(left, supports[right_index]):
                msg = (
                    "MPP products within one TICK block must commute; "
                    f"products {left_index} and {right_index} anticommute."
                )
                raise ValueError(msg)


def _mpp_graph_fragment(  # ruff:ignore[too-many-arguments]
    extraction: StimMppExtraction,
    *,
    record_indices: Sequence[int],
    negative_rows: AbstractSet[int],
    cat_rows: AbstractSet[int],
    path_rows: Mapping[int, dict[int, tuple[int, ...]]],
    z_base: int,
    io_stim_ids: set[int],
    stim_to_qubit: Mapping[int, int],
    context: _ImportContext,
) -> _Fragment:
    qubit_indices = {column: stim_to_qubit[stim_id] for column, stim_id in extraction.column_to_stim.items()}
    result = build_graph_state(
        extraction.code,
        z_base=z_base,
        y_foliation=context.y_foliation,
        data_as_io=True,
        qubit_indices=qubit_indices,
    )
    # Compensating the foliation phase and source sign changes only the sign;
    # keep the axis build_graph_state chose (Y for odd-Y rows under Type I).
    for row in sorted(negative_rows):
        ancilla_node = result.ancilla_nodes[row]
        result.graph.assign_meas_basis(ancilla_node, result.graph.meas_bases[ancilla_node].flip())
    active_stim_ids = set(extraction.stim_to_column)
    _add_relocated_io_nodes(
        result.graph,
        io_stim_ids - active_stim_ids,
        z=z_base + 2,
        stim_to_qubit=stim_to_qubit,
        context=context,
    )
    if len(record_indices) != len(result.ancilla_nodes):
        msg = "Imported MPP record count does not match the generated ancilla-node count."
        raise ValueError(msg)
    fragment = _Fragment(
        graph=result.graph,
        wire_flow=Feedforward(_mpp_flow(result)),
        record_nodes={record_indices[row]: node for row, node in result.ancilla_nodes.items()},
        mpp_extractions=(extraction,),
    )
    _assign_mpp_legs(fragment, record_indices, _legs_in_target_order(result, extraction), cat_rows, path_rows)
    return fragment


def _assign_mpp_legs(
    fragment: _Fragment,
    record_indices: Sequence[int],
    legs_by_row: Mapping[int, list[int]],
    cat_rows: AbstractSet[int],
    path_rows: Mapping[int, dict[int, tuple[int, ...]]],
) -> None:
    """Apply each product's ancilla layout in place and record its data edges.

    A path can group nonadjacent factors or reverse their contact order.
    Keeping ``mpp_legs`` in Stim target order lets callers trace each edge
    back to the source product. The path stores the indices the scheduler
    needs to recover each ancilla's contact order.
    """
    # Each split moves only its own ancilla. Take a single coordinate snapshot for the block.
    coordinates = fragment.graph.coordinates if cat_rows or path_rows else {}
    for row, record in enumerate(record_indices):
        ancilla = fragment.record_nodes[record]
        legs = legs_by_row[row]
        leg_ancillas = [ancilla] * len(legs)
        if row in path_rows:
            groups = path_rows[row]
            indices = tuple(groups.values())
            nodes, connectors = _split_product_ancilla(
                fragment.graph,
                ancilla,
                [[legs[i] for i in group] for group in indices],
                fragment.wire_flow.xflow,
                coordinates,
                close=False,
            )
            fragment.ancilla_paths[record] = MppAncillaPath(tuple(groups), nodes, connectors, indices)
            for node, group in zip(nodes, indices, strict=True):
                for i in group:
                    leg_ancillas[i] = node
        elif row in cat_rows and len(legs) >= _MIN_CAT_LEGS:
            nodes, connectors = _split_product_ancilla(
                fragment.graph, ancilla, [[leg] for leg in legs], fragment.wire_flow.xflow, coordinates, close=True
            )
            fragment.cat_rings[record] = MppCatRing(nodes, connectors)
            leg_ancillas = list(nodes)
        fragment.mpp_legs[record] = tuple(zip(leg_ancillas, legs, strict=True))


def _legs_in_target_order(
    result: StabilizerGraphStateBuildResult, extraction: StimMppExtraction
) -> dict[int, list[int]]:
    r"""List the data nodes joined to each product ancilla in the order of the product's targets.

    A target with several legs, a Y factor under Type I foliation, lists them
    from the lower data layer up, so its Z leg precedes its X leg.

    Returns
    -------
    `dict`\[`int`, `list`\[`int`\]\]
        Stabilizer row to the data nodes of its legs.
    """
    nodes_by_column: dict[int, list[int]] = {}
    for (column, _layer), node in sorted(result.data_nodes.items()):
        nodes_by_column.setdefault(column, []).append(node)
    legs_by_row: dict[int, list[int]] = {}
    for row, ancilla in result.ancilla_nodes.items():
        neighbors = result.graph.neighbors(ancilla)
        legs_by_row[row] = [
            node
            for stim_id, _pauli in extraction.supports[row]
            for node in nodes_by_column[extraction.stim_to_column[stim_id]]
            if node in neighbors
        ]
    return legs_by_row


def _between(
    start: tuple[float, ...] | None, end: tuple[float, ...] | None, fraction: float
) -> tuple[float, ...] | None:
    """Interpolate a position for an ancilla or connector between two nodes.

    Coordinates are optional in Stim. Leaving the position unset when the
    endpoints lack compatible coordinates lets the importer build the same
    graph even for a circuit with only a partial layout.

    Returns
    -------
    tuple or None
        The point a fraction of the way from start to end, or `None` if
        either endpoint is missing or their dimensions differ.
    """
    if start is None or end is None or len(start) != len(end):
        return None
    return tuple(s + fraction * (e - s) for s, e in zip(start, end, strict=True))


def _split_product_ancilla(  # ruff:ignore[too-many-arguments]
    graph: GraphState,
    ancilla: int,
    groups: Sequence[Sequence[int]],
    xflow: dict[int, set[int]],
    coordinates: Mapping[int, tuple[float, ...]],
    *,
    close: bool,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Teleport a product ancilla along a path, optionally closing a full cat ring.

    Assign each group of data legs to one ancilla while measuring a single
    Pauli product across all groups. An X-measured connector between
    successive ancillas gives two Hadamard steps, so the wire carries the
    accumulated parity into the next group in the same basis. Keeping the
    original ancilla last preserves its measurement basis, edges to other
    products and corrected record.

    For a full cat ring, each ancilla carries one leg. The extra connector
    closes the ring outside the wire flow so its corrected outcome can
    flag faults. An open path has no such flag.

    Returns
    -------
    tuple
        Ancilla nodes in path order and their connectors.
    """
    if len(groups) == 1:
        return (ancilla,), ()
    x_basis = AxisMeasBasis(Axis.X, Sign.PLUS)

    # Symmetric groups can have identical centroids. Anchor each group
    # to its first data leg, as for a one-leg node of a full cat ring.
    origin = coordinates.get(ancilla)
    positions = [_between(origin, coordinates.get(group[0]), 0.5) for group in groups]
    nodes: list[int] = []
    for index, group in enumerate(groups[:-1]):
        node = graph.add_node(coordinate=positions[index])
        graph.assign_meas_basis(node, x_basis)
        for leg in group:
            graph.remove_edge(ancilla, leg)
            graph.add_edge(node, leg)
        nodes.append(node)
    nodes.append(ancilla)
    if positions[-1] is not None:
        graph.set_coordinate(ancilla, positions[-1])
    connectors: list[int] = []
    for index, left in enumerate(nodes if close else nodes[:-1]):
        following = (index + 1) % len(nodes)
        right = nodes[following]
        connector = graph.add_node(coordinate=_between(positions[index], positions[following], 1 / 3))
        graph.assign_meas_basis(connector, x_basis)
        graph.add_edge(connector, left)
        graph.add_edge(connector, right)
        connectors.append(connector)
        if following:
            xflow[left] = {connector}
            xflow[connector] = {right}
    return tuple(nodes), tuple(connectors)


def _simplify_ancilla_flow(fragment: _Fragment, xflow: dict[int, set[int]], zflow: dict[int, set[int]]) -> None:
    r"""Remove redundant corrections on open ancilla paths and full cat rings.

    An X correction on an X-measured ancilla or connector leaves its
    outcome unchanged. Treating it as a dependency can force an ancilla
    to precede the data nodes of the next group. For cat rings measuring
    ``X0*Z1*Z2`` and ``X1*Z0*Z3``, these extra constraints form a cycle
    with the data wires.

    Apply `pauli_simplification` in place only to corrections originating
    on the ancilla wire before its final node. This preserves feedforward
    from the product record and the data wires. For example, in a cat ring
    ancilla :math:`a_i` still precedes :math:`a_{i+1}`, and connector
    :math:`c_i` precedes :math:`c_{i+1}` and the data node of leg :math:`i+1`.
    """
    sources = {node for ring in fragment.cat_rings.values() for node in (*ring.cat_nodes[:-1], *ring.connectors[:-1])}
    for path in fragment.ancilla_paths.values():
        sources.update(path.ancilla_nodes[:-1])
        sources.update(path.connectors)
    if not sources:
        return
    simplified_x, simplified_z = pauli_simplification(
        fragment.graph, {node: xflow[node] for node in sources}, {node: zflow[node] for node in sources}
    )
    xflow.update(simplified_x)
    zflow.update(simplified_z)


def _add_relocated_io_nodes(
    graph: GraphState,
    stim_ids: set[int],
    *,
    z: int,
    stim_to_qubit: Mapping[int, int],
    context: _ImportContext,
) -> None:
    for stim_id in sorted(stim_ids):
        coord = context.coordinate_by_stim_id.get(stim_id)
        node = graph.add_node(coordinate=_coordinate_at_z(coord, z) if coord is not None else None)
        qubit = stim_to_qubit[stim_id]
        graph.register_input(node, qubit)
        graph.register_output(node, qubit)


def _coordinate_at_z(coord: tuple[float, ...], z: float) -> tuple[float, float, float]:
    return (float(coord[0]), float(coord[1]), float(z))


def _mpp_flow(
    result: StabilizerGraphStateBuildResult,
) -> dict[int, set[int]]:
    xflow: dict[int, set[int]] = {}
    # One global sort by (qubit, layer) groups each qubit's layer chain in order.
    chains: dict[int, list[int]] = {}
    for (data_qubit, _layer), node in sorted(result.data_nodes.items()):
        chains.setdefault(data_qubit, []).append(node)
    meas_bases = result.graph.meas_bases
    for layer_nodes in chains.values():
        for current_node, next_node in pairwise(layer_nodes):
            if current_node in meas_bases:
                xflow[current_node] = {next_node}
    return xflow


def _cancel_boundary_czs(left: GraphState, right: _Fragment) -> None:
    """Cancel CZ pairs on unchanged wire endpoints before composing fragments.

    The saved neighbors at each feedback still distinguish earlier and
    later CZs. Look only at input pairs collected during the unitary copy.
    """
    outputs = left.output_q_index_to_node
    inputs = right.graph.input_node_indices
    for a, b in right.boundary_czs:
        u, v = outputs[inputs[a]], outputs[inputs[b]]
        if v in left.neighbors(u):
            left.remove_edge(u, v)
            right.graph.remove_edge(a, b)


def _compose_fragments(fragments: Sequence[_Fragment]) -> _Fragment:
    """Fold the fragments left to right into one fragment.

    `compose_into` mutates the accumulated graph and keeps its node indices
    stable, so only each incoming fragment's small state is remapped; the
    accumulated flows, record nodes, and feedback targets are extended in
    place. The whole fold is therefore linear in the total fragment size,
    where a `graphqomb.graphstate.compose` fold would re-copy the accumulated
    graph on every step.

    Returns
    -------
    `_Fragment`
        The composed fragment. Its graph is ``fragments[0].graph``, mutated.
    """
    first = fragments[0]
    graph = first.graph
    wire_flow = Feedforward(first.wire_flow.xflow)
    zflow = {node: set(targets) for node, targets in first.continuation_zflow.items()}
    record_nodes = dict(first.record_nodes)
    feedback_targets = list(first.feedback_targets)
    mpp_extractions = list(first.mpp_extractions)
    cat_rings = dict(first.cat_rings)
    ancilla_paths = dict(first.ancilla_paths)
    mpp_legs = dict(first.mpp_legs)

    for fragment in fragments[1:]:
        if fragment.boundary_czs:
            _cancel_boundary_czs(graph, fragment)
        node_map2 = compose_into(graph, fragment.graph)
        for record_index, ring in fragment.cat_rings.items():
            cat_rings[record_index] = MppCatRing(
                cat_nodes=tuple(node_map2[node] for node in ring.cat_nodes),
                connectors=tuple(node_map2[node] for node in ring.connectors),
            )
        for record_index, path in fragment.ancilla_paths.items():
            ancilla_paths[record_index] = replace(
                path,
                ancilla_nodes=tuple(node_map2[node] for node in path.ancilla_nodes),
                connectors=tuple(node_map2[node] for node in path.connectors),
            )
        for record_index, legs in fragment.mpp_legs.items():
            mpp_legs[record_index] = tuple((node_map2[ancilla], node_map2[data]) for ancilla, data in legs)
        _merge_flow_into(wire_flow.xflow, _remap_flow(fragment.wire_flow.xflow, node_map2))
        _merge_flow_into(zflow, _remap_flow(fragment.continuation_zflow, node_map2))
        record_nodes.update(_remap_record_nodes(fragment.record_nodes, node_map2))
        feedback_targets.extend(_capture_feedback_targets(fragment.feedback_targets, node_map2, graph))
        mpp_extractions.extend(fragment.mpp_extractions)

    return _Fragment(
        graph=graph,
        wire_flow=wire_flow,
        record_nodes=record_nodes,
        feedback_targets=tuple(feedback_targets),
        mpp_extractions=tuple(mpp_extractions),
        continuation_zflow=zflow,
        cat_rings=cat_rings,
        ancilla_paths=ancilla_paths,
        mpp_legs=mpp_legs,
    )


def _merge_flow_into(flow: MutableMapping[int, set[int]], incoming: Mapping[int, set[int]]) -> None:
    """XOR the incoming correction flow into ``flow`` in place.

    Flow sources are measured nodes private to one fragment, so today the two
    maps never collide; XOR keeps a future collision Pauli-correct instead of
    silently dropping one side, as a plain dict union would.
    """
    for node, targets in incoming.items():
        flow.setdefault(node, set()).symmetric_difference_update(targets)


def _optimize_wire_teleportations(fragment: _Fragment) -> None:
    """Shorten data wires before resolving terminal readouts and deriving Z flow."""
    protected = set(fragment.record_nodes.values())
    for source, targets in fragment.continuation_zflow.items():
        protected.add(source)
        protected.update(targets)
    for feedback in fragment.feedback_targets:
        protected.add(feedback.node)
        protected.update(feedback.past_neighbors)
    # Keep X-measured ancilla chains and their data contacts intact so
    # optimization preserves the requested layout and any closing flag.
    for record, ring in fragment.cat_rings.items():
        protected.update(ring.cat_nodes)
        protected.update(ring.connectors)
        protected.update(data for _, data in fragment.mpp_legs[record])

    for record, path in fragment.ancilla_paths.items():
        protected.update(path.ancilla_nodes)
        protected.update(path.connectors)
        protected.update(data for _, data in fragment.mpp_legs[record])

    merged = _cancel_hadamard_pairs(fragment.graph, fragment.wire_flow, protected_nodes=protected)
    if merged:
        for record, legs in fragment.mpp_legs.items():
            fragment.mpp_legs[record] = tuple((ancilla, merged.get(data, data)) for ancilla, data in legs)


def _cancel_hadamard_pairs(
    graph: GraphState, wire_flow: Feedforward, *, protected_nodes: AbstractSet[int]
) -> dict[int, int]:
    """Cancel consecutive J(0) steps on the importer's composed wires in place.

    Only the importer knows which outcomes and interactions are referenced
    elsewhere. Its wire successors are available before feedback, parity
    annotations and derived Z corrections change their meaning.

    Returns
    -------
    dict
        Each merged endpoint mapped to the surviving node of its wire.

    Raises
    ------
    ValueError
        If the graph is noncanonical or the feedforward is not a wire flow.
    """
    graph.check_canonical_form()
    if wire_flow.zflow is not None or wire_flow.cflow or wire_flow.parity_check_group or wire_flow.logical_observables:
        msg = "Hadamard cancellation requires the importer's unannotated wire flow."
        raise ValueError(msg)
    xflow: MutableMapping[int, set[int]] = wire_flow.xflow
    incoming = Counter(target for targets in xflow.values() for target in targets)
    nodes = graph.nodes
    if not nodes.issuperset(xflow) or not nodes.issuperset(incoming):
        msg = "Wire flow contains nodes outside the graph."
        raise ValueError(msg)

    inputs = graph.input_node_indices
    outputs = graph.output_node_indices
    successor = {
        source: target
        for source, targets in xflow.items()
        if len(targets) == 1 and source not in outputs and source not in protected_nodes
        for target in targets
        if incoming[target] == 1
        and target not in inputs
        and target not in protected_nodes
        and target in graph.neighbors(source)
    }
    merged: dict[int, int] = {}
    # Walk in wire order regardless of node numbering. After a contraction
    # the next pair starts at the same surviving node.
    for head in sorted(successor.keys() - set(successor.values())):
        node = head
        middle = successor[head]
        while middle in successor:
            end = successor[middle]
            if not _can_cancel_hadamards(graph, node, middle, end):
                node, middle = middle, end
                continue
            _merge_wire_end(graph, node, middle, end, outputs.get(end))
            merged[end] = node
            del xflow[middle], xflow[node]
            if end in xflow:
                xflow[node] = xflow.pop(end)
            if end not in successor:
                break
            middle = successor[end]
    return merged


def _can_cancel_hadamards(graph: GraphState, node: int, middle: int, end: int) -> bool:
    for source in (node, middle):
        basis = graph.meas_bases[source]
        if determine_pauli_axis(basis) is not Axis.X:
            return False
        # Only positive X implements J(0). Preserve even a tiny rotation.
        positive_angle = math.pi / 2 if basis.plane is Plane.XZ else 0.0
        if not is_close_angle(basis.angle, positive_angle, atol=0):
            return False
    # Keep all external interactions distinct, including individual MPP legs.
    neighbors = graph.neighbors(end)
    return (
        graph.neighbors(middle) == {node, end}
        and node not in neighbors
        and graph.neighbors(node).isdisjoint(neighbors - {middle})
    )


def _merge_wire_end(graph: GraphState, node: int, middle: int, end: int, output: int | None) -> None:
    """Keep the first node's input and coordinate and take over the last node's readout and CZs."""
    graph.remove_node(middle)
    neighbors = graph.neighbors(end)
    basis = graph.meas_bases.get(end)
    graph.remove_node(end)
    if output is not None:
        graph.register_output(node, output)
    if basis is None:
        graph.clear_meas_basis(node)
    else:
        graph.assign_meas_basis(node, basis)
    for neighbor in neighbors:
        graph.add_edge(node, neighbor)


def _apply_single_measurements(
    fragment: _Fragment,
    direct_measurements: Sequence[_DirectMeasurement],
    *,
    final_stim_to_qubit: Mapping[int, int],
) -> _Fragment:
    output_node_by_qubit = {qubit: node for node, qubit in fragment.graph.output_node_indices.items()}
    record_nodes = dict(fragment.record_nodes)

    for measurement in direct_measurements:
        if measurement.record_index in record_nodes:
            # Reused measurements were bound to internal nodes during fragment construction.
            continue
        node = output_node_by_qubit[final_stim_to_qubit[measurement.stim_id]]
        fragment.graph.assign_meas_basis(node, AxisMeasBasis(measurement.axis, measurement.sign))
        record_nodes[measurement.record_index] = node

    return replace(fragment, record_nodes=record_nodes)


_FeedbackEvents = dict[int, list[tuple[int, ca.C1Element]]]


def _defer_feedback(
    graph: GraphState, feedback: _FeedbackTarget, source: int, zflow: dict[int, set[int]], events: _FeedbackEvents
) -> None:
    """Propagate a correction through later CZs, keeping its circuit position.

    Raises
    ------
    UnsupportedInstructionError
        If a combination of controls would still require a nonlocal correction.
    """
    gate = feedback.gate
    if gate.z_sign == 1 and ca.is_z_axis_preserving(gate):
        return
    later = graph.neighbors(feedback.node) ^ feedback.past_neighbors
    if not later:
        return
    if not ca.is_z_axis_preserving(gate):
        msg = f"Cannot defer Clifford feedback from record {feedback.record_index} across a later CZ."
        raise UnsupportedInstructionError(msg)
    # A propagated Z must stay on the correct side of any H on its
    # neighbor, including an H controlled by this very same record.
    if events:
        for neighbor in later & events.keys():
            events[neighbor].append((source, ca.Z))
            later.remove(neighbor)
    if later:
        zflow.setdefault(source, set()).symmetric_difference_update(later)


def _flows_with_feedback(
    fragment: _Fragment,
    *,
    zero_record_indices: frozenset[int],
) -> tuple[dict[int, set[int]], dict[int, set[int]], dict[int, dict[int, ca.C1Element]]]:
    xflow = {node: set(targets) for node, targets in fragment.wire_flow.xflow.items()}
    zflow = {node: odd_neighbors(targets, fragment.graph) for node, targets in fragment.wire_flow.xflow.items()}
    for node, targets in fragment.continuation_zflow.items():
        # Explicit entries carry the post-measurement continuation corrections.
        zflow.setdefault(node, set()).symmetric_difference_update(targets)

    _simplify_ancilla_flow(fragment, xflow, zflow)

    # Keep the order of all corrections on targets with non-Pauli feedback.
    # On every other target, Pauli corrections simply add modulo two.
    events: _FeedbackEvents = {
        feedback.node: [] for feedback in fragment.feedback_targets if feedback.gate not in _PAULI_GATES
    }
    for feedback in fragment.feedback_targets:
        source_nodes = _record_indices_to_nodes(
            frozenset({feedback.record_index}), fragment.record_nodes, zero_record_indices=zero_record_indices
        )
        if not source_nodes:
            continue
        source = next(iter(source_nodes))
        node, gate = feedback.node, feedback.gate
        if node in events:
            events[node].append((source, gate))
        else:
            if gate in {ca.X, ca.Y}:
                xflow.setdefault(source, set()).symmetric_difference_update({node})
            if gate in {ca.Z, ca.Y}:
                zflow.setdefault(source, set()).symmetric_difference_update({node})
        _defer_feedback(fragment.graph, feedback, source, zflow, events)
    if not events:
        return xflow, zflow, {}
    _check_wire_byproducts(events, xflow, zflow)
    products: dict[int, dict[int, ca.C1Element]] = {}
    for node, controls in events.items():
        for source, gate in controls:
            by_target = products.setdefault(source, {})
            by_target[node] = ca.compose(gate, by_target.get(node, ca.IDENTITY))
    # Extract Pauli factors before propagating X through any new injection probes.
    cflow = _normalize_cflow(xflow, zflow, products)
    _order_feedback_sources(fragment.graph, events, xflow, zflow, cflow)
    return xflow, zflow, cflow


def _check_wire_byproducts(events: _FeedbackEvents, xflow: dict[int, set[int]], zflow: dict[int, set[int]]) -> None:
    """Reject unresolved wire byproducts before combining correction events.

    Raises
    ------
    UnsupportedInstructionError
        If a different source's byproduct could change the gate order.
    """
    for flow, pauli in ((xflow, ca.X), (zflow, ca.Z)):
        for source, targets in flow.items():
            for node in (targets & events.keys()) - {source}:
                for other, gate in events[node]:
                    if source != other and ca.compose(gate, pauli) != ca.compose(pauli, gate):
                        msg = f"Clifford feedback on node {node} conflicts with a wire byproduct from node {source}."
                        raise UnsupportedInstructionError(msg)


def _order_feedback_sources(
    graph: GraphState,
    events: _FeedbackEvents,
    xflow: dict[int, set[int]],
    zflow: dict[int, set[int]],
    cflow: dict[int, dict[int, ca.C1Element]],
) -> None:
    """Make the frame apply noncommuting corrections in circuit order.

    Before a fixed Pauli readout P, applying P conditioned on an earlier
    record changes only the branch phase. This creates a causal edge in
    the flow, so the frame and every valid schedule agree on source order.

    Raises
    ------
    UnsupportedInstructionError
        If the required orders conflict or a source has an adaptive basis.
    """
    order = {
        (first, second)
        for controls in events.values()
        for (first, a), (second, b) in combinations(controls, 2)
        if first != second and ca.compose(a, b) != ca.compose(b, a)
    }
    if not order:
        return
    for first, second in order:
        if (second, first) in order:
            msg = f"Conflicting Clifford feedback orders between source nodes {first} and {second}."
            raise UnsupportedInstructionError(msg)
        if second in xflow.get(first, ()) or second in zflow.get(first, ()) or second in cflow.get(first, {}):
            continue
        axis = determine_pauli_axis(graph.meas_bases[second])
        if second in events or axis is None:
            msg = f"Cannot order Clifford feedback from node {first} before adaptive measurement on node {second}."
            raise UnsupportedInstructionError(msg)
        if axis in {Axis.X, Axis.Y}:
            xflow.setdefault(first, set()).add(second)
        if axis in {Axis.Z, Axis.Y}:
            zflow.setdefault(first, set()).add(second)
    check_dag(dag_from_flow(graph, xflow, zflow, cflow))


def _measurement_annotations(
    annotations: RecordAnnotations,
    *,
    record_nodes: Mapping[int, int],
    zero_record_indices: frozenset[int],
) -> tuple[list[set[int]], list[str], dict[int, set[int]]]:
    if not record_nodes and not zero_record_indices:
        return [], [], {}

    parity_check_groups = [
        _record_indices_to_nodes(record_indices, record_nodes, zero_record_indices=zero_record_indices)
        for record_indices in annotations.detectors
    ]
    logical_observables = {
        logical_idx: _record_indices_to_nodes(
            record_indices,
            record_nodes,
            zero_record_indices=zero_record_indices,
        )
        for logical_idx, record_indices in annotations.logical_observables.items()
    }
    return parity_check_groups, list(annotations.detector_tags), logical_observables


def _record_indices_to_nodes(
    record_indices: frozenset[int],
    record_nodes: Mapping[int, int],
    *,
    zero_record_indices: frozenset[int],
) -> set[int]:
    missing_records = sorted(
        record_index
        for record_index in record_indices
        if record_index not in record_nodes and record_index not in zero_record_indices
    )
    if missing_records:
        msg = f"Cannot map Stim measurement record(s) to imported Pauli-measurement nodes: {missing_records}."
        raise ValueError(msg)
    return {record_nodes[record_index] for record_index in record_indices if record_index in record_nodes}


def _remap_flow(flow: Mapping[int, set[int]], node_map: Mapping[int, int]) -> dict[int, set[int]]:
    return {node_map[node]: {node_map[target] for target in targets} for node, targets in flow.items()}


def _remap_record_nodes(record_nodes: Mapping[int, int], node_map: Mapping[int, int]) -> dict[int, int]:
    return {record_index: node_map[node] for record_index, node in record_nodes.items()}


def _capture_feedback_targets(
    feedback_targets: Sequence[_FeedbackTarget],
    node_map: Mapping[int, int],
    graph: GraphState,
) -> tuple[_FeedbackTarget, ...]:
    # A feedback fragment has no internal edges, so right after composition the
    # target's neighbors are exactly those entangled before the feedback position.
    return tuple(
        _FeedbackTarget(
            record_index=feedback.record_index,
            node=node_map[feedback.node],
            gate=feedback.gate,
            past_neighbors=frozenset(graph.neighbors(node_map[feedback.node])),
        )
        for feedback in feedback_targets
    )
