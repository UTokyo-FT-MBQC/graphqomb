r"""Color-Code Memory with Cat-State Ancillas
=========================================

Run the example from the repository root:

.. code-block:: sh

    uv run --extra stim python -m examples.ftqc.color_code_cat_ancilla

The Stim importer measures an ``MPP`` product through one ancilla node joined
to every data wire of the product. An X fault on that node between two of its
CZ gates acts as Z on every data wire coupled later. Such a hook error turns
one fault into an error on up to half of a plaquette, and the fault distance
of the compiled circuit falls below the code distance.

``mpp_ancilla="cat"`` measures each product with at least three legs through
a cat state, with one ancilla node per leg. The tag ``MPP[ancilla=cat]``
selects the same for the products of one instruction. This example writes a memory
experiment of the triangular color code with plaquette ``MPP`` products,
compiles it with both ancilla kinds, and computes the fault distance of the
exported noisy Stim circuits for distances 3 and 5.

Cat ring
--------

For a product with legs :math:`d_1, \dots, d_w` the importer builds a ring of
cat nodes :math:`a_i` and connectors :math:`c_i`, all measured in X. For
:math:`w = 4`:

.. code-block:: text

    d1        d2        d3        d4
    |         |         |         |
    a1 - c1 - a2 - c2 - a3 - c3 - a4
    |                             |
    +------------- c4 ------------+

In the graph state, measuring the connectors projects the cat nodes onto a
cat state. The parity of the cat outcomes is the outcome of the product. The
parity of the connector outcomes is fixed, and the importer adds it as a
parity check tagged ``CAT_FLAG_TAG``. One fault on the ring flips this flag
or reaches at most one data wire, in any CZ order. The legs follow the order
of the ``MPP`` targets, so the cat nodes of neighboring targets are neighbors
on the ring.

A schedule need not keep all cat nodes live at once. The feedforward of the
import is the wire flow :math:`a_i \to c_i \to a_{i+1}` along the ring,
without its X corrections on X-measured nodes, which change no outcome. It
orders the cat nodes as :math:`a_1, \dots, a_w`, and each connector
:math:`c_i` before :math:`c_{i+1}` and before the data node of leg
:math:`i+1`, so the measurements of one ring take at least :math:`w` time
slices. The time slices printed below show this cost.

Imported graph
--------------

The figures below draw one layer of the imported graph for both ancilla
kinds: the X products of the first round. Every node is drawn at its
coordinate in ``ir.graph``, and the edges along the data wires to the
neighboring layers are left out. ``ir.mpp_legs`` and ``ir.mpp_cat_rings``
name the legs and the ring nodes by node index, which is what a schedule
refers to.

CZ order
--------

A fault spreads only through the CZ gates applied after it, so a fault
distance belongs to a CZ order and not to the graph alone. The ``E`` commands
of a pattern fix that order. The import builds the graph, and the schedule
chooses the order. ``ir.mpp_legs`` lists the legs of each product and
``ir.mpp_cat_rings`` the nodes of each ring.
``Scheduler.order_entanglement`` takes chains of edges that are to be
entangled in the given order, and ``Scheduler.solve_schedule`` then chooses
the preparation, entanglement, and measurement times together. The example
compiles each experiment in these orders:

- ``scheduler``: the default schedule, which leaves the edges of one time
  slice in no particular order.
- ``targets``, single ancillas only: the legs of each product chained in the
  order of the ``MPP`` targets. The plaquettes list their qubits in cyclic
  order.
- ``ring first`` and ``legs first``, cat ancillas only: the three edges of
  each cat node chained, its two ring edges before or after its leg.

Two edges are ordered only when they are in different time slices, so a
chain of edges that the default schedule entangles in one slice lengthens
the schedule.

The single-ancilla values below belong to the orders tried here. Gate
schedules chosen per plaquette color avoid the harmful hook errors in the
bulk of the code, though not at its boundary; see
`Kishony and Fowler <https://arxiv.org/abs/2603.28852>`_. This example does
not tune the order.

Fault distance
--------------

The fault distance is the smallest number of error mechanisms of the detector
error model that flip the logical observable without a detection event. Flag
checks count as detectors. ``fault_distance_bounds`` examines every set of at
most four mechanisms, so it finds a distance up to four with certainty and
otherwise proves that the distance is at least five. Stim's
``search_for_undetectable_logical_errors`` then gives an upper bound. A
MaxSAT solver applied to ``stim.Circuit.shortest_error_sat_problem`` is an
independent check.

The noise is depolarization after each preparation and CZ, and a flip of each
measurement. Idle noise is not included.

Result
------

With single ancillas the fault distance is 2 and 3. With cat ancillas it is
3 and 5, the code distance, in every CZ order tried. Without the flag checks
the cat circuits are back at 2 and 3.

The cat circuits take up to twice as many time slices as the single-ancilla
ones in the default schedule. Ordering edges adds time slices. With single
ancillas the target order adds one slice per leg of the largest plaquette
after the first: 3 at distance 3 and 5 at distance 5. With cat ancillas the
chained edges of the cat nodes add one or two. The noise here has no idle
term, so this cost does not enter the fault distance.

A flag check detects one fault per ring. Two faults on the same ring can
cancel in its flag and leave an error on several legs of that plaquette. At
distance 5 the search finds no logical error of four mechanisms, so one flag
check per ring is enough for this code. The example does not cover larger
distances or a decoder that uses the flags.
"""

# %%
from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt

from graphqomb.stim_glue import CAT_FLAG_TAG, flag_detector_indices, stim_circuit_to_ir, stim_circuit_to_pattern

if TYPE_CHECKING or __package__:
    from ._support.color_code import cat_node_chains, memory_circuit, noisy_circuit, triangular_color_code
    from ._support.color_code_layout import plot_product_layer
    from ._support.fault_distance import drop_detectors, fault_distance_bounds
else:
    from _support.color_code import (  # ruff:ignore[import-private-name]
        cat_node_chains,
        memory_circuit,
        noisy_circuit,
        triangular_color_code,
    )
    from _support.color_code_layout import plot_product_layer  # ruff:ignore[import-private-name]
    from _support.fault_distance import drop_detectors, fault_distance_bounds  # ruff:ignore[import-private-name]

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import stim

    from graphqomb.pattern import Pattern
    from graphqomb.stim_glue import StimImportIR

DISTANCES = (3, 5)
KINDS: tuple[Literal["single", "cat"], ...] = ("single", "cat")
ROUNDS = 3

# %%
# Every plaquette of the triangular color code is an X check and a Z check.
codes = {distance: triangular_color_code(distance) for distance in DISTANCES}
for distance, code in codes.items():
    weights = [len(plaquette) for plaquette in code.plaquettes]
    print(
        f"d={distance}: {len(code.coordinates)} qubits, {weights.count(4)} plaquettes of weight 4, "
        f"{weights.count(6)} of weight 6, logical weight {len(code.logical)}"
    )

# %%
# The experiment is written once. The cat import adds a ring and one flag check per product.
sources = {distance: memory_circuit(code, ROUNDS) for distance, code in codes.items()}
print(str(sources[3]).split("TICK")[1].strip().splitlines()[0])
for distance, source in sources.items():
    for kind in KINDS:
        ir = stim_circuit_to_ir(source, mpp_ancilla=kind)
        tags = ir.feedforward.parity_check_tags
        print(
            f"d={distance} {kind:6s}: {len(ir.graph.nodes):4d} nodes, {len(ir.graph.edges):4d} CZ gates, "
            f"{len(tags) - tags.count(CAT_FLAG_TAG)} code checks, {tags.count(CAT_FLAG_TAG)} flag checks"
        )

# %%
# The layer of the imported graph that holds the X products of the first round, for both ancilla kinds.
# The labels at distance 3 are graph node indices.
for distance, node_labels in ((3, True), (5, False)):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), layout="constrained")
    fig.suptitle(f"Distance {distance}: one layer of the imported graph")
    for ax, kind in zip(axes, KINDS, strict=True):
        plot_product_layer(ax, stim_circuit_to_ir(sources[distance], mpp_ancilla=kind), 0, node_labels=node_labels)
        ax.set_title(f'mpp_ancilla="{kind}"', fontsize=10)
plt.show()

# %%
# The IR names these nodes: the legs of the first product in the order of its targets, and its ring.
ir = stim_circuit_to_ir(sources[3], mpp_ancilla="cat")
print("legs of record 0:", ir.mpp_legs[0])
print("ring of record 0:", ir.mpp_cat_rings[0])


# %%
# Give the scheduler chains of edges to entangle in order, solve the schedule, and lower the graph to a pattern.
def ordered(ir: "StimImportIR", chains: "Iterable[Sequence[tuple[int, int]]]") -> "Pattern":
    scheduler = ir.make_scheduler()
    scheduler.order_entanglement(chains)
    scheduler.solve_schedule()
    return ir.to_pattern(scheduler).pattern


# %%
# Compile one experiment in several CZ orders.
def noisy_circuits(source: "stim.Circuit", kind: Literal["single", "cat"]) -> dict[str, "stim.Circuit"]:
    ir = stim_circuit_to_ir(source, mpp_ancilla=kind)
    patterns = {"scheduler": stim_circuit_to_pattern(source, mpp_ancilla=kind).pattern}
    if kind == "single":
        patterns["targets"] = ordered(ir, ir.mpp_legs.values())
    else:
        patterns["ring first"] = ordered(ir, cat_node_chains(ir, legs_first=False))
        patterns["legs first"] = ordered(ir, cat_node_chains(ir, legs_first=True))
    return {name: noisy_circuit(pattern) for name, pattern in patterns.items()}


def describe(bounds: tuple[int, int | None]) -> str:
    lower, upper = bounds
    if upper is None:
        return f">={lower}"
    return str(lower) if lower == upper else f"{lower}..{upper}"


def row(label: str, values: dict[str, str]) -> str:
    return f"  {label:20s}" + " | ".join(f"{name} {value}" for name, value in values.items())


# %%
# Time slices and fault distance per ancilla kind and CZ order. The flags of a compiled circuit are selected
# by their tag.
for distance, source in sources.items():
    single = noisy_circuits(source, "single")
    cat = noisy_circuits(source, "cat")
    flags = flag_detector_indices(cat["scheduler"], CAT_FLAG_TAG)
    print(
        f"d={distance}: {len(flags)} of {cat['scheduler'].num_detectors} detectors of the cat circuit are flag checks"
    )
    print(" time slices")
    for label, circuits in (("single", single), ("cat", cat)):
        print(row(label, {name: str(circuit.num_ticks) for name, circuit in circuits.items()}))
    print(" fault distance")
    rows = {
        "single": single,
        "cat, flags ignored": {name: drop_detectors(circuit, CAT_FLAG_TAG) for name, circuit in cat.items()},
        "cat": cat,
    }
    for label, circuits in rows.items():
        print(row(label, {name: describe(fault_distance_bounds(circuit)) for name, circuit in circuits.items()}))

# %%
