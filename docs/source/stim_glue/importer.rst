Stim circuit import
===================

Install the optional Stim integration before importing this module:

.. code-block:: console

   uv add "graphqomb[stim]"

The circuit importer converts supported Stim circuits into GraphQOMB
measurement patterns. It accepts initial Pauli resets, Clifford unitary blocks,
and Pauli measurement blocks separated by ``TICK``. The supported Pauli
measurement instructions are ``M``/``MZ``, ``MX``, ``MY``, ``MXX``, ``MYY``,
``MZZ``, and ``MPP``.

``StimImportResult.record_to_node`` maps absolute source measurement-record
indices to graph measurement nodes, enabling external conditional-Clifford
feedforward to use source record identities after import. Records removed as
deterministic zero padding have no graph node and are omitted from the mapping.

Import before scheduling
------------------------

:func:`~graphqomb.stim_glue.importer.stim_circuit_to_ir`,
:func:`~graphqomb.stim_glue.importer.stim_text_to_ir`, and
:func:`~graphqomb.stim_glue.importer.stim_file_to_ir` return a frozen
:class:`~graphqomb.stim_glue.importer.StimImportIR` before constructing or
solving any scheduler. It contains the resource graph, a
:class:`~graphqomb.feedforward.Feedforward` with corrections and parity
annotations, and the same source mappings as ``StimImportResult``.

Use ``ir.make_scheduler()`` to construct an unsolved scheduler. Inspect
``ir.graph.coordinates`` and ``ir.record_to_node`` when choosing operation
times, then call ``manual_schedule`` or ``solve_schedule``. Lower with
``ir.to_pattern(scheduler)`` to obtain a ``StimImportResult``. Lowering delegates
schedule validation to ``qompile`` and checks that the scheduler uses the IR's graph.
The existing ``*_to_pattern`` entry points perform these steps using the
requested configuration or the default greedy ``MINIMIZE_TIME`` strategy.

.. code-block:: python

   from dataclasses import replace
   from graphlib import TopologicalSorter

   from graphqomb.feedforward import inverse_dag_from_dag
   from graphqomb.stim_glue import stim_text_to_ir

   ir = stim_text_to_ir("RX 0\nTICK\nMPP X0\nTICK\nMX 0")
   ir = replace(ir, feedforward=ir.feedforward.backpropagate(ir.graph))
   scheduler = ir.make_scheduler()
   # Prepare at 0, entangle serially, then follow measurement dependencies.
   edge_times = {edge: t for t, edge in enumerate(ir.graph.edges, start=1)}
   order = TopologicalSorter(inverse_dag_from_dag(scheduler.dag)).static_order()
   scheduler.manual_schedule(
       dict.fromkeys(scheduler.prepare_time, 0),
       {
           node: t
           for t, node in enumerate(order, start=len(edge_times) + 1)
           if node in scheduler.measure_time
       },
       edge_times,
   )
   result = ir.to_pattern(scheduler)

Use ``dataclasses.replace(ir, feedforward=...)`` to apply transformed feedforward
before scheduling and lowering; both methods use the resulting IR's feedforward.
Export with ``stim_compile(result.pattern, backpropagate=False)`` to serialize
those supports.

Graph construction
------------------

Every unitary block is normalized by :mod:`graphqomb.stim_glue.transpiler` to the four
Clifford ``J(angle)`` gates (``H = J(0)``, ``HS = J(pi/2)``, ``HZ = J(pi)``,
``HS_DAG = J(-pi/2)``, corresponding to X+/Y-/X-/Y+ measurements) plus ``CZ``
before graph conversion. This accepts all fixed one- and two-qubit Clifford
gates exposed by Stim as well as ``SPP`` and ``SPP_DAG``. Each basis gate
becomes one GraphQOMB ``J`` primitive.

Here, **circuit foliation** means constructing an MBQC pattern from the
operations of a Clifford circuit, including gates, resets, measurements, and
feedback. We distinguish this circuit construction from code foliation for
memory operations such as CSS-code memories. ``YFoliation`` selects the graph
construction for products containing Y factors.

For closed syndrome-extraction windows, first apply :doc:`round_rewriter`
and pass its ``result.circuit`` to this importer. Record references already
include any readout permutation; Pauli feedback follows the ordinary
``xflow``/``zflow`` import path.

Cancelling Hadamard pairs
-------------------------

Pass ``optimize_wire_teleportations=True`` to a Stim or Clifford+T import
function to cancel pairs of Hadamard teleportations
after graph composition. This can shorten a wire across a ``TICK`` or an
MPP boundary without merging the source blocks. The option defaults to
``False`` and works independently of ``merge_safe_ticks``.

For example, the last teleportation of an X check on the target cancels
the initial Hadamard of the following CNOT. The cross CZ then touches the
target node carrying that X check. Each wire pair loses two nodes and two
CZs.

.. code-block:: python

   from graphqomb.stim_glue import stim_text_to_ir

   text = """MPP X0*X1 Z0*Z1 X2*X3 Z2*Z3
   TICK
   CX 0 2 1 3
   TICK
   MPP X0*X1 Z0*Z1 X2*X3 Z2*Z3"""
   ir = stim_text_to_ir(text, optimize_wire_teleportations=True)
   assert len(ir.mpp_extractions) == 2
   assert ir.graph.number_of_nodes() == 28
   assert ir.graph.number_of_edges() == 34

On a wire ``u -> v -> w``, both ``u`` and ``v`` must implement
:math:`J(0)`, and ``v`` must have exactly two neighbors. The importer
keeps the coordinate of ``u`` and moves the remaining interactions and
readout of ``w`` there. It protects existing source records, feedback
locations, open ancilla paths and cat rings. It updates ``mpp_legs`` and
resolves terminal records and Z corrections on the shortened graph. Use the returned
node mappings and build a fresh schedule. The set of physical faults
can change, so noisy results require a new evaluation.

This optimization relies on the importer's wire construction and record
mappings. In a general graph, an X correction can represent feedback
instead of a wire step, so the same local graph structure alone does
not justify cancelling the measurements.

Initial reset instructions
--------------------------

Without an explicit reset, an input uses the ``Z+`` state (``|0>``), matching
Stim's default initialization. Both ``M 0`` and ``R 0; M 0`` therefore return
zero noiselessly. To prepare ``|+>``, specify ``RX`` before the qubit's first
quantum use. This default applies to Stim circuit import; GraphQOMB's general
input initialization default remains ``X+``.

Leading reset instructions determine the positive Pauli eigenstate used for an
input: ``R``/``RZ`` initializes ``Z+``, ``RX`` initializes ``X+``, and ``RY``
initializes ``Y+``. A reset is initial when its target qubit has not previously
participated in a unitary or measurement operation. Operations on other qubits
do not prevent a later initial reset. Repeated leading resets are accepted, and
the last reset on each qubit determines its initialization state.

Leading resets are normalized together with the Clifford gates in their
``TICK`` block. When the resulting state is a positive Pauli eigenstate, the
gates are absorbed into ``R``, ``RX``, or ``RY`` before graph construction.
For example, ``R`` followed by ``H`` becomes ``RX`` and does not add a gate
node or shift that input to an earlier ``z`` layer.

Stim canonicalizes the Z-axis aliases internally, so the importer accepts both
``M`` and ``MZ`` for Z measurement and both ``R`` and ``RZ`` for Z reset. Stim
export uses ``MZ`` for Z measurement and ``R`` for Z reset.

A mid-circuit reset starts a new wire on a fresh internal qubit index: the
reset and every later operation on that Stim qubit continue on the new wire,
which is initialized in the positive eigenstate of the reset axis at the
qubit's XY coordinates on the next ``z`` layer. The reset discards the
previous state, so the new wire carries no outcome conditioning; when several
resets act on the qubit before its next quantum use, the last reset determines
the axis. A replaced wire that was not consumed by a direct measurement
remains a pattern output, which is channel-equivalent to the trace-out reset
on every recorded measurement. Combined measurement-reset instructions
(``MR``/``MRZ``, ``MRX``, and ``MRY``) are imported as a direct measurement
whose continuation re-prepares the measured axis eigenstate unconditionally.

``StimImportResult.qubit_to_stim`` maps every fresh index back to the original
Stim qubit id. Because that mapping is many-to-one for a reset qubit,
``stim_to_final_qubit`` gives the index of its last lifetime; the earlier
indices are discarded history. Equivalence to the source circuit is equivalence
of the recorded measurements, not of the pattern's output channel: a replaced
live wire is a purification of Stim's trace-out reset, so a caller that reads
every pattern output must trace out the outputs that are not named by
``stim_to_final_qubit``.

Internally each reset lifetime also receives its own Stim qubit id, and the
``StimMppExtraction`` metadata of an MPP block (``supports``,
``stim_to_column``, and ``column_to_stim``) reports the lifetime that each
product measured. A qubit measured before and after a reset therefore occupies
a different column in each block, and the same physical qubit may carry
different ids across blocks. ``StimImportResult.wire_to_stim`` maps every such
id back to the original circuit id; it is the identity for qubits that are
never reset mid-circuit.

Within one optimization block, single-qubit Cliffords preceding a terminal
measurement are absorbed into its signed Pauli basis when its post-state is
not reused. For example, ``H 0; M 0`` becomes ``MX 0``, and
``S 0; MX 0`` becomes ``MY !0``. These readouts need no extra gate node.
``TICK`` barriers and measurements whose qubits are reused limit this folding;
the latter must preserve the post-measurement state.

Single-qubit measurements assign an ``AxisMeasBasis`` directly to the measured
data-lane endpoint without replacing that node or its coordinate. They do not
create an ``MPP`` extraction or an ancillary parity measurement node. Inverted
single-qubit measurement targets select the minus sign of that node's basis. A
direct single-qubit measurement ends that wire: a later quantum operation on
the same qubit continues on a fresh internal qubit index initialized in the
positive eigenstate of the measurement axis and conditioned on the outcome
through the correction flows. Reuse after an inverted plain target (``M !q``)
is rejected because negative-eigenstate initialization cannot be represented,
while an inverted measure-reset target may be reused because the reset
discards the outcome.

The first two components of ``QUBIT_COORDS`` are used as the fixed spatial
``(x, y)`` position of each data lane. The importer supplies the temporal ``z``
component. Wires split from a mid-circuit reset inherit the original qubit's
``(x, y)``. Fully coordinated and fully uncoordinated circuits both import
silently; when only some wires carry ``QUBIT_COORDS`` the importer emits a
`UserWarning`, because a mixture usually means coordinate metadata was lost
upstream — for example reset lifetimes split onto fresh qubit ids by another
tool, which cannot be mapped back to an original qubit. Every unitary ``TICK``
block is transpiled before placement. Its
input layer starts at the preceding block's output ``z``, and all of its output
nodes share the maximum transpiled depth of the block. A shorter data-wire
chain is spread across that same interval. A live qubit with no operation in
the block remains a single input/output node and is relocated directly to the
common output layer; this adds no graph node or edge and does not change the
circuit semantics.

Terminal single-qubit readouts and classical Pauli feedback introduce no new
graph layers on continuing wires. Only measurements followed by quantum reuse
need a continuation node on a new layer. Resource Z coordinates describe graph
placement; execution times are stored independently in the pattern schedule.

Two-qubit measurements are parity measurements and are lowered to equivalent
unsigned ``MPP`` products. Inverted targets in ``MXX``, ``MYY``, and ``MZZ``
are rejected by the importer and retained unchanged by ``rewrite_syndrome_rounds``.
Express these measurements as signed ``MPP`` products before import; for example,
replace ``MXX !0 1`` with ``MPP !X0*X1``. Signed ``MPP`` is supported: its
product sign changes the ancilla measurement basis. The Type-I Y construction also contributes its
own phase correction. Extraction ``supports`` and check matrices describe
unsigned support; the pattern retains the measurement sign.

Classical Pauli feedback
------------------------

Stim measurement-record controls are imported as explicit Pauli-frame
corrections. ``CX rec[-k] q``/``CNOT rec[-k] q`` adds ``q`` to the
controlling measurement node's X-correction flow, ``CZ rec[-k] q`` adds it to
the Z-correction flow, and ``CY rec[-k] q`` adds it to both. The equivalent
reverse-target spellings ``XCZ q rec[-k]`` and ``YCZ q rec[-k]`` are also
supported, as is the symmetric ``CZ q rec[-k]`` form. Batched target pairs in
one Stim instruction are supported, including instructions mixing quantum and
feedback pairs. The importer splits those pairs in source order; this also
handles Stim's automatic fusion of adjacent instructions.

A feedback instruction is a graph-fragment boundary, so its correction targets
the data-lane node at that exact circuit position. Repeating the same
record-controlled Pauli correction cancels by parity. A feedback record must
refer to an earlier imported measurement; records idealized to zero produce no
correction.

Frame corrections are applied at their target's measurement, after every graph
edge on the target exists. An X or Y feedback therefore also XORs Z
corrections onto the neighbors the target becomes entangled with after the
feedback position, which is what pushing the deferred X through those later CZ
edges leaves behind. Neighbors entangled before the feedback position receive
no compensation, and Z feedback commutes with CZ so it needs none.

A feedback record may come from an ``MPP`` ancilla or from a direct
single-qubit measurement. Direct measurements are imported as measured output
nodes, which are scheduled like ordinary measurements, so the controlling
readout is always measured before any node that depends on its correction.

All ``MPP`` instructions within each feedback-free portion of one ``TICK``
block are represented by one combined extraction and are validated to commute.
Anticommuting products in the same portion are rejected. Within a combined
block, local stabilizer interactions are ordered ``Z -> Y -> X`` on each
shared data qubit. If an odd number of shared-data-qubit pairs reverse the
order of the same two stabilizers, the graph-state builder adds the required CZ
edge between their ancillas. This rule is applied automatically for both Type
I and Type II circuit foliation.

The graph-generated X-correction flow follows the data wires and, for an
ancilla path or cat ring, the wire through its ancillas and connectors.
The final product node has no wire successor. After composing all graph
fragments, the importer first derives the Z-correction flow from the odd
neighborhood of this graph-generated X flow. It then XORs Stim's explicit
classical X/Y/Z feedback into the two correction maps, including the
deferred-X compensation described above; a feedback entry never adopts the
full odd-neighbor rule, only the neighbors entangled after its position.
The importer simplifies redundant Pauli corrections from the internal
ancilla wire before scheduling. Non-commuting measurements
must be separated by ``TICK`` in the source circuit. Each unit has a distinct
unmeasured output layer, which is composed with the next unitary or measurement
fragment by qubit index. Pass
``y_foliation=YFoliation.TYPE_II`` to any of the three import entry points to use
the three-layer Y-measurement construction; Type I is the default.

An MPP block starts at the preceding gate or MPP output layer and ends two
``z`` units later. Live lanes not used by that MPP block are relocated to the
same output layer without adding nodes. Consequently, a composed output and
the next active fragment input have the same ``z`` coordinate, and imported
patterns do not mix 2D spatial coordinates with 3D spacetime coordinates.

The flattened ideal circuit is normalized before measurement-record analysis.
The original qubit inventory is retained even when a unitary block optimizes
to the identity. Records from single-qubit measurements, pair measurements,
``MPP``, and ideal-zero ``MPAD`` replacements share one absolute index space.
``DETECTOR`` and ``OBSERVABLE_INCLUDE`` targets are resolved against that
whole-circuit index space, and each ``StimMppExtraction`` retains the
corresponding absolute record sets even when an annotation also references
records outside that MPP unit.

Cat-state ancillas
------------------

By default an ``MPP`` product is measured through one ancilla node joined to
every data leg of the product. An X fault on that node between two of its CZ
gates acts as Z on each data wire coupled later, so one fault can reach
several data wires.

Pass ``mpp_ancilla="cat"`` to any import entry point, including the
Clifford+T ones, to measure each product with at least three data legs
through a ring. Leg :math:`d_i` is joined to its own cat node :math:`a_i`.
Connector :math:`c_i` joins :math:`a_i` to :math:`a_{i+1}`, and the last
connector closes the ring. Legs are graph edges, so a Y factor has two legs
under Type I foliation. A product with fewer legs keeps its single ancilla.
The legs follow the order of the product's targets, so the cat nodes of
neighboring targets are neighbors on the ring.

An instruction tag selects the ancilla for the products of one instruction
and overrides ``mpp_ancilla``:

.. code-block:: text

   MPP[ancilla=cat] X0*X1*X2*X3*X4*X5
   MPP[ancilla=single] Z0*Z1*Z2*Z3
   MPP X0*X1*X2*X3

The first instruction uses a ring, the second a single ancilla, and the third
follows ``mpp_ancilla``. The ``gq1.path`` tag described below selects an open
path. Unrecognized tags leave the default unchanged. An unknown
``ancilla=`` value also raises a warning.

The original ancilla becomes the last cat node. Its measurement basis, its
edges to other ancillas, and its entry in ``record_to_node`` are unchanged,
and its corrected record is still the outcome of the product. The added cat
nodes and the connectors are measured in X.

When the circuit has qubit coordinates, every cat node, the original ancilla
included, lies halfway between the coordinate of the single ancilla and its
data node. Connector :math:`c_i` lies a third of the way from :math:`a_i` to
the next cat node. The example
``examples/ftqc/color_code_cat_ancilla.py`` draws one layer of an imported
graph with these coordinates.

``ir.mpp_cat_rings`` maps the measurement record of each product measured
through a ring to a :class:`~graphqomb.stim_glue.importer.MppCatRing`. Its
``cat_nodes`` are :math:`a_1, \dots, a_w` and its ``connectors`` are
:math:`c_1, \dots, c_w`. ``flag_node`` is the closing connector :math:`c_w`,
and ``edges`` lists the ring edges. A product measured through a single
ancilla has no entry.

The parity of the connector outcomes is fixed. The importer appends it to the
parity checks with the tag
:data:`~graphqomb.stim_glue.importer.CAT_FLAG_TAG`, after the source
detectors, which keep their indices. One fault on the ring then flips this
flag check or reaches at most one data wire, in any CZ order. Select the flag
checks of a compiled circuit by their tag to decode or post-select them
separately from the checks of the code:

.. code-block:: python

   import stim

   from graphqomb.stim_glue import (
       CAT_FLAG_TAG,
       flag_postselection_mask,
       stim_compile,
       stim_text_to_pattern,
   )

   result = stim_text_to_pattern("MPP Z0*Z1*Z2*Z3", mpp_ancilla="cat")
   circuit = stim.Circuit(stim_compile(result.pattern))
   mask = flag_postselection_mask(circuit, CAT_FLAG_TAG)

A flag check detects one fault per ring; two faults on the same ring can
cancel in it. The fault distance of a compiled circuit also depends on the
order of its CZ gates, which the schedule decides.
:doc:`/gallery/ftqc/color_code_cat_ancilla` computes the fault distance of a
color-code memory experiment for both ancilla kinds and several CZ orders.

Several ancillas for one product
--------------------------------

Use an open path to divide the factors of one product among several
ancillas. In this example the first ancilla touches data qubits 0, 1, 2
in order and the second touches 3, 4, 5 in order.

.. code-block:: python

   from graphqomb.stim_glue import stim_text_to_pattern

   result = stim_text_to_pattern(
       "MPP[gq1.path|6=0,2,4|7=1,3,5] Z0*Z3*Z1*Z4*Z2*Z5",
       order_mpp_legs=True,
   )
   path = result.mpp_ancilla_paths[0]
   assert path.labels == (6, 7)
   assert path.leg_indices == ((0, 2, 4), (1, 3, 5))
   assert path.ancilla_nodes[-1] == result.record_to_node[0]

Each group gives a product-local integer label and a list of **zero-based
factor positions**. For example, position 2 selects ``Z1`` here. The groups
are in path order. Labels must be distinct nonnegative integers, each list
must be nonempty and the lists must cover every factor exactly once. A
Type I Y factor assigns both legs to the same ancilla, Z then X.

The tag overrides ``mpp_ancilla``. Each product in the instruction gets its
own copy of the path, even when labels coincide. Use separate instructions
for different layouts. The labels can match the original probe numbers
without allocating those Stim qubits. The importer records the mapping in
:class:`~graphqomb.stim_glue.importer.MppAncillaPath` on the IR and result.

For :math:`k` groups, the graph has :math:`k` ancillas with data legs and
:math:`k-1` X-measured connectors between consecutive ancillas. The last
ancilla keeps the product's measurement basis, edges to other products
and corrected record. All the other ancillas are measured in X. The path
has no closing connector or flag check. A fault can reach several data
wires. Use the full cat ring when its flag is required.

With qubit coordinates and more than one group, the importer places each
ancilla halfway from the original product node to the data node of the
group's first leg. Each connector lies a third of the way from one
ancilla to the next.

Entanglement order
------------------

A fault spreads only through the CZ gates applied after it, so the order in
which the edges of an ancilla node are entangled decides which data wires one
fault reaches. The import builds the graph and leaves this order to the
schedule. The IR lists the edges that measure each product:

- ``ir.mpp_legs`` maps the measurement record of each product to its legs, as
  ``(ancilla node, data node)`` edges in the order of the product's targets.
  A Y factor under Type I foliation contributes its Z leg and then its X leg.
- ``ir.mpp_cat_rings`` gives the cat nodes, the connectors, and the ring edges
  of each product measured through a ring.
- ``ir.mpp_ancilla_paths`` gives the ancilla nodes, their labels, connectors
  and ordered indices into ``ir.mpp_legs[record]`` for each tagged path.

The edges of one time slice are in no particular order, so two edges are
ordered only when they are in different time slices. The default schedule
entangles an edge as soon as both of its nodes are prepared, which usually
puts all legs of a single ancilla in one time slice.

Pass ``order_mpp_legs=True`` to a Stim or Clifford+T ``*_to_pattern`` function
or to ``ir.make_scheduler()`` to order the legs of each ancilla in strictly
increasing time slices. A single ancilla follows the MPP targets and a
path follows the positions listed for each label. Each full cat node has
only one leg. This option adds no constraints between ancillas, on connector
edges or on the order in which different checks touch a data wire. It
does not reproduce absolute Stim ``TICK`` times.

:meth:`~graphqomb.scheduler.core.Scheduler.order_entanglement` gives the
scheduler an order to follow. It takes chains of edges, and the edges of each
chain are entangled in strictly increasing time slices.
``Scheduler.solve_schedule`` then chooses the preparation, entanglement, and
measurement times together, from this order and the measurement dependencies
of the feedforward:

.. code-block:: python

   from graphqomb.stim_glue import stim_text_to_ir

   ir = stim_text_to_ir("MPP Z0*Z1*Z2*Z3")
   scheduler = ir.make_scheduler()
   # One chain per product: its legs in the order of the MPP targets.
   scheduler.order_entanglement(ir.mpp_legs.values())
   scheduler.solve_schedule()
   result = ir.to_pattern(scheduler)

With this chain, a fault on the single ancilla between its second and third
CZ gate leaves an error on the data wires of the last two targets. Any other
order is a chain of the same legs:

.. code-block:: python

   scheduler = ir.make_scheduler()
   legs = ir.mpp_legs[0]
   scheduler.order_entanglement([[legs[3], legs[1], legs[0], legs[2]]])
   scheduler.solve_schedule()
   result = ir.to_pattern(scheduler)

The order that keeps the distance of a code depends on the code and on the
ancilla kind, so the import does not choose one.

A chain may hold any edges of the graph. This one entangles each cat node
with its two connectors before its data wire:

.. code-block:: python

   ir = stim_text_to_ir("MPP Z0*Z1*Z2*Z3", mpp_ancilla="cat")
   scheduler = ir.make_scheduler()
   ring = ir.mpp_cat_rings[0]
   chains = []
   for position, leg in enumerate(ir.mpp_legs[0]):
       cat_node = ring.cat_nodes[position]
       ring_edges = [
           (ring.connectors[position - 1], cat_node),
           (cat_node, ring.connectors[position]),
       ]
       chains.append([*ring_edges, leg])
   scheduler.order_entanglement(chains)
   scheduler.solve_schedule()
   result = ir.to_pattern(scheduler)

Chains may share edges, and together they are a partial order of the edges.
The scheduler keeps it in ``Scheduler.entangle_dag``, which maps each edge to
the edges entangled in a later time slice, next to the measurement
dependencies in ``Scheduler.dag``. Every solve follows both, with any
``ScheduleConfig``. Without a limit on the live qubits, a schedule exists for
every order of the edges and every order of the measurements, because a node
can be prepared as early as an edge needs it.

Ordering edges costs time slices where the default schedule entangles the
ordered edges together: the four legs of the single ancilla above take four
time slices instead of one. The other live nodes wait during the added
slices, which a noise model with idle noise counts.

Chains do not change the order of measurements. The feedforward of a ring
is the wire flow :math:`a_i \to c_i \to a_{i+1}`. The import removes its X
corrections on X-measured ring nodes with ``pauli_simplification``: they
change no outcome, and counted as dependencies they would order the
measurements of some products in a cycle, for example those of ``X0*Z1*Z2``
and ``X1*Z0*Z3``. What remains orders the cat nodes as :math:`a_1, \dots,
a_w`, and each connector :math:`c_i` before :math:`c_{i+1}` and before the
data node of leg :math:`i+1`. The measurements of a ring therefore take at
least :math:`w` time slices, and the cat nodes need not be live at the same
time. For a circuit of Pauli measurements,
``ir.feedforward.backpropagate(ir.graph)`` removes these dependencies; see
`Import before scheduling`_. The solved schedule then entangles every edge in
one time slice, in no particular order, unless chains are given.

``Scheduler.manual_schedule`` sets a whole schedule by hand instead. Its
``entangle_time`` argument replaces all entanglement times: an edge that it
does not list is entangled as soon as both of its nodes are prepared and the
edges ordered before it are entangled. ``StimImportIR.to_pattern`` rejects a
schedule whose entanglement times do not follow the order.

By default ``order_mpp_legs=False``. The result keeps the IR's
``mpp_legs``, ``mpp_ancilla_paths`` and ``mpp_cat_rings`` under either setting.

Noise policy
------------

Circuit-level Stim noise is intentionally not imported. GraphQOMB applies
noise to the compiled MBQC pattern through its own noise-model API, where
preparation, entanglement, measurement, and idle events differ from the source
circuit operations.

Pure noise instructions are omitted during import. Error probabilities attached
to Pauli measurements are also omitted while retaining the ideal measurement.
Heralded noise records are retained as ideal zero-valued record positions so
that later ``DETECTOR`` and ``OBSERVABLE_INCLUDE`` references remain aligned.

.. code-block:: python

   from graphqomb.qeccode import YFoliation
   from graphqomb.stim_glue.importer import stim_text_to_pattern

   result = stim_text_to_pattern(
       """
       RY 0
       R 1 2
       MX 0
       MYY 1 2
       DETECTOR rec[-2] rec[-1]
       """,
       y_foliation=YFoliation.TYPE_II,
   )
   pattern = result.pattern

API reference
-------------

.. automodule:: graphqomb.stim_glue.importer
   :members:
   :show-inheritance:
