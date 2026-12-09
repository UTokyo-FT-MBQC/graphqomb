"""Drawing of one layer of an imported graph with the ancillas of its Pauli products."""

from __future__ import annotations

from typing import TYPE_CHECKING

from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from graphqomb.stim_glue import StimImportIR

_INK = "#222222"
# Marker and fill of each node role, in legend order.
_NODE_STYLES = {
    "data node": ("o", "#FFFFFF"),
    "ancilla node": ("s", "#56B4E9"),
    "cat node": ("s", "#56B4E9"),
    "connector": ("o", "#D9D9D9"),
    "flag connector": ("D", "#D55E00"),
}
# Color and width of each edge role, in legend order.
_EDGE_STYLES = {
    "leg": ("#0072B2", 2.0),
    "ring edge": ("#777777", 1.1),
    "other edge": ("#BBBBBB", 1.1),
}
_OUTLINE_WIDTH = 0.8
_RECORD_OUTLINE_WIDTH = 2.4


def plot_product_layer(ax: Axes, ir: StimImportIR, record: int, *, node_labels: bool = True) -> None:
    """Draw the layer of an imported graph that holds the product of a measurement record.

    The layer is every graph node with the Z coordinate of the record node of
    that product, with the graph edges between two such nodes. Each node is
    drawn at its own XY coordinate, and edges to other layers are left out.
    The roles come from ``ir.mpp_legs`` and ``ir.mpp_cat_rings``; a node of
    the layer without a role there is drawn as a data node. The record node
    of each product has a thick outline. With node_labels, each node shows its
    graph node index.
    """
    coordinates = ir.graph.coordinates
    layer = coordinates[ir.record_to_node[record]][2]
    positions = {
        node: (coordinate[0], coordinate[1]) for node, coordinate in coordinates.items() if coordinate[2] == layer
    }
    node_roles = _node_roles(ir)
    edge_roles = _edge_roles(ir)
    marker_size = 190 if node_labels else 45
    handles: list[Line2D] = []

    edges_by_role: dict[str, list[tuple[tuple[float, float], tuple[float, float]]]] = {}
    for first, second in ir.graph.edges:
        if first in positions and second in positions:
            role = edge_roles.get(frozenset((first, second)), "other edge")
            edges_by_role.setdefault(role, []).append((positions[first], positions[second]))
    for role, (color, width) in _EDGE_STYLES.items():
        if role in edges_by_role:
            ax.add_collection(LineCollection(edges_by_role[role], colors=color, linewidths=width, label=role, zorder=1))
            handles.append(Line2D([], [], color=color, linewidth=width, label=role))

    nodes_by_role: dict[str, list[int]] = {}
    for node in sorted(positions):
        nodes_by_role.setdefault(node_roles.get(node, "data node"), []).append(node)
    for role, (marker, fill) in _NODE_STYLES.items():
        nodes = nodes_by_role.get(role, [])
        if nodes:
            ax.scatter(
                [positions[node][0] for node in nodes],
                [positions[node][1] for node in nodes],
                s=marker_size,
                marker=marker,
                facecolor=fill,
                edgecolor=_INK,
                linewidths=_OUTLINE_WIDTH,
                label=role,
                zorder=2,
            )
            handles.append(_marker_handle(role, marker, fill, _OUTLINE_WIDTH))
    record_nodes = sorted({ir.record_to_node[product] for product in ir.mpp_legs} & positions.keys())
    ax.scatter(
        [positions[node][0] for node in record_nodes],
        [positions[node][1] for node in record_nodes],
        s=marker_size,
        marker="s",
        facecolor="none",
        edgecolor=_INK,
        linewidths=_RECORD_OUTLINE_WIDTH,
        label="record node",
        zorder=2,
    )
    handles.append(_marker_handle("record node", "s", "none", _RECORD_OUTLINE_WIDTH))
    if node_labels:
        for node, (x, y) in positions.items():
            ax.text(x, y, str(node), ha="center", va="center", fontsize=6, color=_INK, zorder=3)

    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8)
    ax.set_aspect("equal")
    ax.margins(0.06)
    ax.axis("off")


def _marker_handle(label: str, marker: str, fill: str, outline_width: float) -> Line2D:
    """Legend entry of a node marker, at one size for every figure.

    Returns
    -------
    `matplotlib.lines.Line2D`
        Marker without a line.
    """
    return Line2D(
        [],
        [],
        linestyle="none",
        marker=marker,
        markersize=7,
        markerfacecolor=fill,
        markeredgecolor=_INK,
        markeredgewidth=outline_width,
        label=label,
    )


def _node_roles(ir: StimImportIR) -> dict[int, str]:
    r"""Name the role of each ancilla node of the Pauli products.

    Returns
    -------
    `dict`\[`int`, `str`\]
        Graph node to its key in the node styles.
    """
    roles: dict[int, str] = {}
    for legs in ir.mpp_legs.values():
        roles.update(dict.fromkeys((ancilla for ancilla, _ in legs), "ancilla node"))
    for ring in ir.mpp_cat_rings.values():
        roles.update(dict.fromkeys(ring.cat_nodes, "cat node"))
        roles.update(dict.fromkeys(ring.connectors, "connector"))
        roles[ring.flag_node] = "flag connector"
    return roles


def _edge_roles(ir: StimImportIR) -> dict[frozenset[int], str]:
    r"""Name the role of each leg and ring edge of the Pauli products.

    Returns
    -------
    `dict`\[`frozenset`\[`int`\], `str`\]
        Graph edge to its key in the edge styles.
    """
    roles: dict[frozenset[int], str] = {}
    for ring in ir.mpp_cat_rings.values():
        roles.update(dict.fromkeys(map(frozenset, ring.edges), "ring edge"))
    for legs in ir.mpp_legs.values():
        roles.update(dict.fromkeys(map(frozenset, legs), "leg"))
    return roles
