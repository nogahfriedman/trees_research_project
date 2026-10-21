"""
links_visualization.py — vertex links of a 2-dimensional hypertree.

Backward compatible with the original `visualize_links(faces, num_vertices, ...)`,
plus:
  * accepts a library entry directly:   visualize_links(lib.best(10))
  * layout="structure" places each link's vertices along its components, so a
    cycle in the link is drawn as a polygon and a path as an arc
  * node color = degree of the edge {v,u} in X (how many triangles contain it);
    darker = more triangles.  In lk(v) this is exactly u's degree.
  * each panel's title names the link's shape (e.g. "C5", "C3+P4")
  * plot_overview(entry): edge-degree matrix + path-length and face-usage histograms

Command line:
    python links_visualization.py 10            # best n=10 entry from hypertree_library.json
    python links_visualization.py d2_n10_001    # a specific entry id
"""

import math

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# Ordinal blue ramp (light -> dark) for edge degree 1, 2, 3, 4+; grey for 0.
DEGREE_COLORS = {0: "#c8c8c4", 1: "#86b6ef", 2: "#3987e5", 3: "#1c5cab", 4: "#0d366b"}
CENTER_COLOR, CENTER_EDGE = "#e74c3c", "#c0392b"
INK, MUTED = "#2c3e50", "#95a5a6"


def _degree_color(k):
    return DEGREE_COLORS[min(k, 4)]


def _unpack(faces_or_entry, num_vertices):
    """Allow either (faces, n) or a library entry dict."""
    if isinstance(faces_or_entry, dict):
        e = faces_or_entry
        return [tuple(f) for f in e["faces"]], e["n"], e
    return [tuple(f) for f in faces_or_entry], num_vertices, None


def _link(faces, n, v):
    G = nx.Graph()
    G.add_nodes_from(u for u in range(n) if u != v)
    for f in faces:
        if v in f:
            u, w = [x for x in f if x != v]
            G.add_edge(u, w)
    return G


def _structure_order(G):
    """Order vertices component by component, walking along each one."""
    order = []
    comps = sorted(nx.connected_components(G), key=lambda c: (-len(c), min(c)))
    for comp in comps:
        H = G.subgraph(comp)
        ends = [u for u in H if H.degree(u) == 1]
        start = min(ends) if ends else min(comp)
        order.extend(nx.dfs_preorder_nodes(H, start))
        order.append(None)                     # small gap between components
    return [u for u in order[:-1]] if order else order


def _shape(G):
    from hypertree_library import describe_graph_shape
    return describe_graph_shape(G)[0]


def visualize_links(faces, num_vertices=None, filename=None, show_center_connections=True,
                    show=True, layout="structure", color_by_degree=True, title=None):
    """
    Draw the link of every vertex as a grid of subplots.

    faces       : list of triangles, or a hypertree_library entry dict
    layout      : "structure" (default) follows the link's components;
                  "circle" keeps vertices in numeric order like the original
    """
    faces, n, entry = _unpack(faces, num_vertices)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.8 * rows))
    axes = np.atleast_1d(axes).flatten()

    edge_deg = {}
    for f in faces:
        for a, b in ((f[0], f[1]), (f[0], f[2]), (f[1], f[2])):
            key = (min(a, b), max(a, b))
            edge_deg[key] = edge_deg.get(key, 0) + 1

    for v in range(n):
        ax = axes[v]
        G = _link(faces, n, v)
        others = [u for u in range(n) if u != v]

        slots = _structure_order(G) if layout == "structure" else others
        pos = {v: np.array([0.0, 0.0])}
        for i, u in enumerate(slots):
            if u is None:
                continue
            a = math.pi / 2 - 2 * math.pi * i / len(slots)
            pos[u] = np.array([math.cos(a), math.sin(a)])

        if show_center_connections:
            nbrs = sorted({x for f in faces if v in f for x in f if x != v})
            nx.draw_networkx_edges(G, pos, edgelist=[(v, u) for u in nbrs],
                                   edge_color=MUTED, style="dashed", width=0.8,
                                   alpha=0.45, ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=list(G.edges()), edge_color=INK,
                               width=2.0, ax=ax)

        colors = [_degree_color(edge_deg.get((min(u, v), max(u, v)), 0))
                  if color_by_degree else "#3498db" for u in others]
        nx.draw_networkx_nodes(G, pos, nodelist=others, node_color=colors,
                               edgecolors="white", linewidths=1.5, node_size=330, ax=ax)
        nx.draw_networkx_nodes(G, pos, nodelist=[v], node_color=CENTER_COLOR,
                               node_shape="d", edgecolors=CENTER_EDGE,
                               node_size=420, ax=ax)
        labels = {u: str(u) for u in pos}
        light = {u for u in others if color_by_degree and edge_deg.get((min(u, v), max(u, v)), 0) <= 1}
        nx.draw_networkx_labels(G, pos, labels={u: l for u, l in labels.items() if u not in light},
                                font_size=8, font_color="white", font_weight="bold", ax=ax)
        nx.draw_networkx_labels(G, pos, labels={u: labels[u] for u in light},
                                font_size=8, font_color=INK, font_weight="bold", ax=ax)

        ax.set_title(f"lk({v})  ·  {_shape(G)}  ·  {G.number_of_edges()} triangles",
                     fontsize=10, color=INK, pad=6)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal"); ax.axis("off")

    for i in range(n, rows * cols):
        axes[i].axis("off")

    if title is None and entry is not None:
        s = entry["summary"]
        title = (f"{entry['id']}  {entry.get('label', '')}   n={n}   avg path "
                 f"{s['avg_path']:.3f}/{s['max_possible']}   torsion {s['torsion']}")
    if color_by_degree:
        handles = [plt.Line2D([], [], marker="o", ls="", markersize=9,
                              markerfacecolor=DEGREE_COLORS[k], markeredgecolor="white",
                              label=f"edge v–u in {k}{'+' if k == 4 else ''} triangle{'s' if k != 1 else ''}")
                   for k in (1, 2, 3, 4)]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
                   fontsize=9, bbox_to_anchor=(0.5, -0.01))
    if title:
        fig.suptitle(title, fontsize=12, color=INK, y=1.0)
    plt.tight_layout(rect=(0, 0.03, 1, 0.98))

    if filename:
        plt.savefig(filename, dpi=200, bbox_inches="tight")
        print(f"Saved visualization to {filename}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_overview(entry, filename=None, show=True):
    """
    Three panels for one hypertree:
      1. edge-degree matrix: cell (u,w) = number of triangles of X on edge uw
      2. path-length histogram over all non-faces
      3. face-usage histogram: for each triangle of X, in how many fillings it appears
    """
    n, faces, s = entry["n"], entry["faces"], entry["summary"]
    D = np.zeros((n, n), dtype=int)
    for f in faces:
        for a, b in ((f[0], f[1]), (f[0], f[2]), (f[1], f[2])):
            D[a, b] += 1; D[b, a] += 1

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4),
                             gridspec_kw=dict(width_ratios=[1, 1.3, 1.3]))
    from matplotlib.colors import ListedColormap, BoundaryNorm
    kmax = max(4, D.max())
    cmap = ListedColormap(["#ffffff"] + [_degree_color(k) for k in range(1, kmax + 1)])
    ax = axes[0]
    ax.imshow(D, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, kmax + 1), kmax + 1))
    for a in range(n):
        for b in range(n):
            if a != b:
                ax.text(b, a, D[a, b], ha="center", va="center", fontsize=7,
                        color="white" if D[a, b] >= 2 else INK)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.tick_params(labelsize=8, length=0)
    ax.set_title("Triangles on each edge", fontsize=11, color=INK)
    for sp in ax.spines.values(): sp.set_visible(False)

    def bars(ax, hist, title, xlabel, xmax=None):
        ks = sorted(int(k) for k in hist)
        vals = [hist[str(k)] if str(k) in hist else hist[k] for k in ks]
        width = 0.8 if not xmax else max(0.8, xmax / 60)
        ax.bar(ks, vals, width=width, color="#2a78d6")
        ax.set_ylabel("count", fontsize=9, color=INK)
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xlabel(xlabel, fontsize=9, color=INK)
        ax.tick_params(labelsize=8, colors=INK)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e6e6e3", lw=0.8); ax.set_axisbelow(True)
        if xmax: ax.set_xlim(0, xmax + 1)

    bars(axes[1], s["path_hist"], "Path length of each non-face",
         f"filling size (max possible {s['max_possible']})", s["max_possible"])
    n_nonfaces = sum(s["path_hist"].values())
    bars(axes[2], s["face_usage_hist"], "How many fillings use each face of X",
         f"number of non-faces whose filling uses the face (of {n_nonfaces})", n_nonfaces)

    fig.suptitle(f"{entry['id']}  {entry.get('label','')}   n={n}   avg path {s['avg_path']:.3f}"
                 f"   torsion {s['torsion']}", fontsize=12, color=INK)
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=200, bbox_inches="tight")
        print(f"Saved overview to {filename}")
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from hypertree_library import HypertreeLibrary

    arg = sys.argv[1] if len(sys.argv) > 1 else "6"
    lib = HypertreeLibrary(Path(__file__).resolve().parent / "hypertree_library.json")
    entry = lib.best(int(arg)) if arg.isdigit() else lib.get(arg)
    if entry is None:
        sys.exit(f"No library entry for {arg}")
    out = Path(__file__).resolve().parent / "Links_visualization"
    out.mkdir(parents=True, exist_ok=True)
    visualize_links(entry, filename=str(out / f"links_{entry['id']}.png"), show=True)
    plot_overview(entry, filename=str(out / f"overview_{entry['id']}.png"), show=True)
