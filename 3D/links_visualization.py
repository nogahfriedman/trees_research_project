import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import math

def visualize_links(faces, num_vertices, filename=None, show_center_connections=True, show=True):
    """
    Visualizes the links of every vertex in a 3D hypergraph.
    The links are displayed together on a single screen as subplots.
    If a filename is provided, the resulting figure is saved.

    Parameters:
    -----------
    faces : list of tuples/lists of 3 integers
        The 3-faces of the hypergraph.
    num_vertices : int
        The total number of vertices in the hypergraph.
    filename : str, optional
        Path to save the resulting visualization image.
    show_center_connections : bool, default True
        If True, draws subtle dashed lines connecting the central vertex v
        to its neighbors in the hypergraph to show the face context.
    show : bool, default True
        If True, calls plt.show() to display interactive window.
        If False, closes the figure (useful for headless/automated saving).
    """
    # Calculate the grid size for subplots
    cols = math.ceil(math.sqrt(num_vertices))
    rows = math.ceil(num_vertices / cols)
    
    # Create the figure with a clean, slightly larger size for readability
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    
    # Ensure axes is a flat 1D array even if there is only 1 subplot
    if num_vertices == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()
        
    for v in range(num_vertices):
        ax = axes[v]
        
        # Create a graph for the link of vertex v
        G = nx.Graph()
        
        # The link is defined on V \ {v}.
        # We add all vertices to G to ensure they are present in the visualization.
        other_nodes = [u for u in range(num_vertices) if u != v]
        G.add_nodes_from(other_nodes)
        
        # Add the vertex v as well, so we can position it at the center
        G.add_node(v)
        
        # Find all edges in the link of v
        for face in faces:
            if v in face:
                # Get the other two vertices in the face
                u, w = [x for x in face if x != v]
                G.add_edge(u, w)
                
        # Define layout positions:
        # Vertex v is at the center (0, 0)
        # Other vertices are arranged in a circle of radius 1 around the center
        pos = {}
        pos[v] = np.array([0.0, 0.0])
        for idx, u in enumerate(other_nodes):
            angle = 2.0 * math.pi * idx / len(other_nodes)
            pos[u] = np.array([math.cos(angle), math.sin(angle)])
            
        # Draw the other vertices (light blue, circular boundary)
        nx.draw_networkx_nodes(
            G, pos, 
            nodelist=other_nodes, 
            node_color='#3498db', 
            edgecolors='#2980b9', 
            node_size=350, 
            ax=ax
        )
        
        # Draw the central vertex v (distinct shape and color to highlight it)
        nx.draw_networkx_nodes(
            G, pos, 
            nodelist=[v], 
            node_color='#e74c3c', 
            node_shape='d',  # Diamond shape
            edgecolors='#c0392b', 
            node_size=450, 
            ax=ax
        )
        
        # Draw the labels for all nodes
        nx.draw_networkx_labels(
            G, pos, 
            font_size=9, 
            font_color='white', 
            font_weight='bold', 
            ax=ax
        )
        
        # Draw the edges of the link
        nx.draw_networkx_edges(
            G, pos, 
            edgelist=G.edges(), 
            edge_color='#2c3e50', 
            width=2.0, 
            ax=ax
        )
        
        # Draw subtle thin dashed lines connecting v to its neighbors in the hypergraph.
        # This helps visualize the 3-faces where v is the apex.
        if show_center_connections:
            neighbors_in_hypergraph = set()
            for face in faces:
                if v in face:
                    for x in face:
                        if x != v:
                            neighbors_in_hypergraph.add(x)
            
            v_edges = [(v, u) for u in neighbors_in_hypergraph]
            nx.draw_networkx_edges(
                G, pos, 
                edgelist=v_edges, 
                edge_color='#95a5a6', 
                style='dashed', 
                width=1.0, 
                alpha=0.5, 
                ax=ax
            )
        
        ax.set_title(f"Link of Vertex {v}", fontsize=11, fontweight='bold', color='#2c3e50', pad=10)
        ax.axis('off')
        
    # Turn off the axis for any unused subplots in the grid
    for idx in range(num_vertices, rows * cols):
        axes[idx].axis('off')
        
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {filename}")
        
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Check if n is provided via CLI: e.g. python links_visualization.py 8
    target_n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 6

    try:
        from results_manager import get_best_result
        record = get_best_result(target_n)
    except Exception:
        record = None

    vis_dir = Path(__file__).resolve().parent / "Links_visualization"
    vis_dir.mkdir(parents=True, exist_ok=True)
    out_file = str(vis_dir / f"link_visualization_opt{target_n}.png")

    if record and "best_basis_faces" in record:
        faces_to_show = record["best_basis_faces"]
        print(f"Visualizing saved best basis for n={target_n} (Avg cycle: {record['max_avg']:.6f})...")
    else:
        # Fallback example for n=6
        faces_to_show = [(0, 1, 2), (0, 1, 3), (0, 2, 4), (0, 3, 5), (0, 4, 5), (1, 2, 5), (1, 3, 4), (1, 4, 5), (2, 3, 4), (2, 3, 5)]
        target_n = 6
        print(f"No saved record for n={target_n}, using standard n=6 demo...")

    visualize_links(faces_to_show, target_n, filename=out_file, show=True)
