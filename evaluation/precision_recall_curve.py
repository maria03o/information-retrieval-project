# TODO: Implement precision_recall_curve metric functions


# TODO: Implement precision_recall_curve metric functions
"""
evaluation/precision_recall_curve.py

Implements Precision-Recall Curve computation for IR system evaluation.
"""

def compute_recall(ranking, relevant_docs, cutoff=None):
    """
    Compute recall at a given cutoff position.
    
    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        relevant_docs (set or list): Set or list of relevant document IDs
        cutoff (int, optional): Position to compute recall. If None, uses all ranking.
    
    Returns:
        float: Recall value (between 0 and 1)
    """
    if not relevant_docs:
        return 0.0
    
    if cutoff is None:
        cutoff = len(ranking)
    
    # Extract doc_ids up to cutoff
    ranked_doc_ids = [doc_id for doc_id, _ in ranking[:cutoff]]
    
    # Count relevant retrieved up to cutoff
    rel_ret = sum(1 for doc_id in ranked_doc_ids if doc_id in relevant_docs)
    
    # Total relevant documents in collection
    total_rel = len(relevant_docs)
    
    return rel_ret / total_rel if total_rel > 0 else 0.0


def precision_recall_curve(ranking, relevant_docs):
    """
    Compute Precision-Recall curve for a single query.
    
    The curve shows precision values at each point where a relevant document 
    is retrieved. This allows visualization of the precision-recall tradeoff.
    
    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        relevant_docs (set or list): Set or list of relevant document IDs
    
    Returns:
        tuple: (recall_points, precision_points)
            - recall_points: list of recall values at each relevant doc
            - precision_points: list of precision values at each relevant doc
    """
    if not ranking or not relevant_docs:
        return [], []
    
    recall_points = []
    precision_points = []
    
    relevant_set = set(relevant_docs)
    total_relevant = len(relevant_set)
    
    relevant_retrieved = 0
    
    # Process each document in the ranking
    for i, (doc_id, score) in enumerate(ranking):
        # Check if current document is relevant
        if doc_id in relevant_set:
            relevant_retrieved += 1
            
            # Compute precision at this position (rank = i+1)
            precision_at_i = relevant_retrieved / (i + 1)
            
            # Compute recall at this position
            recall_at_i = relevant_retrieved / total_relevant
            
            # Store the point
            recall_points.append(recall_at_i)
            precision_points.append(precision_at_i)
    
    return recall_points, precision_points


def plot_precision_recall_curve(recall_points, precision_points, 
                                title="Precision-Recall Curve",
                                show_points=True,
                                save_path=None):
    """
    Plot Precision-Recall curve using matplotlib.
    
    Args:
        recall_points (list): Recall values
        precision_points (list): Precision values
        title (str): Plot title
        show_points (bool): Whether to show individual points
        save_path (str, optional): Path to save the figure
    
    Returns:
        matplotlib figure object
    """

    import matplotlib.pyplot as plt

    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    if show_points:
        ax.plot(recall_points, precision_points, 'bo-', 
                label='Precision-Recall', markersize=6)
    else:
        ax.plot(recall_points, precision_points, 'b-', 
                label='Precision-Recall')
    
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"    ✓ Saved: {save_path}")
    
    return fig


def compare_pr_curves(curves_data, title="Precision-Recall Curves Comparison",
                     save_path=None):
    """
    Plot multiple P-R curves for comparison.
    
    Args:
        curves_data (list of dict): Each dict contains:
            - 'recall': recall points
            - 'precision': precision points
            - 'label': curve label/name
        title (str): Plot title
        save_path (str, optional): Path to save the figure
    
    Returns:
        matplotlib figure object
    """
    
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for curve in curves_data:
        ax.plot(curve['recall'], curve['precision'], 
                marker='o', label=curve['label'], linewidth=2)
    
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"    ✓ Saved: {save_path}")
    
    return fig