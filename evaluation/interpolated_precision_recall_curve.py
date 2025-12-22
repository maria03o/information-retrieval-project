# TODO: Implement interpolated_precision_recall_curve metric functions


# TODO: Implement interpolated_precision_recall_curve metric functions


"""
evaluation/interpolated_precision_recall_curve.py

Implements Interpolated Precision-Recall Curve computation for IR system evaluation.
"""

def interpolated_precision_recall_curve(recall_points, precision_points, 
                                        standard_recall_levels=None):
    """
    Compute interpolated Precision-Recall curve.
    
    For each standard recall level, the interpolated precision is the maximum
    precision obtained for any recall level >= that standard recall level.
    
    Formula: P_interp(r_j) = max_{r >= r_j} P(r)
    
    Args:
        recall_points (list): Original recall values
        precision_points (list): Original precision values
        standard_recall_levels (list, optional): Standard recall levels to interpolate.
            Default is [0.0, 0.1, 0.2, ..., 1.0]
    
    Returns:
        tuple: (standard_recalls, interpolated_precisions)
    """
    if standard_recall_levels is None:
        standard_recall_levels = [i * 0.1 for i in range(11)]  # 0.0 to 1.0
    
    interpolated_precisions = []
    
    for std_recall in standard_recall_levels:
        # Find max precision for all recall >= std_recall
        max_precision = 0.0
        
        for r, p in zip(recall_points, precision_points):
            if r >= std_recall:
                max_precision = max(max_precision, p)
        
        interpolated_precisions.append(max_precision)
    
    return standard_recall_levels, interpolated_precisions


def plot_interpolated_pr_curve(standard_recalls, interpolated_precisions,
                               title="Interpolated Precision-Recall Curve",
                               save_path=None):
    """
    Plot interpolated Precision-Recall curve.
    
    Args:
        standard_recalls (list): Standard recall levels (0.0 to 1.0)
        interpolated_precisions (list): Interpolated precision values
        title (str): Plot title
        save_path (str, optional): Path to save the figure
    
    Returns:
        matplotlib figure object
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not available. Cannot plot curve.")
        return None
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(standard_recalls, interpolated_precisions, 'ro-', 
            label='Interpolated P-R', markersize=8, linewidth=2)
    ax.fill_between(standard_recalls, interpolated_precisions, alpha=0.2)
    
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


def compare_interpolated_pr_curves(curves_data, 
                                   title="Interpolated P-R Curves Comparison",
                                   save_path=None):
    """
    Plot multiple interpolated P-R curves for comparison.
    
    Args:
        curves_data (list of dict): Each dict contains:
            - 'recall': standard recall levels
            - 'precision': interpolated precision values
            - 'label': curve label/name
        title (str): Plot title
        save_path (str, optional): Path to save the figure
    
    Returns:
        matplotlib figure object
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not available. Cannot plot curves.")
        return None
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for curve in curves_data:
        ax.plot(curve['recall'], curve['precision'], 
                marker='o', label=curve['label'], linewidth=2, markersize=6)
    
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


def plot_both_curves(recall_points, precision_points,
                    standard_recalls, interpolated_precisions,
                    title="Precision-Recall Curves Comparison",
                    save_path=None):
    """
    Plot both original and interpolated P-R curves on the same plot.
    
    Args:
        recall_points (list): Original recall values
        precision_points (list): Original precision values
        standard_recalls (list): Standard recall levels
        interpolated_precisions (list): Interpolated precision values
        title (str): Plot title
        save_path (str, optional): Path to save the figure
    
    Returns:
        matplotlib figure object
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not available. Cannot plot curves.")
        return None
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot original curve
    ax.plot(recall_points, precision_points, 'bo-', 
            label='Original P-R', markersize=6, alpha=0.6)
    
    # Plot interpolated curve
    ax.plot(standard_recalls, interpolated_precisions, 'ro-', 
            label='Interpolated P-R', markersize=8, linewidth=2)
    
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