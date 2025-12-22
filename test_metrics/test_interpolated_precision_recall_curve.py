"""
test_metrics/test_interpolated_precision_recall_curve.py

Test script for Interpolated Precision-Recall Curve implementation.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from evaluation.precision_recall_curve import precision_recall_curve
from evaluation.interpolated_precision_recall_curve import (
    interpolated_precision_recall_curve,
    plot_interpolated_pr_curve,
    compare_interpolated_pr_curves,
    plot_both_curves
)
from helpers.load import (
    load_relevance_csv,
    load_doc_term_csv,
    load_inverted_index_csv,
    load_preprocessed_queries_csv
)
from retrieval_models import run_model

import matplotlib.pyplot as plt

def main():
    print("=" * 60)
    print("Testing Interpolated Precision-Recall Curve Implementation")
    print("=" * 60)
    
    # Create results directory if it doesn't exist
    os.makedirs('./results', exist_ok=True)
    
    # Load data
    print("\n[1] Loading data...")
    doc_term = load_doc_term_csv('./data/doc_term.csv')
    inverted_index = load_inverted_index_csv('./data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('./data/queries.csv')
    relevance = load_relevance_csv('./data/relevance.csv')
    
    print(f"    - Loaded {len(doc_term)} documents")
    print(f"    - Loaded {len(queries)} queries")
    print(f"    - Loaded relevance judgments for {len(relevance)} queries")
    
    # Run a retrieval model
    print("\n[2] Running retrieval model (LM Dirichlet)...")

    rankings = run_model(
        model_name="lm_dirichlet",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )
    
    # Test on first query
    first_qid = list(queries.keys())[0]
    ranking = rankings[first_qid]
    relevant_docs = relevance[first_qid]
    
    print(f"\n[3] Computing P-R Curve for Query {first_qid}...")
    print(f"    - Total documents in ranking: {len(ranking)}")
    print(f"    - Total relevant documents: {len(relevant_docs)}")
    
    # Compute original P-R curve
    recall_points, precision_points = precision_recall_curve(ranking, relevant_docs)
    
    print(f"\n[4] Original P-R Curve Points:")
    print(f"    Found {len(recall_points)} relevant documents in ranking")
    
    # Compute interpolated P-R curve
    print(f"\n[5] Computing Interpolated P-R Curve...")
    std_recalls, interp_precisions = interpolated_precision_recall_curve(
        recall_points, precision_points
    )
    
    print(f"\n    Interpolated Values (Formula: P_interp(r_j) = max_(r>=r_j) P(r)):")
    print(f"    {'Recall Level':<15} {'Interpolated Precision':<25}")
    print("    " + "-" * 45)
    for r, p in zip(std_recalls, interp_precisions):
        print(f"    {r:.1f}             {p:.4f}")
    
    # Plot interpolated P-R curve for first query
    print(f"\n[6] Plotting Interpolated P-R curve for Query {first_qid}...")
    

    fig1 = plot_interpolated_pr_curve(
        std_recalls, interp_precisions,
        title=f"Interpolated P-R Curve - Query {first_qid}",
        save_path=f'./results/pr_curve_interp_query_{first_qid}.png'
    )
    plt.close('all')
        

    # Plot both curves together
    print(f"\n[7] Plotting both Original and Interpolated curves...")

    fig2 = plot_both_curves(
        recall_points, precision_points,
        std_recalls, interp_precisions,
        title=f"Original vs Interpolated P-R Curve - Query {first_qid}",
        save_path=f'./results/pr_curve_both_query_{first_qid}.png'
    )
    plt.close('all')

    # Test on multiple queries
    print(f"\n[8] Computing Interpolated P-R curves for first 5 queries...")
    all_interp_curves = []
    
    for qid in list(queries.keys())[:5]:
        ranking = rankings[qid]
        relevant_docs = relevance.get(qid, set())
        
        if not relevant_docs:
            continue
        
        # Compute original curve
        recall, precision = precision_recall_curve(ranking, relevant_docs)
        
        # Compute interpolated curve
        std_r, interp_p = interpolated_precision_recall_curve(recall, precision)
        
        all_interp_curves.append({
            'recall': std_r,
            'precision': interp_p,
            'label': f'Query {qid}'
        })
        
        print(f"    - Query {qid}: {len(recall)} relevant docs, interpolated to 11 points")
    
    # Compare multiple interpolated curves
    if all_interp_curves:
        print(f"\n[9] Creating comparison plot for interpolated curves...")
        
        fig3 = compare_interpolated_pr_curves(
            all_interp_curves,
            title="Comparison of Interpolated P-R Curves (First 5 Queries)",
            save_path='./results/pr_curves_interp_comparison.png'
        )
        #plt.close('all')
            



if __name__ == "__main__":
    main()