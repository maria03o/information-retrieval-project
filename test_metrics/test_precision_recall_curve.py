
# test_metrics/test_precision_recall_curve.py

# Test script for Precision-Recall Curve implementation.



import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from evaluation.precision_recall_curve import (
    precision_recall_curve,
    plot_precision_recall_curve,
    compare_pr_curves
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
    print("Testing Precision-Recall Curve Implementation")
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
        model_name="bm25",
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
    
    # Compute P-R curve
    recall_points, precision_points = precision_recall_curve(ranking, relevant_docs)
    
    print(f"\n[4] P-R Curve Points (at each relevant document):")
    print(f"    {'Rank':<6} {'Doc ID':<12} {'Recall':<10} {'Precision':<10}")
    print("    " + "-" * 50)
    
    relevant_count = 0
    for i, (doc_id, score) in enumerate(ranking):
        if doc_id in relevant_docs:
            print(f"    {i+1:<6} {doc_id:<12} {recall_points[relevant_count]:.4f}     {precision_points[relevant_count]:.4f}")
            relevant_count += 1
            if relevant_count >= 10:  # Show first 10 relevant docs
                if relevant_count < len(recall_points):
                    print(f"    ... ({len(recall_points) - 10} more relevant documents)")
                break
    
    # Plot P-R curve for first query
    print(f"\n[5] Plotting P-R curve for Query {first_qid}...")



       
        
    fig1 = plot_precision_recall_curve(
        recall_points, precision_points,
        title=f"Precision-Recall Curve - Query {first_qid}",
        save_path=f'./results/pr_curve_query_{first_qid}.png'
    )
    
        

    
    # Test on multiple queries
    print(f"\n[6] Computing P-R curves for first 5 queries...")
    all_curves = []
    
    for qid in list(queries.keys())[:5]:
        ranking = rankings[qid]
        relevant_docs = relevance.get(qid, set())
        
        if not relevant_docs:
            continue
        
        recall, precision = precision_recall_curve(ranking, relevant_docs)
        
        all_curves.append({
            'recall': recall,
            'precision': precision,
            'label': f'Query {qid}'
        })
        
        print(f"    - Query {qid}: {len(recall)} relevant docs retrieved")
    
    # Compare multiple curves
    if all_curves:
        print(f"\n[7] Creating comparison plot...")
        try:
            import matplotlib.pyplot as plt
            
            fig2 = compare_pr_curves(
                all_curves,
                title="Comparison of P-R Curves (First 5 Queries)",
                save_path='./results/pr_curves_comparison.png'
            )
            plt.close('all')
            
        except ImportError:
            print("    ! matplotlib not available - skipping comparison plot")
    
    # Test on all queries
    print(f"\n[8] Computing P-R curves for all queries...")
    all_queries_stats = []
    
    for qid, ranking in rankings.items():
        relevant_docs = relevance.get(qid, set())
        
        if not relevant_docs:
            continue
        
        recall, precision = precision_recall_curve(ranking, relevant_docs)
        
        # Calculate average precision for this query
        if precision:
            avg_precision = sum(precision) / len(precision)
            all_queries_stats.append({
                'qid': qid,
                'num_relevant': len(relevant_docs),
                'num_retrieved': len(recall),
                'avg_precision': avg_precision
            })
    
    print(f"\n    Summary Statistics:")
    print(f"    {'Query ID':<10} {'Relevant':<10} {'Retrieved':<12} {'Avg Precision':<15}")
    print("    " + "-" * 50)
    for stat in all_queries_stats[:10]:  # Show first 10
        print(f"    {stat['qid']:<10} {stat['num_relevant']:<10} {stat['num_retrieved']:<12} {stat['avg_precision']:.4f}")
    
    if len(all_queries_stats) > 10:
        print(f"    ... ({len(all_queries_stats) - 10} more queries)")
    
    print("\n" + "=" * 60)
    print("Testing completed successfully!")
    print(f"Results saved in ./results/ directory")
    print("=" * 60)


if __name__ == "__main__":
    main()