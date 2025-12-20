# test_metrics/test_ndcg.py
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from evaluation.ndcg import (
    ndcg_at_k,
    ndcg_at_k_all,
    mean_ndcg_at_k,
    ndcg_at_k_first_n_queries,
    ideal_dcg_at_k
)
from evaluation.dcg import dcg_at_k
from utils import load_model_rankings
from pathlib import Path
import math


def test_single_query_ndcg():
    """Test NDCG@20 for a single query"""
    print("=" * 80)
    print("TEST 1: NDCG@20 for Single Query (with detailed breakdown)")
    print("=" * 80)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load data
    model_rankings = load_model_rankings(rankings_folder / 'bm25.csv')
    ranking = model_rankings[1]
    print("Is ranking sorted by score?")
    for i, (doc_id, score) in enumerate(ranking[:20]):
        print(f"{i+1}: {score:.4f}")
    
    # Test first query
    first_qid = sorted(model_rankings.keys())[0]
    ranking = model_rankings[first_qid]
    
    # Calculate metrics
    dcg = dcg_at_k(ranking, k=20)
    idcg = ideal_dcg_at_k(ranking, k=20)
    ndcg = ndcg_at_k(ranking, k=20)
    
    print(f"\nQuery ID: {first_qid}")
    print(f"Number of retrieved docs: {len(ranking)}")
    print(f"\nMetrics:")
    print(f"  DCG@20:  {dcg:.4f}")
    print(f"  IDCG@20: {idcg:.4f}")
    print(f"  NDCG@20: {ndcg:.4f}")
    
    print(f"\nTop 20 retrieved documents:")
    print(f"{'Rank':<6} {'Doc ID':<10} {'Score':<12} {'Contribution'}")
    print("-" * 45)
    
    for rank, (doc_id, score) in enumerate(ranking[:20], start=1):
        if rank == 1:
            contribution = f"{score:.4f}"
        else:
            contribution = f"{score:.4f} / log2({rank}) = {score/math.log2(rank):.4f}"
        
        print(f"{rank:<6} {doc_id:<10} {score:<12.4f} {contribution}")
    
    print()


def test_ndcg_all_queries():
    """Test NDCG@20 for all queries"""
    print("=" * 80)
    print("TEST 2: NDCG@20 for All Queries")
    print("=" * 80)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load data
    model_rankings = load_model_rankings(rankings_folder / 'bm25.csv')
    
    # Get NDCG for all queries
    ndcg_scores = ndcg_at_k_all(model_rankings, k=20)
    
    print(f"\nNDCG@20 for each query:")
    print(f"{'Query ID':<12} {'NDCG@20':<12} {'Status'}")
    print("-" * 40)
    
    for qid, ndcg in sorted(ndcg_scores.items()):
        if ndcg >= 0.8:
            status = "✓ Excellent"
        elif ndcg >= 0.6:
            status = "⚠ Good"
        elif ndcg >= 0.4:
            status = "⚡ Fair"
        else:
            status = "✗ Poor"
        
        print(f"{qid:<12} {ndcg:<12.4f} {status}")
    
    print()


def test_mean_ndcg():
    """Test Mean NDCG@20 for a model"""
    print("=" * 80)
    print("TEST 3: Mean NDCG@20 Across All Queries")
    print("=" * 80)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load data
    model_rankings = load_model_rankings(rankings_folder / 'bm25.csv')
    
    # Calculate mean NDCG
    mean_ndcg = mean_ndcg_at_k(model_rankings, k=20)
    
    print(f"\nModel: BM25")
    print(f"Mean NDCG@20: {mean_ndcg:.4f}")
    print()


def test_compare_multiple_models():
    """Compare NDCG@20 for multiple models"""
    print("=" * 80)
    print("TEST 4: Compare Multiple Models (Mean NDCG@20)")
    print("=" * 80)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Models to compare
    models = [
        'bm25.csv',
        'vsm_cosine.csv',
        'lm_dirichlet.csv',
        'binary_ir.csv',
        'lsi.csv'
    ]
    
    results = {}
    
    print(f"\nEvaluating {len(models)} models...\n")
    
    for model_file in models:
        try:
            model_rankings = load_model_rankings(rankings_folder / model_file)
            mean_ndcg = mean_ndcg_at_k(model_rankings, k=20)
            model_name = model_file.replace('.csv', '')
            results[model_name] = mean_ndcg
            print(f"✓ {model_name:<20} Mean NDCG@20: {mean_ndcg:.4f}")
        except FileNotFoundError:
            print(f"✗ {model_file} not found (skipping)")
    
    # Sort by NDCG (descending)
    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    
    print("\n" + "-" * 60)
    print(f"{'Rank':<6} {'Model':<25} {'Mean NDCG@20':<15}")
    print("-" * 60)
    
    for rank, (model, ndcg) in enumerate(sorted_results, start=1):
        print(f"{rank:<6} {model:<25} {ndcg:<15.4f}")
    
    print()


def test_ndcg_first_10_queries():
    """Test NDCG@20 for first 10 queries (for LAB 5 gain calculation)"""
    print("=" * 80)
    print("TEST 5: NDCG@20 for First 10 Queries (I1-I10) - LAB 5 Gain Calculation")
    print("=" * 80)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load data
    model_rankings = load_model_rankings(rankings_folder / 'bm25.csv')
    
    # Get NDCG for first 10 queries
    ndcg_dict, mean_ndcg = ndcg_at_k_first_n_queries(model_rankings, k=20, n=10)
    
    print(f"\nNDCG@20 for first 10 queries:")
    print(f"{'Query ID':<12} {'NDCG@20':<15}")
    print("-" * 30)
    
    for qid, ndcg in sorted(ndcg_dict.items()):
        print(f"{qid:<12} {ndcg:<15.4f}")
    
    print("-" * 30)
    print(f"{'Mean NDCG@20 (I1-I10)':<12} {mean_ndcg:<15.4f}")
    print()


def test_gain_calculation():
    """Test Gain(%) calculation for two models"""
    print("=" * 80)
    print("TEST 6: Gain(%) Calculation for LAB 5")
    print("=" * 80)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Test with two models
    models = ['bm25.csv', 'vsm_cosine.csv']
    model_scores = {}
    
    print(f"\nCalculating nDCG@20 for first 10 queries for each model:\n")
    
    for model_file in models:
        try:
            model_rankings = load_model_rankings(rankings_folder / model_file)
            ndcg_dict, mean_ndcg = ndcg_at_k_first_n_queries(model_rankings, k=20, n=10)
            model_name = model_file.replace('.csv', '')
            model_scores[model_name] = mean_ndcg
            print(f"✓ {model_name:<20} Mean nDCG@20 (I1-I10): {mean_ndcg:.4f}")
        except FileNotFoundError:
            print(f"✗ {model_file} not found (skipping)")
    
    if len(model_scores) == 2:
        model_names = list(model_scores.keys())
        score_a = model_scores[model_names[0]]
        score_b = model_scores[model_names[1]]
        
        gain = ((score_a - score_b) / score_b) * 100
        
        print("\n" + "-" * 60)
        print(f"Gain Calculation:")
        print(f"  Gain(%) = ({score_a:.4f} - {score_b:.4f}) / {score_b:.4f} × 100")
        print(f"  Gain(%) = {gain:.2f}%")
        
        if gain >= 5:
            print(f"  ✓ {model_names[0]} is significantly better than {model_names[1]} (gain >= 5%)")
        elif gain <= -5:
            print(f"  ✗ {model_names[1]} is significantly better than {model_names[0]} (gain >= 5%)")
        else:
            print(f"  ≈ No significant difference (|gain| < 5%)")
    
    print()


def test_summary_statistics():
    """Show summary statistics for NDCG@20"""
    print("=" * 80)
    print("TEST 7: Summary Statistics")
    print("=" * 80)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load data
    model_rankings = load_model_rankings(rankings_folder / 'bm25.csv')
    
    # Get NDCG for all queries
    ndcg_scores = ndcg_at_k_all(model_rankings, k=20)
    ndcg_values = list(ndcg_scores.values())
    
    mean_ndcg = sum(ndcg_values) / len(ndcg_values)
    max_ndcg = max(ndcg_values)
    min_ndcg = min(ndcg_values)
    
    # Calculate standard deviation
    variance = sum((x - mean_ndcg) ** 2 for x in ndcg_values) / len(ndcg_values)
    std_dev = variance ** 0.5
    
    print(f"\nNDCG@20 Summary Statistics (BM25 model):")
    print(f"  Total queries:     {len(ndcg_scores)}")
    print(f"  Mean nDCG@20:      {mean_ndcg:.4f}")
    print(f"  Max nDCG@20:       {max_ndcg:.4f}")
    print(f"  Min nDCG@20:       {min_ndcg:.4f}")
    print(f"  Std Deviation:     {std_dev:.4f}")
    print(f"  Range:             {max_ndcg - min_ndcg:.4f}")
    print()


def main():
    """Run all tests"""
    test_single_query_ndcg()
    #test_ndcg_all_queries()
    #test_mean_ndcg()
    #test_compare_multiple_models()
    #test_ndcg_first_10_queries()
    #test_gain_calculation()
    #test_summary_statistics()
    
    print("=" * 80)
    print("All NDCG tests completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()