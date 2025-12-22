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
from utils import load_model_rankings, load_relevants
from pathlib import Path
import math

relevant_docs_per_query = load_relevants('Projet-RI/data/relevance.csv') 

def test_single_query_ndcg():
    """Test NDCG@20 for a single query"""
    print("=" * 90)
    print("TEST 1: NDCG@20 for Single Query (Score-based with Reordering)")
    print("=" * 90)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load data
    print("Loading relevance judgments from MED.REL...")
    relevant_docs_per_query = load_relevants('Projet-RI/data/relevance.csv')
    print(f"✓ Loaded relevance judgments for {len(relevant_docs_per_query)} queries\n")
    
    model_rankings = load_model_rankings(rankings_folder / 'bm25.csv')
    
    # Test first query
    first_qid = sorted(model_rankings.keys())[0]
    ranking = model_rankings[first_qid]
    relevant_docs = relevant_docs_per_query.get(first_qid, set())
    
    # Calculate DCG from actual ranking
    dcg = 0.0
    for rank, (doc_id, score) in enumerate(ranking[:20], start=1):
        if doc_id in relevant_docs:
            if rank == 1:
                dcg += score
            else:
                dcg += score / math.log2(rank)
    
    # Calculate IDCG from reordered ranking
    relevant = [(doc_id, score) for doc_id, score in ranking if doc_id in relevant_docs]
    non_relevant = [(doc_id, score) for doc_id, score in ranking if doc_id not in relevant_docs]
    ideal_ranking = relevant + non_relevant
    
    idcg = 0.0
    for rank, (doc_id, score) in enumerate(ideal_ranking[:20], start=1):
        if doc_id in relevant_docs:
            if rank == 1:
                idcg += score
            else:
                idcg += score / math.log2(rank)
    
    ndcg = ndcg_at_k(ranking, relevant_docs, k=20)
    
    print(f"Query ID: {first_qid}")
    print(f"Number of retrieved docs: {len(ranking)}")
    print(f"Number of RELEVANT docs (from MED.REL): {len(relevant_docs)}")
    print(f"\nMetrics:")
    print(f"  DCG@20 (actual ranking):  {dcg:.4f}")
    print(f"  IDCG@20 (ideal ranking):  {idcg:.4f}")
    print(f"  NDCG@20 (DCG/IDCG):       {ndcg:.4f}")
    
    print(f"\nTop 20 - ACTUAL ranking (from retrieval model):")
    print(f"{'Rank':<6} {'Doc ID':<10} {'Score':<12} {'Relevant?':<12} {'Contribution'}")
    print("-" * 80)
    
    for rank, (doc_id, score) in enumerate(ranking[:20], start=1):
        is_relevant = "✓ YES" if doc_id in relevant_docs else "✗ NO"
        
        if doc_id in relevant_docs:
            if rank == 1:
                contribution = f"{score:.4f}"
            else:
                contribution = f"{score:.4f} / log2({rank}) = {score/math.log2(rank):.4f}"
        else:
            # Document is NOT relevant - contribution is 0
            contribution = f"0.0000"
        
        print(f"{rank:<6} {doc_id:<10} {score:<12.4f} {is_relevant:<12} {contribution}")
    
    print(f"\nTop 20 - IDEAL ranking (reordered: relevant docs first):")
    print(f"{'Rank':<6} {'Doc ID':<10} {'Score':<12} {'Relevant?':<12} {'Contribution'}")
    print("-" * 80)
    
    for rank, (doc_id, score) in enumerate(ideal_ranking[:20], start=1):
        is_relevant = "✓ YES" if doc_id in relevant_docs else "✗ NO"
        
        if doc_id in relevant_docs:
            if rank == 1:
                contribution = f"{score:.4f}"
            else:
                contribution = f"{score:.4f} / log2({rank}) = {score/math.log2(rank):.4f}"
        else:
            # Document is NOT relevant - contribution is 0
            contribution = f"0.0000"
        
        print(f"{rank:<6} {doc_id:<10} {score:<12.4f} {is_relevant:<12} {contribution}")
    
    print()


def test_ndcg_all_queries():
    """Test NDCG@20 for all queries"""
    print("=" * 90)
    print("TEST 2: NDCG@20 for All Queries (Score-based with Reordering)")
    print("=" * 90)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load data
    #relevant_docs_per_query = load_relevants('../data/relevance.csv')
    model_rankings = load_model_rankings(rankings_folder / 'bm25.csv')
    
    # Get NDCG for all queries
    ndcg_scores = ndcg_at_k_all(model_rankings, relevant_docs_per_query, k=20)
    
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
    print("=" * 90)
    print("TEST 3: Mean NDCG@20 Across All Queries (Score-based)")
    print("=" * 90)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load data
    #relevant_docs_per_query = load_relevants('../data/relevance.csv')
    model_rankings = load_model_rankings(rankings_folder / 'bm25.csv')
    
    # Calculate mean NDCG
    mean_ndcg = mean_ndcg_at_k(model_rankings, relevant_docs_per_query, k=20)
    
    print(f"\nModel: BM25 (Score-based NDCG)")
    print(f"Mean NDCG@20: {mean_ndcg:.4f}")
    print()

def test_compare_multiple_models():
    """Compare NDCG@20 for multiple models"""
    print("=" * 90)
    print("TEST 4: Compare Multiple Models (NDCG@20, Score-based)")
    print("=" * 90)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load relevance judgments (same for all models)
    #relevant_docs_per_query = load_relevants('../data/relevance.csv')
    
    # Models to compare
    models = [
        'bm25.csv',
        'vsm.csv',
        'lm_dirichlet.csv',
        'bir_extended_relevance.csv',
        'lsi.csv'
    ]
    
    results = {}
    
    print(f"\nEvaluating {len(models)} models...\n")
    
    for model_file in models:
        try:
            model_rankings = load_model_rankings(rankings_folder / model_file)
            
            # Get NDCG for all queries
            ndcg_scores = ndcg_at_k_all(model_rankings, relevant_docs_per_query, k=20)
            
            # Calculate mean NDCG
            mean_ndcg = mean_ndcg_at_k(model_rankings, relevant_docs_per_query, k=20)
            
            model_name = model_file.replace('.csv', '')
            results[model_name] = {
                'ndcg_scores': ndcg_scores,
                'mean_ndcg': mean_ndcg
            }
            
            print(f"✓ {model_name:<25} Mean NDCG@20: {mean_ndcg:.4f}")
            
        except FileNotFoundError:
            print(f"✗ {model_file} not found (skipping)")
    
    # Sort by Mean NDCG (descending)
    sorted_results = sorted(results.items(), key=lambda x: x[1]['mean_ndcg'], reverse=True)
    
    print("\n" + "=" * 90)
    print("COMPARISON: Individual NDCG@20 for Each Query")
    print("=" * 90)
    
    # Get all query IDs
    all_query_ids = sorted(relevant_docs_per_query.keys())
    
    # Print header
    header = f"{'Query ID':<12}"
    for model_name, _ in sorted_results:
        header += f"{model_name:<20}"
    print(header)
    print("-" * (12 + (20 * len(sorted_results))))
    
    # Print NDCG for each query
    for qid in all_query_ids:
        row = f"{qid:<12}"
        for model_name, model_data in sorted_results:
            ndcg_score = model_data['ndcg_scores'].get(qid, 0.0)
            row += f"{ndcg_score:<20.4f}"
        print(row)
    
    # Print Mean row
    print("-" * (12 + (20 * len(sorted_results))))
    mean_row = f"{'MEAN':<12}"
    for model_name, model_data in sorted_results:
        mean_row += f"{model_data['mean_ndcg']:<20.4f}"
    print(mean_row)
    
    print("\n" + "=" * 90)
    print("RANKING: Models by Mean NDCG@20")
    print("=" * 90)
    print(f"{'Rank':<6} {'Model':<25} {'Mean NDCG@20':<15}")
    print("-" * 60)
    
    for rank, (model, model_data) in enumerate(sorted_results, start=1):
        print(f"{rank:<6} {model:<25} {model_data['mean_ndcg']:<15.4f}")
    
    print()


def test_ndcg_first_10_queries():
    """Test NDCG@20 for first 10 queries (for LAB 5 gain calculation)"""
    print("=" * 90)
    print("TEST 5: NDCG@20 for First 10 Queries (I1-I10) - LAB 5 Gain Calculation")
    print("=" * 90)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load data
    #relevant_docs_per_query = load_relevants('/relevance.csv')
    model_rankings = load_model_rankings(rankings_folder / 'bm25.csv')
    
    # Get NDCG for first 10 queries
    ndcg_dict, mean_ndcg = ndcg_at_k_first_n_queries(model_rankings, relevant_docs_per_query, k=20, n=10)
    
    print(f"\nNDCG@20 for first 10 queries:")
    print(f"{'Query ID':<12} {'NDCG@20':<15}")
    print("-" * 30)
    
    for qid, ndcg in sorted(ndcg_dict.items()):
        print(f"{qid:<12} {ndcg:<15.4f}")
    
    print("-" * 30)
    print(f"{'Mean NDCG@20 (I1-I10)':<12} {mean_ndcg:<15.4f}")
    print()





def test_summary_statistics():
    """Show summary statistics for NDCG@20"""
    print("=" * 90)
    print("TEST 7: Summary Statistics (Score-based NDCG)")
    print("=" * 90)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load data
    relevant_docs_per_query = load_relevants('Projet-RI/data/relevance.csv')
    model_rankings = load_model_rankings(rankings_folder / 'bm25.csv')
    
    # Get NDCG for all queries
    ndcg_scores = ndcg_at_k_all(model_rankings, relevant_docs_per_query, k=20)
    ndcg_values = list(ndcg_scores.values())
    
    mean_ndcg = sum(ndcg_values) / len(ndcg_values)
    max_ndcg = max(ndcg_values)
    min_ndcg = min(ndcg_values)
    
    # Calculate standard deviation
    variance = sum((x - mean_ndcg) ** 2 for x in ndcg_values) / len(ndcg_values)
    std_dev = variance ** 0.5
    
    print(f"\nNDCG@20 Summary Statistics (BM25 model - Score-based):")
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
    test_ndcg_all_queries()
    test_mean_ndcg()
    test_compare_multiple_models()
    test_ndcg_first_10_queries()
     
    test_summary_statistics()
    
    print("=" * 80)
    print("All NDCG tests completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()