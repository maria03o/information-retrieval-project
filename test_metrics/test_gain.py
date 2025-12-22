import os , sys 
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from evaluation.map import (
    avg_precision,
    ap_all,
    mean_avg_precision,
)
from evaluation.interpolated_map import (
    interpolated_ap_all,
    interpolated_avg_precision,
    interpolated_mean_avg_precision
)
from evaluation.gain import (
    gain as calculate_gain
)

from helpers.load import (
    load_relevance_csv,
    load_doc_term_csv,
    load_inverted_index_csv,
    load_preprocessed_queries_csv
)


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

from retrieval_models import run_model

def test_gain_percentage_map():
    """Test Gain (%) for two systems"""
    print("=" * 60)
    print("TEST 6: Gain (%) Between Two Systems")
    print("=" * 60)
    
    # Load actual data
    doc_term = load_doc_term_csv('Projet-RI/data/doc_term.csv')
    inverted_index = load_inverted_index_csv('Projet-RI/data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('Projet-RI/data/queries.csv')
    relevance = load_relevance_csv('Projet-RI/data/relevance.csv')

    # Run two different models
    rankings_bm25 = run_model(
        model_name="bm25",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )
    
    rankings_vsm = run_model(
        model_name="vsm",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )

    # Calculate MAP for both models
    map_bm25 = mean_avg_precision(rankings_bm25, relevance)
    map_vsm = mean_avg_precision(rankings_vsm, relevance)

    # Calculate gain using the imported function (renamed to calculate_gain)
    gain_percentage = calculate_gain(map_bm25, map_vsm)
    
    print(f"BM25 MAP: {map_bm25:.4f}")
    print(f"VSM MAP: {map_vsm:.4f}")
    print(f"Gain (%) BM25 vs VSM: {gain_percentage:.2f}%")
    
    if gain_percentage >= 5:
        print(f"✓ BM25 is significantly better than VSM (gain >= 5%)")
    elif gain_percentage <= -5:
        print(f"✗ VSM is significantly better than BM25 (gain <= -5%)")
    else:
        print(f"≈ No significant difference (gain < 5%)")
    print()


def test_gain_calculation_ndcg():
    """Test Gain(%) calculation for two models"""
    print("=" * 90)
    print("TEST 7: Gain(%) Calculation for LAB 5 (Score-based NDCG)")
    print("=" * 90)
    
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load relevance judgments
    relevant_docs_per_query = load_relevants('Projet-RI/data/relevance.csv')
    
    # Test with two models
    models = ['bm25.csv', 'lm_dirichlet.csv']
    model_scores = {}
    
    print(f"\nCalculating nDCG@20 for first 10 queries for each model:\n")
    
    for model_file in models:
        try:
            model_rankings = load_model_rankings(rankings_folder / model_file)
            ndcg_dict, mean_ndcg = ndcg_at_k_first_n_queries(model_rankings, relevant_docs_per_query, k=20, n=10)
            model_name = model_file.replace('.csv', '')
            model_scores[model_name] = mean_ndcg
            print(f"✓ {model_name:<20} Mean nDCG@20 (I1-I10): {mean_ndcg:.4f}")
        except FileNotFoundError:
            print(f"✗ {model_file} not found (skipping)")
    
    if len(model_scores) == 2:
        model_names = list(model_scores.keys())
        score_a = model_scores[model_names[0]]
        score_b = model_scores[model_names[1]]
        
        gain_percentage = ((score_a - score_b) / score_b) * 100
        
        print("\n" + "-" * 60)
        print(f"Gain Calculation:")
        print(f"  Gain(%) = ({score_a:.4f} - {score_b:.4f}) / {score_b:.4f} × 100")
        print(f"  Gain(%) = {gain_percentage:.2f}%")
        
        if gain_percentage >= 5:
            print(f"  ✓ {model_names[0]} is significantly better than {model_names[1]} (gain >= 5%)")
        elif gain_percentage <= -5:
            print(f"  ✗ {model_names[1]} is significantly better than {model_names[0]} (gain >= 5%)")
        else:
            print(f"  ≈ No significant difference (|gain| < 5%)")
    
    print()


def main():
    """Run all tests"""
    test_gain_percentage_map()
    test_gain_calculation_ndcg()  # FIXED: Added parentheses to call the function
    
    print("=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
