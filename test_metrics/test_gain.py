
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
     gain
)

from helpers.load import (
    load_relevance_csv,
    load_doc_term_csv,
    load_inverted_index_csv,
    load_preprocessed_queries_csv
)

from retrieval_models import run_model

def test_gain_percentage():
    """Test Gain (%) for two systems"""
    print("=" * 60)
    print("TEST 6: Gain (%) Between Two Systems")
    print("=" * 60)
    
    # Load actual data
    doc_term = load_doc_term_csv('./data/doc_term.csv')
    inverted_index = load_inverted_index_csv('./data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('./data/queries.csv')
    relevance = load_relevance_csv('./data/relevance.csv')

    # Run two different models
    rankings_bm25 = run_model(
        model_name="bm25",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )
    
    rankings_vsm = run_model(
        model_name="vsm_cosine",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )

    # Calculate MAP for both models
    map_bm25 = mean_avg_precision(rankings_bm25, relevance)
    map_vsm = mean_avg_precision(rankings_vsm, relevance)

    # Calculate gain
    gain = gain(map_bm25, map_vsm)
    
    print(f"BM25 MAP: {map_bm25:.4f}")
    print(f"VSM MAP: {map_vsm:.4f}")
    print(f"Gain (%) BM25 vs VSM: {gain:.2f}%")
    
    if gain >= 5:
        print(f"✓ BM25 is significantly better than VSM (gain >= 5%)")
    elif gain <= -5:
        print(f"✗ VSM is significantly better than BM25 (gain <= -5%)")
    else:
        print(f"≈ No significant difference (gain < 5%)")
    print()




def main():
    """Run all tests"""
    test_gain_percentage()
    #test_gain_percentage_multiple()
    
    print("=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()   
