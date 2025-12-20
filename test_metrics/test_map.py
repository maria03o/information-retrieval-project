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

def test_map_single_query():
    """ test AP for a single query  """
    print('='*50)
    print(" test avg precision (AP) for a single query")
    print("="*50)

    doc_term = load_doc_term_csv('Projet-RI/data/doc_term.csv')
    inverted_index = load_inverted_index_csv('Projet-RI/data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('Projet-RI/data/queries.csv')
    relevance = load_relevance_csv('Projet-RI/data/relevance.csv')


    rankings = run_model(
        model_name="lm_dirichlet",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )


    first_qid = list(queries.keys())[0]
    relevant_docs = relevance[first_qid]
    ap = avg_precision(rankings[first_qid], relevant_docs)


    print(f"Query ID: {first_qid}")
    print(f"Relevant Documents: {relevant_docs}")
    print(f"Number of Relevant Docs: {len(relevant_docs)}")
    print(f"Average Precision (AP): {ap:.4f}")

def test_ap_all():
    "test for all q "
    print("="*50)
    print("test ap for all q")
    print("="*50)

    doc_term = load_doc_term_csv('Projet-RI/data/doc_term.csv')
    inverted_index = load_inverted_index_csv('Projet-RI/data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('Projet-RI/data/queries.csv')
    relevance = load_relevance_csv('Projet-RI/data/relevance.csv')

    # Run a model
    rankings = run_model(
        model_name="lm_dirichlet",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )
    print("print ranking ")
    print(rankings)

    # Get AP for all queries
    aps = ap_all(rankings, relevance)
    print("AP for each query:")
    for qid, ap in sorted(aps.items()):
        print(f"  Query {qid}: {ap:.4f}")
    print()

def test_mean_average_precision():
    """Test MAP (Mean Average Precision)"""
    print("=" * 60)
    print("test Mean Average Precision (MAP)")
    print("=" * 60)
    
    # Load actual data
    doc_term = load_doc_term_csv('Projet-RI/data/doc_term.csv')
    inverted_index = load_inverted_index_csv('Projet-RI/data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('Projet-RI/data/queries.csv')
    relevance = load_relevance_csv('Projet-RI/data/relevance.csv')

    # Run a model
    rankings = run_model(
        model_name="lm_dirichlet",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )

    # Calculate MAP
    map_score = mean_avg_precision(rankings, relevance)
    
    print(f"Model: LM Dirichlet")
    print(f"Mean Average Precision (MAP): {map_score:.4f}")
    print()  


def test_interpolated_ap_single_query():
    """Test Interpolated AP for a single query"""
    print("=" * 60)
    print("TEST 4: Interpolated AP (IAP) for Single Query")
    print("=" * 60)
    
    # Load actual data
    doc_term = load_doc_term_csv('./data/doc_term.csv')
    inverted_index = load_inverted_index_csv('./data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('./data/queries.csv')
    relevance = load_relevance_csv('./data/relevance.csv')

    # Run a model
    rankings = run_model(
        model_name="lm_dirichlet",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )

    # Test single query Interpolated AP
    first_qid = list(queries.keys())[0]
    relevant_docs = relevance[first_qid]
    iap = interpolated_avg_precision(rankings[first_qid], relevant_docs)
    
    print(f"Query ID: {first_qid}")
    print(f"Interpolated Average Precision (IAP): {iap:.4f}")
    print()


def test_interpolated_map():
    """Test Interpolated MAP"""
    print("=" * 60)
    print("TEST 5: Interpolated Mean Average Precision (Interpolated MAP)")
    print("=" * 60)
    
    # Load actual data
    doc_term = load_doc_term_csv('./data/doc_term.csv')
    inverted_index = load_inverted_index_csv('./data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('./data/queries.csv')
    relevance = load_relevance_csv('./data/relevance.csv')

    # Run a model
    rankings = run_model(
        model_name="lm_dirichlet",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )

    # Calculate Interpolated MAP
    imap_score = interpolated_mean_avg_precision(rankings, relevance)
    
    print(f"Model: LM Dirichlet")
    print(f"Interpolated Mean Average Precision (Interpolated MAP): {imap_score:.4f}")
    print()





def main():
    """Run all tests"""
    test_map_single_query()
    test_ap_all()
    test_mean_average_precision()
    test_interpolated_ap_single_query()
    test_interpolated_map()
    #test_gain_percentage()
    #test_gain_percentage_multiple()
    
    print("=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()   






    



