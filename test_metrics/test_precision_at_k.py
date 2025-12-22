import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from evaluation import precision_at_k, precision_at_k_all
from helpers.load import (
    load_relevance_csv,
    load_doc_term_csv,
    load_inverted_index_csv,
    load_preprocessed_queries_csv
)
from retrieval_models import run_model

def main():
    # Load actual data
    doc_term = load_doc_term_csv('./data/doc_term.csv')
    inverted_index = load_inverted_index_csv('./data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('./data/queries.csv')
    relevance = load_relevance_csv('./data/relevance.csv')

    # Run a model (LM Dirichlet as example)
    rankings = run_model(
        model_name="vsm",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )

    p = precision_at_k_all(rankings, relevance, k=10)
    print(f"{p}")

    print("\nPrecision@10 for all queries:")
    for qid, ranking in rankings.items():
        relevant_docs = relevance[qid]
        p = precision_at_k(ranking, relevant_docs, k=10)
        print(f"Query {qid}: {p:.4f}")

if __name__ == "__main__":
    main()