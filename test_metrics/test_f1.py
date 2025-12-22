import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from evaluation import f1_score, f1_score_all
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


    rankings = run_model(
        model_name="vsm",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )

    # first_qid = list(queries.keys())[0]
    # relevant_docs = relevance[first_qid]
    f1 = f1_score_all(rankings, relevance)
    print(f"{f1}")

    print("\nF1-score for all queries:")
    for qid, ranking in rankings.items():
        relevant_docs = relevance[qid]
        f1 = f1_score(ranking, relevant_docs)
        print(f"Query {qid}: {f1:.4f}")

if __name__ == "__main__":
    main()