

from retrieval_models import run_model
from evaluation import all_metrics
from helpers.save import save_all_results, Result
from helpers.load import load_all_results
from helpers.load import load_doc_term_csv, load_inverted_index_csv, load_preprocessed_queries_csv, load_relevance_csv


def generate_results(model_name, doc_term, inverted_index, queries, relevance):
    rankings = run_model(
        model_name=model_name,
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )
    metrics = all_metrics(rankings, relevance)
    return Result(rankings, metrics)

def main(doc_term, inverted_index, queries, relevance):
    results = {}
    
    results["vsm"] = generate_results("vsm", doc_term, inverted_index, queries, relevance)
    results["lsi"] = generate_results("lsi", doc_term, inverted_index, queries, relevance)
    results["lm_mle"] = generate_results("lm_mle", doc_term, inverted_index, queries, relevance)
    results["lm_laplace"] = generate_results("lm_laplace", doc_term, inverted_index, queries, relevance)
    results["lm_jelinek"] = generate_results("lm_jelinek", doc_term, inverted_index, queries, relevance)
    results["lm_dirichlet"] = generate_results("lm_dirichlet", doc_term, inverted_index, queries, relevance)
    results["bir_binary_no_rel"] = generate_results("bir_binary_no_rel", doc_term, inverted_index, queries, relevance)
    results["bir_binary_rel"] = generate_results("bir_binary_rel", doc_term, inverted_index, queries, relevance)
    results["bir_extended_rel"] = generate_results("bir_extended_rel", doc_term, inverted_index, queries, relevance)
    results["bir_extended_no_rel"] = generate_results("bir_extended_no_rel", doc_term, inverted_index, queries, relevance)
    results["bm25"] = generate_results("bm25", doc_term, inverted_index, queries, relevance)
    
    save_all_results(results)

def generate_all_results():
    # Load your data here
    doc_term = load_doc_term_csv('data/doc_term.csv')
    inverted_index = load_inverted_index_csv('data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('data/queries.csv')
    relevance = load_relevance_csv('data/relevance.csv')

    main(doc_term, inverted_index, queries, relevance)
    results = load_all_results()
    for model_name, result in results.items():
        print(f"Model: {model_name}")

def check_results():
    results = load_all_results()
    for model_name, result in results.items():
        print(f"Model: {model_name}")
        for query_id, ranking in result.rankings.items():
            print(f" Query ID: {query_id}, Ranking: {ranking[:5]}")  # Print top 5 results for brevity
            print(f" Precision: {result.metrics.precisions[query_id]}")
            print(f" Reciprocal Rank: {result.metrics.reciprocal_rank[query_id]}")
            print(f" DCG@k: {result.metrics.dcg_at_k[query_id]}")

if __name__ == "__main__":
    # generate_all_results()
    check_results()