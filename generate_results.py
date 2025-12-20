

from copy import deepcopy
from retrieval_models import run_model
from evaluation import all_metrics
from helpers.save import save_all_results, Result, save_inverted_all_results
from helpers.load import load_all_results, load_inverted_all_results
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

def generate_all_results(doc_term, inverted_index, queries, relevance):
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
    return results

def generate_inverted_all_results(all_results, query_ids):
    """
    :return: {metric_name: {query_id: {model_name: metric_value}}}
    """
    empty_query_dict = {qid: {} for qid in query_ids}
    inverted_all_results = {
        "precision": deepcopy(empty_query_dict),
        "reciprocal_rank": deepcopy(empty_query_dict),
        "dcg_at_k": deepcopy(empty_query_dict),
    }

    for model_name, result in all_results.items():
        for query_id in query_ids:
            inverted_all_results["precision"][query_id][model_name] = result.metrics.precisions[query_id]
            inverted_all_results["reciprocal_rank"][query_id][model_name] = result.metrics.reciprocal_rank[query_id]
            inverted_all_results["dcg_at_k"][query_id][model_name] = result.metrics.dcg_at_k[query_id]
    
    save_inverted_all_results(inverted_all_results)
    return inverted_all_results


def check_all_results(all_results):

    for model_name, result in all_results.items():
        print(f"Model: {model_name}")
        for query_id, ranking in result.rankings.items():
            print(f" Query ID: {query_id}, Ranking: {ranking[:5]}")  # Print top 5 results for brevity
            print(f" Precision: {result.metrics.precisions[query_id]}")
            print(f" Reciprocal Rank: {result.metrics.reciprocal_rank[query_id]}")
            print(f" DCG@k: {result.metrics.dcg_at_k[query_id]}")

def check_inverted_all_results(inverted_all_results):
    for metric_name, queries in inverted_all_results.items():
        print(f"Metric: {metric_name}")
        for query_id in list(queries.keys())[:5]:  # Print first 5 queries for brevity
            print(f" Query ID: {query_id}")
            for model_name, value in queries[query_id].items():
                print(f"  Model: {model_name}, Value: {value}")

def main():
    # Load your data here
    doc_term = load_doc_term_csv('data/doc_term.csv')
    inverted_index = load_inverted_index_csv('data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('data/queries.csv')
    relevance = load_relevance_csv('data/relevance.csv')

    generate_all_results(doc_term, inverted_index, queries, relevance)
    all_results = load_all_results()
    generate_inverted_all_results(all_results, queries.keys())
    inverted_all_results = load_inverted_all_results()

    check_all_results(all_results)
    check_inverted_all_results(inverted_all_results)

if __name__ == "__main__":
    # main()
    check_all_results(load_all_results())
    check_inverted_all_results(load_inverted_all_results())