
from evaluation.utils import get_sub_metrics
from helpers.save import Result

def get_sub_rankings(rankings, query_ids):
    """
    Extract a sub-dictionary from the rankings for the specified query IDs.

    :param rankings: a dictionary mapping query IDs to values
    :param query_ids: iterable of query IDs to extract
    :return: a dictionary with only the specified query IDs
    """
    return {qid: rankings[qid] for qid in query_ids}

def get_sub_results(results, query_ids):
    """
    Apply get_sub_rankings and get_sub_metrics to a Result object.

    :param results: a Result object containing rankings and metrics
    :param query_ids: iterable of query IDs to extract
    :return: a Result object with filtered rankings and metrics
    """
    sub_rankings = get_sub_rankings(results.rankings, query_ids)
    sub_metrics = get_sub_metrics(results.metrics, query_ids)
    return Result(rankings=sub_rankings, metrics=sub_metrics)

def get_sub_all_results(all_results, query_ids):
    """
    Apply get_sub_results to results for all models.

    :param all_results: (dict) {model_name: Result object}
    :param query_ids: iterable of query IDs to extract

    :return: (dict) {model_name: filtered Result object}
    """
    sub_all_results = {}
    for model_name, results in all_results.items():
        sub_all_results[model_name] = get_sub_results(results, query_ids)
    return sub_all_results

def get_sub_inverted_all_results(inverted_all_results, query_ids):
    """
    Apply get_sub_results to inverted results for all metrics.

    :param inverted_all_results: (dict) {metric_name: {query_id: {model_name: metric_value}}}
    :param query_ids: iterable of query IDs to extract
    :return a dictionary mapping metric names to filtered results
    """
    sub_inverted_all_results = {}
    for metric_name, metric_dict in inverted_all_results.items():
        sub_metric_dict = {qid: metric_dict[qid] for qid in query_ids}
        sub_inverted_all_results[metric_name] = sub_metric_dict
    return sub_inverted_all_results

def get_sub_relevance(relevance, query_ids):
    """
    Extract a sub-dictionary from the relevance judgments for the specified query IDs.

    :param relevance: (dict) {query_id: {doc_ids}}
    :param query_ids: iterable of query IDs to extract
    :return: (dict) {query_id: {doc_ids}} with only the specified query IDs
    """
    return {qid: relevance[qid] for qid in query_ids}