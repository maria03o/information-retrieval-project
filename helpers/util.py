
from evaluation import Metrics
from helpers.save import Result

def get_sub_rankings(rankings, query_ids):
    """
    Extract a sub-dictionary from the rankings for the specified query IDs.

    :param rankings: a dictionary mapping query IDs to values
    :param query_ids: iterable of query IDs to extract
    """
    return {qid: rankings[qid] for qid in query_ids}

def get_sub_metric(metric_dict, query_ids):
    """
    Extract a sub-dictionary from a metric dictionary for the specified query IDs.

    :param metric_dict: a dictionary mapping query IDs to metric values
    :param query_ids: iterable of query IDs to extract
    """
    return {qid: metric_dict[qid] for qid in query_ids}

def get_sub_metrics(metrics, query_ids):
    """
    Extract a sub-dictionary from the metrics for the specified query IDs.

    :param metrics: a Metrics object containing various metric dictionaries
    :param query_ids: iterable of query IDs to extract
    """
    sub_metrics = Metrics()
    sub_metrics.precisions = get_sub_metric(metrics.precisions, query_ids)

    return sub_metrics

def get_sub_results(results, query_ids):
    """
    Apply get_sub_rankings and get_sub_metrics to a Result object.

    :param results: a Result object containing rankings and metrics
    :param query_ids: iterable of query IDs to extract
    :return a Result object with filtered rankings and metrics
    """
    sub_rankings = get_sub_rankings(results.rankings, query_ids)
    sub_metrics = get_sub_metrics(results.metrics, query_ids)
    return Result(rankings=sub_rankings, metrics=sub_metrics)

def get_sub_all_results(all_results, query_ids):
    """
    Apply get_sub_results to results for all models.

    :param all_results: a dictionary mapping model names to Result objects
    :param query_ids: iterable of query IDs to extract

    :return a dictionary mapping model names to filtered Result objects
    """
    sub_all_results = {}
    for model_name, results in all_results.items():
        sub_all_results[model_name] = get_sub_results(results, query_ids)
    return sub_all_results