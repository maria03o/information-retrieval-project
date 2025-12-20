
from evaluation import *

metric_key_to_name = {
    'precision': 'Precision',
    'reciprocal_rank': 'Reciprocal Rank',
    'dcg_at_k': 'DCG at k',
}
metric_name_to_key = {v: k for k, v in metric_key_to_name.items()}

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
    sub_metrics = { metric: get_sub_metric(metrics[metric], query_ids) for metric in metric_key_to_name }
    return sub_metrics
    

def all_metrics(rankings, relevant_docs):
    metrics = {}
    metrics['precision'] = precision_all(rankings, relevant_docs)
    metrics['reciprocal_rank'] = reciprocal_rank_all(rankings, relevant_docs)
    metrics['dcg_at_k'] = dcg_at_k_all(rankings, relevant_docs)

    return metrics

