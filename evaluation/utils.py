
from evaluation import *

metric_key_to_name = {
    'precision': 'Precision',
    'r_precision': 'R-Precision',
    'precision_at_5': 'Precision at 5',
    'precision_at_10': 'Precision at 10',
    'mean_avg_precision': 'Mean Average Precision',
    'interpolated_mean_avg_precision': 'Interpolated Mean Average Precision',
    'recall': 'Recall',
    'recall_at_k': 'Recall at k',
    'reciprocal_rank': 'Reciprocal Rank',
    'f1_score': 'F1 Score',
    'dcg_at_20': 'DCG at 20',
    'ndcg_at_20': 'NDCG at 20',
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
    metrics['r_precision'] = r_precision_all(rankings, relevant_docs)
    metrics['precision_at_5'] = precision_at_k_all(rankings, relevant_docs, k=5)
    metrics['precision_at_10'] = precision_at_k_all(rankings, relevant_docs, k=10)
    metrics['mean_avg_precision'] = ap_all(rankings, relevant_docs)
    metrics['interpolated_mean_avg_precision'] = interpolated_ap_all(rankings, relevant_docs)
    metrics['recall'] = recall_all(rankings, relevant_docs)
    metrics['recall_at_k'] = recall_at_k_all(rankings, relevant_docs)
    metrics['reciprocal_rank'] = reciprocal_rank_all(rankings, relevant_docs)
    metrics['f1_score'] = f1_score_all(rankings, relevant_docs)
    metrics['dcg_at_20'] = dcg_at_k_all(rankings, k=20)
    metrics['ndcg_at_20'] = ndcg_at_k_all(rankings, relevant_docs, k=20)
    return metrics
