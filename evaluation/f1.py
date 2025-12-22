# TODO: Implement f1 metric functions
# def f1_score(precision, recall):
#     """
#     Compute F1-Score for a single query.

#     Args:
#         precision (float)
#         recall (float)

#     Returns:
#         float: F1-Score value
#     """
#     if precision + recall == 0:
#         return 0.0

#     return 2 * (precision * recall) / (precision + recall)


# def f1_score_all(precisions, recalls):
#     """
#     Compute F1-Score for all queries.

#     Args:
#         precisions (dict): {query_id: precision_value}
#         recalls (dict): {query_id: recall_value}

#     Returns:
#         dict: {query_id: f1_score_value}
#     """
#     f1_scores = {}

#     for qid in precisions.keys():
#         p = precisions.get(qid, 0.0)
#         r = recalls.get(qid, 0.0)
#         f1_scores[qid] = f1_score(p, r)

#     return f1_scores

from . import precision, recall, precision_all, recall_all


def f1_score(ranking, relevant_docs):
    """
    Compute F1-score for a single query.

    Args:
        ranking (list): [(doc_id, score), ...]
        relevant_docs (set or list)

    Returns:
        float: F1-score
    """

    p = precision(ranking, relevant_docs)
    r = recall(ranking, relevant_docs)

    if p + r == 0:
        return 0.0

    return 2 * (p * r) / (p + r)


def f1_score_all(rankings, relevant_docs):
    """
    Compute mean F1-score over all queries.

    Args:
        rankings (dict): {qid: [(doc_id, score), ...]}
        relevant_docs (dict): {qid: set of relevant doc_ids}

    Returns:
        dict: {query_id: f1_value}
    """

    results = {}

    for qid, ranking in rankings.items():
        rel_docs = relevant_docs.get(qid, set())
        f1 = f1_score(ranking, rel_docs)
        results[qid] = f1

    return results
