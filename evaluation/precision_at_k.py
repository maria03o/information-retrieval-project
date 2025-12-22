# TODO: Implement precision_at_k metric functions
# def calculate_precision_at_k(retrieved_docs, relevant_docs, k):
#     """
#     Calculate Precision@K
#     P@K = |Retrieved@K ∩ Relevant| / K
    
#     Args:
#         retrieved_docs: ordered list of retrieved document IDs
#         relevant_docs: set of relevant document IDs
#         k: number of top documents to consider
    
#     Returns:
#         float: Precision@K score between 0 and 1
#     """
#     if k == 0:
#         return 0.0
    
#     # Take top K documents
#     top_k = list(retrieved_docs)[:k]
#     relevant_set = set(relevant_docs)
    
#     # Count how many of top K are relevant
#     relevant_in_top_k = sum(1 for doc in top_k if doc in relevant_set)
    
#     precision_at_k = relevant_in_top_k / k
#     return precision_at_k

def precision_at_k(ranking, relevant_docs, k=None):
    """
    Compute Precision@K for a single query.

    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        relevant_docs (set or list): relevant document IDs
        k (int, optional): cutoff (K). If None, full ranking is used.

    Returns:
        float: Precision@K value
    """

    if not ranking:
        return 0.0

    if k is None:
        retrieved_docs = [doc_id for doc_id, _ in ranking]
        k = len(retrieved_docs)
    else:
        retrieved_docs = [doc_id for doc_id, _ in ranking[:k]]

    relevant_docs = set(relevant_docs)

    if k == 0:
        return 0.0

    rel_ret = sum(1 for doc_id in retrieved_docs if doc_id in relevant_docs)

    return rel_ret / k


def precision_at_k_all(rankings, relevance, k=None):
    """
    Compute Precision@K for all queries.

    Args:
        rankings (dict): {qid: [(doc_id, score), ...]}
        relevance (dict): {qid: set of relevant doc_ids}
        k (int, optional): cutoff

    Returns:
        dict: {qid: precision_value}
    """

    results = {}

    for qid, ranking in rankings.items():
        rel_docs = relevance.get(qid, set())
        results[qid] = precision_at_k(ranking, rel_docs, k)

    return results



