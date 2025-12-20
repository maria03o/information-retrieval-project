# TODO: Implement dcg metric functions
import math
def dcg_at_k(ranking, k=20):
    """
    Compute Discounted Cumulative Gain at k for a single query.
    
    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        relevant_docs (set or list): Set or list of relevant document IDs
        k (int): Cutoff position (default=20)
    
    Returns:
        float: DCG@k value
    """
    if not ranking:
        return 0.0
    
    # Calculate DCG@k
    # Formula: score_1 + sum(score_i / log2(i)) for i from 2 to k
    # where i is the rank (1-indexed position)
    dcg = 0.0
    
    for rank, (doc_id, score) in enumerate(ranking[:k], start=1):
        if rank == 1:  # Position 1
            dcg += score
        else:  # Position 2 to k
            dcg += score / math.log2(rank)
    
    return dcg


def dcg_at_k_all(rankings, k=20):
    """
    Calculate DCG@k for all queries.
    
    Args:
        rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        relevant_docs (dict): {query_id: set of relevant doc_ids} for all queries
        k (int): Cutoff position (default=20)
    
    Returns:
        dict: {query_id: dcg_score} for all queries
    """
    results = {}
    
    for qid, ranking in rankings.items():
        dcg = dcg_at_k(ranking,k)
        results[qid] = dcg
    
    return results