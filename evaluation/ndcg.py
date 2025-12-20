 # evaluation/ndcg.py
import math
from evaluation.dcg import dcg_at_k

def ideal_dcg_at_k(ranking, k=20):
    """
    Compute Ideal DCG@k (IDCG@k).
    
    Ideal ranking is achieved by sorting documents by their retrieval scores in descending order.
    Formula: IDCG_k = score_1 + sum(score_i / log2(i)) for i from 2 to k
    
    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        k (int): Cutoff position (default=20)
    
    Returns:
        float: IDCG@k value
    """
    if not ranking:
        return 0.0
    
    # Sort by score in descending order to get ideal ranking
    sorted_ranking = sorted(ranking, key=lambda x: x[1], reverse=True)
    
    idcg = 0.0
    
    for rank, (doc_id, score) in enumerate(sorted_ranking[:k], start=1):
        if rank == 1:  # Position 1
            idcg += score
        else:  # Position 2 to k
            idcg += score / math.log2(rank)
    
    return idcg


def ndcg_at_k(ranking, k=20):
    """
    Compute Normalized Discounted Cumulative Gain at k for a single query.
    
    NDCG@k = DCG@k / IDCG@k
    
    Formula for DCG: DCG_k = score_1 + sum(score_i / log2(i)) for i from 2 to k
    where score_i is the retrieval score of document at position i
    
    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        k (int): Cutoff position (default=20)
    
    Returns:
        float: NDCG@k value (between 0 and 1)
    """
    if not ranking:
        return 0.0
    
    # Calculate DCG@k
    dcg = 0.0
    
    dcg = dcg_at_k(ranking,k)
    
    # Calculate IDCG@k
    idcg = ideal_dcg_at_k(ranking, k)
    
    # Calculate NDCG@k
    if idcg == 0.0:
        return 0.0
    
    ndcg = dcg / idcg
    return min(1.0, max(0.0, ndcg))


def ndcg_at_k_all(model_rankings, k=20):
    """
    Calculate NDCG@k for all queries.
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        k (int): Cutoff position (default=20)
    
    Returns:
        dict: {query_id: ndcg_score} for all queries
    """
    results = {}
    
    for qid, ranking in model_rankings.items():
        ndcg = ndcg_at_k(ranking, k)
        results[qid] = ndcg
    
    return results


def mean_ndcg_at_k(model_rankings, k=20):
    """
    Calculate Mean NDCG@k across all queries.
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        k (int): Cutoff position (default=20)
    
    Returns:
        float: Mean NDCG@k value (between 0 and 1)
    """
    ndcg_scores = ndcg_at_k_all(model_rankings, k)
    
    if not ndcg_scores:
        return 0.0
    
    return sum(ndcg_scores.values()) / len(ndcg_scores)


def ndcg_at_k_first_n_queries(model_rankings, k=20, n=10):
    """
    Calculate NDCG@k for first N queries and return both dict and mean.
    
      Calculate nDCG@20 for queries I1-I10 to compute gain(%).
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        k (int): Cutoff position (default=20)
        n (int): Number of first queries (default=10)
    
    Returns:
        tuple: (ndcg_dict, mean_ndcg)
               - ndcg_dict: {query_id: ndcg_score} for first n queries
               - mean_ndcg: Mean NDCG@k for those n queries
    """
    ndcg_dict = {}
    query_ids = sorted(model_rankings.keys())[:n]
    
    for qid in query_ids:
        ranking = model_rankings[qid]
        ndcg = ndcg_at_k(ranking, k)
        ndcg_dict[qid] = ndcg
    
    mean_ndcg = sum(ndcg_dict.values()) / len(ndcg_dict) if ndcg_dict else 0.0
    
    return ndcg_dict, mean_ndcg