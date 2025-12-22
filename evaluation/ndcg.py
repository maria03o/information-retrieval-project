# evaluation/ndcg.py
import math


def ideal_dcg_at_k(ranking, relevant_docs, k=20):
    """
    Compute Ideal DCG@k (IDCG@k) by reordering ranking based on relevance.
    
    Strategy: 
    1. Place all RELEVANT documents at the TOP (sorted by score, descending)
    2. Place NON-RELEVANT documents below (their contribution is 0)
    3. Calculate DCG: only RELEVANT docs add their scores, NON-RELEVANT contribute 0
    
    Formula: IDCG_k = sum(score_i / log2(i)) for relevant docs only
    
    Args:
        ranking (list of tuples): [(doc_id, score), ...] original ranking
        relevant_docs (set or list): Set of relevant document IDs
        k (int): Cutoff position (default=20)
    
    Returns:
        float: IDCG@k value (sum of scores for relevant docs only, in ideal positions)
    """
    if not ranking or not relevant_docs:
        return 0.0
    
    # Separate relevant and non-relevant documents
    relevant = [(doc_id, score) for doc_id, score in ranking 
                if doc_id in relevant_docs]
    non_relevant = [(doc_id, score) for doc_id, score in ranking 
                    if doc_id not in relevant_docs]
    
    # Sort relevant docs by score (descending) - place best relevant docs first
    relevant_sorted = sorted(relevant, key=lambda x: x[1], reverse=True)
    
    # Ideal ranking: relevant docs first (sorted by score), then non-relevant
    ideal_ranking = relevant_sorted + non_relevant
    
    # Calculate IDCG: only RELEVANT docs contribute their scores
    idcg = 0.0
    
    for rank, (doc_id, score) in enumerate(ideal_ranking[:k], start=1):
        # Only add to IDCG if document is relevant
        if doc_id in relevant_docs:
            if rank == 1:
                idcg += score
            else:
                idcg += score / math.log2(rank)
        # Non-relevant docs contribute 0, so skip them
    
    return idcg


def dcg_at_k(ranking, relevant_docs, k=20):
    """
    Compute DCG@k from ACTUAL ranking using SCORES.
    
    ONLY relevant documents contribute their scores.
    Non-relevant documents contribute 0.
    
    Formula: DCG_k = sum(score_i / log2(i)) for relevant docs only
    
    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        relevant_docs (set or list): Set of relevant document IDs (for reference only)
        k (int): Cutoff position (default=20)
    
    Returns:
        float: DCG@k value (sum of scores for relevant docs only)
    """
    if not ranking:
        return 0.0
    
    # Calculate DCG: only relevant documents contribute their scores
    dcg = 0.0
    
    for rank, (doc_id, score) in enumerate(ranking[:k], start=1):
        # Only add to DCG if document is relevant
        if doc_id in relevant_docs:
            if rank == 1:  # Position 1 (no log division)
                dcg += score
            else:  # Positions 2 to k
                dcg += score / math.log2(rank)
        # Non-relevant docs contribute 0, so skip them
    
    return dcg


def ndcg_at_k(ranking, relevant_docs, k=20):
    """
    Compute Normalized DCG@k using SCORE-BASED approach.
    
    DCG: Uses actual ranking with retrieval scores
    IDCG: Uses reordered ranking (relevant docs at top) with their scores
    NDCG: DCG / IDCG
    
    This measures: "How well did you rank relevant documents 
    compared to placing them at the top?"
    
    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        relevant_docs (set or list): Set of relevant document IDs
        k (int): Cutoff position (default=20)
    
    Returns:
        float: NDCG@k value (between 0 and 1)
    """
    if not ranking or not relevant_docs:
        return 0.0
    
    # Calculate DCG using actual ranking and scores
    dcg = dcg_at_k(ranking, relevant_docs, k)
    
    # Calculate IDCG using reordered ranking (relevant docs at top) and their scores
    idcg = ideal_dcg_at_k(ranking, relevant_docs, k)
    
    # Calculate NDCG
    if idcg == 0.0:
        return 0.0
    
    ndcg = dcg / idcg
    return min(1.0, max(0.0, ndcg))


def ndcg_at_k_all(model_rankings, relevant_docs_per_query, k=20):
    """
    Calculate NDCG@k for all queries using SCORE-BASED approach.
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        relevant_docs_per_query (dict): {query_id: set of relevant doc_ids} for all queries
        k (int): Cutoff position (default=20)
    
    Returns:
        dict: {query_id: ndcg_score} for all queries
    """
    results = {}
    
    for qid, ranking in model_rankings.items():
        relevant_docs = relevant_docs_per_query.get(qid, set())
        ndcg = ndcg_at_k(ranking, relevant_docs, k)
        results[qid] = ndcg
    
    return results


def mean_ndcg_at_k(model_rankings, relevant_docs_per_query, k=20):
    """
    Calculate Mean NDCG@k across all queries using SCORE-BASED approach.
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        relevant_docs_per_query (dict): {query_id: set of relevant doc_ids} for all queries
        k (int): Cutoff position (default=20)
    
    Returns:
        float: Mean NDCG@k value (between 0 and 1)
    """
    ndcg_scores = ndcg_at_k_all(model_rankings, relevant_docs_per_query, k)
    
    if not ndcg_scores:
        return 0.0
    
    return sum(ndcg_scores.values()) / len(ndcg_scores)


def ndcg_at_k_first_n_queries(model_rankings, relevant_docs_per_query, k=20, n=10):
    """
    Calculate NDCG@k for first N queries using SCORE-BASED approach.
    
    For LAB 5: Calculate nDCG@20 for queries I1-I10 to compute gain(%).
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        relevant_docs_per_query (dict): {query_id: set of relevant doc_ids} for all queries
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
        relevant_docs = relevant_docs_per_query.get(qid, set())
        ndcg = ndcg_at_k(ranking, relevant_docs, k)
        ndcg_dict[qid] = ndcg
    
    mean_ndcg = sum(ndcg_dict.values()) / len(ndcg_dict) if ndcg_dict else 0.0
    
    return ndcg_dict, mean_ndcg