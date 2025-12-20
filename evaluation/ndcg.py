import math


def dcg_at_k(ranking, docs_rsv, k=20):
    """
    Compute DCG@k using course formula:
    DCG_k = rel_1 + sum(rel_i / log2(i)) for i=2 to k
    
    where:
    - rel_i = RSV value if doc is relevant, else 0
    - Position 1: rel_1 (direct, no log division)
    - Positions 2 to k: rel_i / log2(i)
    
    Args:
        ranking: list of doc_ids in ranked order
        docs_rsv: {doc_id: rsv_score, ...}
        k: cutoff position (default=20)
    
    Returns:
        float: DCG@k value
    """
    if not ranking:
        return 0.0
    
    # Handle both list and list of tuples format
    ranked_doc_ids = [doc_id for doc_id, _ in ranking] if isinstance(ranking[0], tuple) else ranking
    
    dcg = 0.0
    
    # Position 1 (special case: no log division)
    if len(ranked_doc_ids) >= 1:
        rel_1 = docs_rsv.get(ranked_doc_ids[0], 0.0)
        dcg += rel_1
    
    # Positions 2 to k
    for i in range(2, min(k + 1, len(ranked_doc_ids) + 1)):
        doc_id = ranked_doc_ids[i - 1]
        rel_i = docs_rsv.get(doc_id, 0.0)
        gain = rel_i / math.log2(i)
        dcg += gain
    
    return dcg


def dcg_at_k_all(model_rankings, relevants, k=20):
    """
    Calculate DCG@k for all queries.
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        relevants (dict): {query_id: {doc_id: rsv_score, ...}} for all queries
        k (int): Cutoff position (default=20)
    
    Returns:
        dict: {query_id: dcg_score} for all queries
    """
    results = {}
    
    for qid in sorted(model_rankings.keys()):
        if qid in relevants:
            ranking = model_rankings[qid]
            docs_rsv = relevants[qid]
            dcg = dcg_at_k(ranking, docs_rsv, k)
            results[qid] = dcg
    
    return results


def ideal_dcg_at_k(docs_rsv, k=20):
    """
    Compute Ideal DCG@k (IDCG@k).
    
    Sort RSV values in descending order (best relevance first)
    and apply DCG formula to ideal ranking.
    
    Formula: IDCG_k = rel_1 + sum(rel_i / log2(i)) for i=2 to k
    where docs are sorted by RSV descending
    
    Args:
        docs_rsv: {doc_id: rsv_score, ...}
        k: cutoff position (default=20)
    
    Returns:
        float: IDCG@k value
    """
    if not docs_rsv:
        return 0.0
    
    # Sort RSV values in descending order (best relevance first)
    sorted_rsv = sorted(docs_rsv.values(), reverse=True)
    
    idcg = 0.0
    
    # Position 1
    if len(sorted_rsv) >= 1:
        idcg += sorted_rsv[0]
    
    # Positions 2 to k
    for i in range(2, min(k + 1, len(sorted_rsv) + 1)):
        rel_i = sorted_rsv[i - 1]
        gain = rel_i / math.log2(i)
        idcg += gain
    
    return idcg


def ndcg_at_k(ranking, docs_rsv, k=20):
    """
    Compute Normalized DCG@k.
    
    NDCG@k = DCG@k / IDCG@k
    
    Result is always between 0 and 1:
    - 1.0 = perfect ranking (all relevant docs perfectly ordered)
    - 0.0 = worst ranking (no relevant docs in top k)
    
    Args:
        ranking: list of doc_ids in ranked order
        docs_rsv: {doc_id: rsv_score, ...}
        k: cutoff position (default=20)
    
    Returns:
        float: NDCG@k value (between 0 and 1)
    """
    if not ranking or not docs_rsv:
        return 0.0
    
    dcg = dcg_at_k(ranking, docs_rsv, k)
    idcg = ideal_dcg_at_k(docs_rsv, k)
    
    if idcg == 0.0:
        return 0.0
    
    ndcg = dcg / idcg
    return min(1.0, max(0.0, ndcg))


def ndcg_at_k_all(model_rankings, relevants, k=20):
    """
    Calculate NDCG@k for all queries.
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        relevants (dict): {query_id: {doc_id: rsv_score, ...}} for all queries
        k (int): Cutoff position (default=20)
    
    Returns:
        dict: {query_id: ndcg_score} for all queries
    """
    results = {}
    
    for qid in sorted(model_rankings.keys()):
        if qid in relevants:
            ranking = model_rankings[qid]
            docs_rsv = relevants[qid]
            ndcg = ndcg_at_k(ranking, docs_rsv, k)
            results[qid] = ndcg
    
    return results


def mean_ndcg_at_k(model_rankings, relevants, k=20):
    """
    Calculate Mean NDCG@k across all queries.
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        relevants (dict): {query_id: {doc_id: rsv_score, ...}} for all queries
        k (int): Cutoff position (default=20)
    
    Returns:
        float: Mean NDCG@k value (between 0 and 1)
    """
    ndcg_scores = ndcg_at_k_all(model_rankings, relevants, k)
    
    if not ndcg_scores:
        return 0.0
    
    return sum(ndcg_scores.values()) / len(ndcg_scores)


def ndcg_at_k_first_n_queries(model_rankings, relevants, k=20, n=10):
    """
    Calculate NDCG@k for the first N queries.
    
    For LAB 5: Calculate nDCG@20 for queries I1-I10 to compute gain(%).
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        relevants (dict): {query_id: {doc_id: rsv_score, ...}} for all queries
        k (int): Cutoff position (default=20)
        n (int): Number of first queries to consider (default=10)
    
    Returns:
        tuple: (ndcg_dict, mean_ndcg)
               - ndcg_dict: {query_id: ndcg_score} for first n queries
               - mean_ndcg: Mean NDCG@k for those n queries
    """
    ndcg_dict = {}
    query_ids = sorted(model_rankings.keys())[:n]
    
    for qid in query_ids:
        if qid in relevants:
            ranking = model_rankings[qid]
            docs_rsv = relevants[qid]
            ndcg = ndcg_at_k(ranking, docs_rsv, k)
            ndcg_dict[qid] = ndcg
    
    mean_ndcg = sum(ndcg_dict.values()) / len(ndcg_dict) if ndcg_dict else 0.0
    
    return ndcg_dict, mean_ndcg


# ============================================================================
# DEMONSTRATION WITH COURSE EXAMPLE
# ============================================================================

def print_dcg_detailed(ranking, docs_rsv, k=20):
    """Print detailed DCG calculation step by step."""
    print("\nDetailed DCG Calculation:")
    print("-" * 80)
    
    ranked_doc_ids = [doc_id for doc_id, _ in ranking] if isinstance(ranking[0], tuple) else ranking
    
    cumulative = 0.0
    
    # Position 1
    if len(ranked_doc_ids) >= 1:
        rel_1 = docs_rsv.get(ranked_doc_ids[0], 0.0)
        cumulative += rel_1
        print(f"Position 1: {ranked_doc_ids[0]:4s} → rel = {rel_1:.1f} → Gain = {rel_1:.4f} → Cumulative = {cumulative:.4f}")
    
    # Positions 2 to k
    for i in range(2, min(k + 1, len(ranked_doc_ids) + 1)):
        doc_id = ranked_doc_ids[i - 1]
        rel_i = docs_rsv.get(doc_id, 0.0)
        log_i = math.log2(i)
        gain = rel_i / log_i
        cumulative += gain
        print(f"Position {i}: {doc_id:4s} → rel = {rel_i:.1f} / log2({i}) = {rel_i:.1f} / {log_i:.4f} = {gain:.4f} → Cumulative = {cumulative:.4f}")
    
    print("-" * 80)
    return cumulative


def print_ideal_dcg_detailed(docs_rsv, k=20):
    """Print detailed IDCG calculation step by step."""
    print("\nIdeal Ranking (sorted by RSV descending):")
    print("-" * 80)
    
    sorted_docs = sorted(docs_rsv.items(), key=lambda x: x[1], reverse=True)
    cumulative = 0.0
    
    # Position 1
    if len(sorted_docs) >= 1:
        doc_id, rel_1 = sorted_docs[0]
        cumulative += rel_1
        print(f"Position 1: {doc_id:4s} → rel = {rel_1:.1f} → Gain = {rel_1:.4f} → Cumulative = {cumulative:.4f}")
    
    # Positions 2 to k
    for i in range(2, min(k + 1, len(sorted_docs) + 1)):
        doc_id, rel_i = sorted_docs[i - 1]
        log_i = math.log2(i)
        gain = rel_i / log_i
        cumulative += gain
        print(f"Position {i}: {doc_id:4s} → rel = {rel_i:.1f} / log2({i}) = {rel_i:.1f} / {log_i:.4f} = {gain:.4f} → Cumulative = {cumulative:.4f}")
    
    print("-" * 80)
    return cumulative


def main():
    print("=" * 80)
    print("DCG & NDCG CALCULATION - COURSE EXAMPLE")
    print("=" * 80)
    
    # Course example
    ranking = ['d1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'd8', 'd9', 'd10']
    
    docs_rsv = {
        'd1': 0.3,
        'd2': 0.2,
        'd3': 0.3,
        'd6': 0.4,
        'd7': 0.5,
        'd9': 0.3
    }
    
    print("\nCourse Example:")
    print("Ranking from system A: d1, d2, d3, d4, d5, d6, d7, d8, d9, d10")
    print("RSV (Relevance) scores:")
    print("  rsv(d1) = 0.3")
    print("  rsv(d2) = 0.2")
    print("  rsv(d3) = 0.3")
    print("  rsv(d6) = 0.4")
    print("  rsv(d7) = 0.5")
    print("  rsv(d9) = 0.3")
    print("  All others = 0")
    
    # ========================================================================
    # QUESTION 1: Calculate DCG₁₀
    # ========================================================================
    print("\n" + "=" * 80)
    print("QUESTION 1: Calculate DCG₁₀")
    print("=" * 80)
    print("\nFormula: DCG_k = rel_1 + sum(rel_i / log2(i)) for i=2 to k")
    
    dcg_10 = print_dcg_detailed(ranking, docs_rsv, k=10)
    print(f"\n✓ DCG₁₀ = {dcg_10:.4f} ≈ {dcg_10:.2f}")
    
    # ========================================================================
    # QUESTION 2: Calculate IDCG₁₀
    # ========================================================================
    print("\n" + "=" * 80)
    print("QUESTION 2: Best possible DCG (Ideal DCG₁₀)")
    print("=" * 80)
    
    idcg_10 = print_ideal_dcg_detailed(docs_rsv, k=10)
    print(f"\n✓ IDCG₁₀ = {idcg_10:.4f} ≈ {idcg_10:.2f}")
    
    # ========================================================================
    # NDCG CALCULATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("NDCG₁₀ CALCULATION")
    print("=" * 80)
    
    ndcg_10 = ndcg_at_k(ranking, docs_rsv, k=10)
    
    print(f"\nNDCG₁₀ = DCG₁₀ / IDCG₁₀")
    print(f"NDCG₁₀ = {dcg_10:.4f} / {idcg_10:.4f}")
    print(f"NDCG₁₀ = {ndcg_10:.4f}")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"""
Question 1: DCG₁₀ for actual ranking
  DCG₁₀ = {dcg_10:.4f} ✓

Question 2: Best possible DCG₁₀ (ideal ranking)
  IDCG₁₀ = {idcg_10:.4f} ✓

NDCG₁₀ Normalization
  NDCG₁₀ = {dcg_10:.4f} / {idcg_10:.4f} = {ndcg_10:.4f}
  
Interpretation:
  - NDCG ranges from 0 to 1
  - {ndcg_10:.4f} means the system achieves {ndcg_10*100:.1f}% of ideal performance
  - 1.0 would mean perfect ranking
""")
    
    # ========================================================================
    # MULTIPLE QUERIES EXAMPLE
    # ========================================================================
    print("\n" + "=" * 80)
    print("EXAMPLE: MULTIPLE QUERIES")
    print("=" * 80)
    
    model_rankings = {
        'I1': [('d1', 0.8), ('d2', 0.75), ('d3', 0.7), ('d6', 0.65), ('d7', 0.6)],
        'I2': [('d5', 0.85), ('d1', 0.8), ('d9', 0.75), ('d3', 0.7)],
        'I3': [('d7', 0.9), ('d6', 0.85), ('d2', 0.8), ('d1', 0.75)]
    }
    
    relevants = {
        'I1': {'d1': 0.3, 'd2': 0.2, 'd3': 0.3, 'd6': 0.4, 'd7': 0.5, 'd9': 0.3},
        'I2': {'d1': 0.5, 'd3': 0.4, 'd5': 0.6, 'd9': 0.3},
        'I3': {'d2': 0.4, 'd6': 0.5, 'd7': 0.6}
    }
    
    print("\nCalculating nDCG@20 for multiple queries:")
    ndcg_dict = ndcg_at_k_all(model_rankings, relevants, k=20)
    mean_ndcg = mean_ndcg_at_k(model_rankings, relevants, k=20)
    
    print(f"\n{'Query':<10} {'nDCG@20':<15}")
    print("-" * 25)
    for qid, ndcg in sorted(ndcg_dict.items()):
        print(f"{qid:<10} {ndcg:<15.4f}")
    
    print("-" * 25)
    print(f"{'Mean nDCG@20':<10} {mean_ndcg:<15.4f}")
    
    # ========================================================================
    # GAIN CALCULATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("EXAMPLE: GAIN (%) CALCULATION")
    print("=" * 80)
    
    # Simulate two systems
    system_a_ndcg = 0.750
    system_b_ndcg = 0.620
    
    gain = ((system_a_ndcg - system_b_ndcg) / system_b_ndcg) * 100
    
    print(f"\nSystem A nDCG@20: {system_a_ndcg:.4f}")
    print(f"System B nDCG@20: {system_b_ndcg:.4f}")
    print(f"\nGain(%) = (A - B) / B × 100")
    print(f"Gain(%) = ({system_a_ndcg:.4f} - {system_b_ndcg:.4f}) / {system_b_ndcg:.4f} × 100")
    print(f"Gain(%) = {gain:.2f}%")
    
    if gain >= 5:
        print(f"✓ System A is significantly better (gain >= 5%)")
    elif gain <= -5:
        print(f"✗ System B is significantly better (gain <= -5%)")
    else:
        print(f"≈ No significant difference (gain < 5%)")


if __name__ == "__main__":
    main()