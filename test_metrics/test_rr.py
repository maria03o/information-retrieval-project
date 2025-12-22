# test_metrics/test_rr.py
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from evaluation.rr import reciprocal_rank, reciprocal_rank_all
from utils import load_relevants, load_model_rankings
from pathlib import Path


def main():
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load relevants
    print("Loading relevant documents...")
    relevants = load_relevants('./data/relevance.csv')
    print(f"✓ Loaded relevants for {len(relevants)} queries\n")
    
    # Load rankings from one model (using LSI as example)
    model_file = 'lsi.csv'  # You can change this to any of your 11 models
    print(f"Loading rankings from {model_file}...")
    model_rankings = load_model_rankings(rankings_folder / model_file)
    print(f"✓ Loaded rankings for {len(model_rankings)} queries\n")
    
    print("=" * 70)
    print(f"Reciprocal Rank Evaluation for {model_file.replace('.csv', '')}")
    print("=" * 70)
    
    # Test reciprocal_rank for the first query
    first_qid = sorted(model_rankings.keys())[0]
    ranking = model_rankings[first_qid]
    relevant_docs = relevants[first_qid]
    
    rr = reciprocal_rank(ranking, relevant_docs)
    print(f"\nReciprocal Rank for Query {first_qid}: {rr:.4f}")
    
    # Show details for first query
    print(f"\nDetails for Query {first_qid}:")
    print(f"  Total relevant docs: {len(relevant_docs)}")
    print(f"  Top 10 retrieved docs:")
    print(f"  {'Rank':<6} {'Doc ID':<10} {'Score':<12} {'Relevant?'}")
    print("  " + "-" * 45)
    
    first_relevant_rank = None
    for rank, (doc_id, score) in enumerate(ranking[:10], start=1):
        is_relevant = "✓ FIRST" if doc_id in relevant_docs and first_relevant_rank is None else ("✓" if doc_id in relevant_docs else "")
        if doc_id in relevant_docs and first_relevant_rank is None:
            first_relevant_rank = rank
        print(f"  {rank:<6} {doc_id:<10} {score:<12.4f} {is_relevant}")
    
    if first_relevant_rank:
        print(f"\n  → First relevant document found at rank {first_relevant_rank}")
        print(f"  → RR = 1/{first_relevant_rank} = {rr:.4f}")
    else:
        print(f"\n  → No relevant document found in top 10")
        if rr > 0:
            # Find where it actually is
            for rank, (doc_id, score) in enumerate(ranking, start=1):
                if doc_id in relevant_docs:
                    print(f"  → First relevant document found at rank {rank}")
                    break
    
    # Test reciprocal_rank_all for all queries
    print("\n" + "=" * 70)
    print("Reciprocal Rank for all queries:")
    print("=" * 70)
    
    results = reciprocal_rank_all(model_rankings, relevants)
    print(results)
    # Display results for all queries
    total_rr = 0.0
    for qid, rr_score in results.items():
        print(f"Query {qid}: RR = {rr_score:.4f}")
        total_rr += rr_score
    
    # Calculate and display Mean Reciprocal Rank (MRR)
    mrr = total_rr / len(results)
    print("\n" + "=" * 70)
    print(f"Mean Reciprocal Rank (MRR) across all queries: {mrr:.4f}")
    print("=" * 70)
    
    # Show summary statistics
    rr_values = [rr for _, rr in results.items()]
    max_rr = max(rr_values)
    min_rr = min(rr_values)
    perfect_queries = sum(1 for rr in rr_values if rr == 1.0)
    no_relevant_queries = sum(1 for rr in rr_values if rr == 0.0)
    
    print(f"\nSummary Statistics:")
    print(f"  Maximum RR:           {max_rr:.4f}")
    print(f"  Minimum RR:           {min_rr:.4f}")
    print(f"  Average (MRR):        {mrr:.4f}")
    print(f"  Perfect queries (RR=1.0): {perfect_queries}/{len(results)}")
    print(f"  No relevant found (RR=0.0): {no_relevant_queries}/{len(results)}")
    print(f"  Total queries:        {len(results)}")


if __name__ == "__main__":
    main()