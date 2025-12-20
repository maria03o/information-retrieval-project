# test_metrics/test_dcg.py
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from evaluation.dcg import dcg_at_k, dcg_at_k_all
from utils import load_relevants, load_model_rankings
from pathlib import Path


def main():
    # Define paths
    rankings_folder = Path(__file__).parent.parent / 'rankings'
    
    # Load relevants
    print("Loading relevant documents...")
    relevants = load_relevants('Projet-RI/data/relevance.csv')
    print(f"✓ Loaded relevants for {len(relevants)} queries\n")
    
    # Load rankings from one model (using BM25 as example)
    model_file = 'bm25.csv'  # You can change this to any of your 11 models
    print(f"Loading rankings from {model_file}...")
    model_rankings = load_model_rankings(rankings_folder / model_file)
    print(f"✓ Loaded rankings for {len(model_rankings)} queries\n")
    
    print("=" * 70)
    print(f"DCG@20 Evaluation for {model_file.replace('.csv', '')}")
    print("=" * 70)
    
    # Test dcg_at_k for the first query
    first_qid = sorted(model_rankings.keys())[0]
    ranking = model_rankings[first_qid]
    relevant_docs = relevants[first_qid]
    
    dcg = dcg_at_k(ranking, relevant_docs, k=20)
    print(f"\nDCG@20 for Query {first_qid}: {dcg:.4f}")
    
    # Show details for first query
    print(f"\nDetails for Query {first_qid}:")
    print(f"  Total relevant docs: {len(relevant_docs)}")
    print(f"  Top 20 retrieved docs:")
    print(f"  {'Rank':<6} {'Doc ID':<10} {'Score':<12} {'Relevant?'}")
    print("  " + "-" * 45)
    
    for rank, (doc_id, score) in enumerate(ranking[:20], start=1):
        is_relevant = "✓" if doc_id in relevant_docs else ""
        print(f"  {rank:<6} {doc_id:<10} {score:<12.4f} {is_relevant}")
    
    # Test dcg_at_k_all for all queries
    print("\n" + "=" * 70)
    print("DCG@20 for all queries:")
    print("=" * 70)
    
    results = dcg_at_k_all(model_rankings, relevants, k=20)
    
    # Display results for all queries
    total_dcg = 0.0
    for qid, dcg_score in results.items():
        print(f"Query {qid}: DCG@20 = {dcg_score:.4f}")
        total_dcg += dcg_score
    
    # Calculate and display mean DCG@20
    mean_dcg = total_dcg / len(results)
    print("\n" + "=" * 70)
    print(f"Mean DCG@20 across all queries: {mean_dcg:.4f}")
    print("=" * 70)
    
    # Show summary statistics
    dcg_values = [dcg for _, dcg in results.items()]
    max_dcg = max(dcg_values)
    min_dcg = min(dcg_values)
    
    print(f"\nSummary Statistics:")
    print(f"  Maximum DCG@20: {max_dcg:.4f}")
    print(f"  Minimum DCG@20: {min_dcg:.4f}")
    print(f"  Average DCG@20: {mean_dcg:.4f}")
    print(f"  Total queries:  {len(results)}")


if __name__ == "__main__":
    main()