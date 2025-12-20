import csv
from collections import defaultdict
    
# Load relevant documents from CSV
def load_relevants(csv_file):
        """
        Load relevant documents from CSV file.
        
        Args:
            csv_file (str): Path to CSV file with columns: query_id, doc_id
        
        Returns:
            dict: {query_id: set of relevant doc_ids}
        """
        relevants = defaultdict(set)
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                query_id = int(row['query_id'])
                doc_id = int(row['doc_id'])
                relevants[query_id].add(doc_id)
        return dict(relevants)
    
    # Load model rankings from CSV
def load_model_rankings(csv_file):
        """
        Load model rankings from CSV file.
        
        Args:
            csv_file (str): Path to CSV file with columns: qid, rank, doc_id, score
        
        Returns:
            dict: {query_id: [(doc_id, score), ...]} sorted by rank
        """
        rankings = defaultdict(list)
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                qid = int(row['qid'])
                doc_id = int(row['doc_id'])
                score = float(row['score'])
                rank = int(row['rank'])
                rankings[qid].append((rank, doc_id, score))
        
        # Sort by rank and return as [(doc_id, score), ...]
        result = {}
        for qid, items in rankings.items():
            items.sort(key=lambda x: x[0])  # Sort by rank
            result[qid] = [(doc_id, score) for _, doc_id, score in items]
        
        return result