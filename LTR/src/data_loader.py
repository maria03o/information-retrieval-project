import pandas as pd
from collections import defaultdict


class MedlineDataLoader:
    '''Load and process MEDLINE preprocessed data'''
    
    def __init__(self, doc_term_path, inverted_index_path, queries_path, relevance_path):
        print("Loading MEDLINE data...")
        self.doc_term = pd.read_csv(doc_term_path)
        self.inverted_index = pd.read_csv(inverted_index_path)
        self.queries = pd.read_csv(queries_path)
        self.relevance = pd.read_csv(relevance_path)
        
        print(f"✓ Loaded {len(self.doc_term['doc_id'].unique())} documents")
        print(f"✓ Loaded {len(self.queries)} queries")
        print(f"✓ Loaded {len(self.relevance)} relevance judgments")
        
        self._build_indices()
    
    def _build_indices(self):
        '''Build efficient lookup structures'''
        # Document-term matrix
        self.doc_terms = defaultdict(dict)
        for _, row in self.doc_term.iterrows():
            self.doc_terms[row['doc_id']][row['term']] = {
                'tf': row['tf'],
                'tfidf': row['tfidf']
            }
        
        # Inverted index
        self.inv_index = defaultdict(dict)
        for _, row in self.inverted_index.iterrows():
            self.inv_index[row['term']][row['doc_id']] = {
                'tf': row['tf'],
                'tfidf': row['tfidf']
            }
        
        # Query terms
        self.query_terms = {}
        for _, row in self.queries.iterrows():
            terms = row['terms'].split() if isinstance(row['terms'], str) else []
            self.query_terms[row['query_id']] = terms
        
        # Relevance judgments
        self.qrels = defaultdict(set)
        for _, row in self.relevance.iterrows():
            self.qrels[row['query_id']].add(row['doc_id'])
    
    def get_all_doc_ids(self):
        return list(self.doc_term['doc_id'].unique())
    
    def get_query_ids(self):
        return list(self.queries['query_id'].unique())