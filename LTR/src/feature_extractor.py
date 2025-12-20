import numpy as np
from collections import defaultdict


class FeatureExtractor:
    '''Extract ranking features for query-document pairs'''
    
    def __init__(self, data_loader, k1=1.5, b=0.75):
        self.data = data_loader
        self.all_docs = self.data.get_all_doc_ids()
        self.k1 = k1
        self.b = b
        
        self.doc_lengths = {}
        self.avg_doc_length = 0
        self._compute_doc_stats()
    
    def _compute_doc_stats(self):
        '''Compute document statistics'''
        total_length = 0
        for doc_id in self.all_docs:
            doc_length = sum(info['tf'] for info in self.data.doc_terms[doc_id].values())
            self.doc_lengths[doc_id] = doc_length
            total_length += doc_length
        
        self.avg_doc_length = total_length / len(self.all_docs) if self.all_docs else 1
    
    def extract_features(self, query_id, doc_id):
        '''
        Extract comprehensive feature vector
        
        Returns 12 features:
        1-3: TF-IDF statistics (sum, max, avg)
        4: Query term coverage
        5: BM25 score
        6: Cosine similarity
        7-8: Query and document length
        9: Matching terms count
        10: IDF-weighted coverage
        11-12: TF-IDF variance and min
        '''
        query_terms = self.data.query_terms.get(query_id, [])
        doc_terms_dict = self.data.doc_terms.get(doc_id, {})
        
        if not query_terms:
            return np.zeros(12)
        
        # Collect TF-IDF scores
        tfidf_scores = []
        matching_terms = 0
        
        for term in query_terms:
            if term in doc_terms_dict:
                tfidf_scores.append(doc_terms_dict[term]['tfidf'])
                matching_terms += 1
            else:
                tfidf_scores.append(0)
        
        # Feature 1-3: TF-IDF statistics
        tfidf_sum = sum(tfidf_scores)
        tfidf_max = max(tfidf_scores) if tfidf_scores else 0
        tfidf_avg = tfidf_sum / len(tfidf_scores) if tfidf_scores else 0
        
        # Additional TF-IDF stats
        matching_scores = [s for s in tfidf_scores if s > 0]
        tfidf_variance = np.var(tfidf_scores) if len(tfidf_scores) > 1 else 0
        tfidf_min_matching = min(matching_scores) if matching_scores else 0
        
        # Feature 4: Query coverage
        query_coverage = matching_terms / len(query_terms) if query_terms else 0
        
        # Feature 5: BM25 score
        bm25_score = self._compute_bm25(query_terms, doc_id)
        
        # Feature 6: Cosine similarity
        cosine_sim = self._compute_cosine_similarity(query_terms, doc_id)
        
        # Feature 7-8: Length features
        query_length = len(query_terms)
        doc_length = self.doc_lengths.get(doc_id, 0) / self.avg_doc_length
        
        # Feature 9: Matching count
        matching_count = matching_terms
        
        # Feature 10: IDF-weighted coverage
        idf_weighted_coverage = self._compute_idf_weighted_coverage(query_terms, doc_id)
        
        return np.array([
            tfidf_sum, tfidf_max, tfidf_avg, query_coverage,
            bm25_score, cosine_sim, query_length, doc_length,
            matching_count, idf_weighted_coverage,
            tfidf_variance, tfidf_min_matching
        ])
    
    def _compute_bm25(self, query_terms, doc_id):
        '''Compute BM25 score'''
        doc_length = self.doc_lengths.get(doc_id, 0)
        doc_terms_dict = self.data.doc_terms.get(doc_id, {})
        
        score = 0
        N = len(self.all_docs)
        
        for term in query_terms:
            if term not in doc_terms_dict:
                continue
            
            tf = doc_terms_dict[term]['tf']
            df = len(self.data.inv_index.get(term, {}))
            idf = np.log((N - df + 0.5) / (df + 0.5) + 1.0)
            
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / self.avg_doc_length))
            
            score += idf * (numerator / denominator)
        
        return score
    
    def _compute_cosine_similarity(self, query_terms, doc_id):
        '''Compute cosine similarity'''
        doc_terms_dict = self.data.doc_terms.get(doc_id, {})
        
        query_vec = []
        doc_vec = []
        
        for term in query_terms:
            df = len(self.data.inv_index.get(term, {}))
            idf = np.log(len(self.all_docs) / (df + 1)) if df > 0 else 0
            query_vec.append(idf)
            
            if term in doc_terms_dict:
                doc_vec.append(doc_terms_dict[term]['tfidf'])
            else:
                doc_vec.append(0)
        
        query_vec = np.array(query_vec)
        doc_vec = np.array(doc_vec)
        
        query_norm = np.linalg.norm(query_vec)
        doc_norm = np.linalg.norm(doc_vec)
        
        if query_norm == 0 or doc_norm == 0:
            return 0
        
        return np.dot(query_vec, doc_vec) / (query_norm * doc_norm)
    
    def _compute_idf_weighted_coverage(self, query_terms, doc_id):
        '''Compute IDF-weighted query coverage'''
        doc_terms_dict = self.data.doc_terms.get(doc_id, {})
        
        total_idf = 0
        matched_idf = 0
        
        for term in query_terms:
            df = len(self.data.inv_index.get(term, {}))
            idf = np.log(len(self.all_docs) / (df + 1)) if df > 0 else 0
            total_idf += idf
            
            if term in doc_terms_dict:
                matched_idf += idf
        
        return matched_idf / total_idf if total_idf > 0 else 0