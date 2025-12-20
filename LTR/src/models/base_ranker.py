from abc import ABC, abstractmethod
from sklearn.preprocessing import StandardScaler
import numpy as np


class BaseRanker(ABC):
    '''Abstract base class for all rankers'''
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    @abstractmethod
    def fit(self, X, y, query_ids=None):
        '''Train the ranking model'''
        pass
    
    @abstractmethod
    def predict(self, X):
        '''Predict relevance scores'''
        pass
    
    def get_feature_importance(self):
        '''Get feature importance if available'''
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            if len(self.model.coef_.shape) > 1:
                return np.abs(self.model.coef_[0])
            return np.abs(self.model.coef_)
        return None
    
    def rank_documents(self, X, query_ids):
        '''Rank documents for each query'''
        scores = self.predict(X)
        rankings = {}
        
        for qid in np.unique(query_ids):
            mask = query_ids == qid
            doc_indices = np.where(mask)[0]
            doc_scores = scores[mask]
            ranked_indices = doc_indices[np.argsort(-doc_scores)]
            rankings[qid] = ranked_indices
        
        return rankings