POINTWISE_ORDINAL = ""
'''
Pointwise ranking using ordinal regression
'''

import numpy as np
from ..base_ranker import BaseRanker
from sklearn.linear_model import Ridge, Lasso, ElasticNet


class PointwiseOrdinal(BaseRanker):
    '''Pointwise approach using ordinal regression'''
    
    def __init__(self, model_type='ridge'):
        super().__init__()
        self.model_type = model_type
        
        if model_type == 'ridge':
            self.model = Ridge(alpha=1.0, random_state=42)
        elif model_type == 'lasso':
            self.model = Lasso(alpha=0.1, random_state=42)
        elif model_type == 'elastic_net':
            self.model = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42)
        else:
            raise ValueError("model_type must be 'ridge', 'lasso', or 'elastic_net'")
    
    def fit(self, X, y, query_ids=None):
        '''Train ordinal regression model'''
        X_scaled = self.scaler.fit_transform(X)
        # Treat relevance labels as ordinal (ordered categories)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        return self
    
    def predict(self, X):
        '''Predict relevance scores'''
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        # Clip predictions to [0, 1] range for binary relevance
        return np.clip(predictions, 0, 1)

