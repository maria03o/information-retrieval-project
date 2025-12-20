POINTWISE_CLASSIFICATION = ""
'''
Pointwise ranking using classification models
'''

from ..base_ranker import BaseRanker
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier


class PointwiseClassification(BaseRanker):
    '''Pointwise approach using classification'''
    
    MODELS = {
        'random_forest': lambda: RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42
        ),
        'logistic': lambda: LogisticRegression(
            max_iter=1000, C=1.0, random_state=42
        ),
        'svc': lambda: SVC(
            kernel='rbf', C=1.0, probability=True, random_state=42
        ),
        'mlp': lambda: MLPClassifier(
            hidden_layer_sizes=(100, 50), max_iter=500, random_state=42
        )
    }
    
    def __init__(self, model_name='random_forest'):
        super().__init__()
        if model_name not in self.MODELS:
            raise ValueError(f"Model must be one of {list(self.MODELS.keys())}")
        
        self.model_name = model_name
        self.model = self.MODELS[model_name]()
    
    def fit(self, X, y, query_ids=None):
        '''Train the classification model'''
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        return self
    
    def predict(self, X):
        '''Return probability of relevance'''
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]
    
    def predict_class(self, X):
        '''Return predicted class (0 or 1)'''
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
