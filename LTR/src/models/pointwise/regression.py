from ..base_ranker import BaseRanker
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
class PointwiseRegression(BaseRanker):
    '''Pointwise approach using regression'''
    
    MODELS = {
        'gradient_boosting': lambda: GradientBoostingRegressor(
            n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
        ),
        'random_forest': lambda: RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42
        ),
        'ridge': lambda: Ridge(alpha=1.0, random_state=42),
        'lasso': lambda: Lasso(alpha=0.1, random_state=42),
        'elastic_net': lambda: ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
        'svr': lambda: SVR(kernel='rbf', C=1.0),
        'mlp': lambda: MLPRegressor(
            hidden_layer_sizes=(100, 50), max_iter=500, random_state=42
        )
    }
    
    def __init__(self, model_name='gradient_boosting'):
        super().__init__()
        if model_name not in self.MODELS:
            raise ValueError(f"Model must be one of {list(self.MODELS.keys())}")
        
        self.model_name = model_name
        self.model = self.MODELS[model_name]()
    
    def fit(self, X, y, query_ids=None):
        '''Train the regression model'''
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        return self
    
    def predict(self, X):
        '''Predict relevance scores'''
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)