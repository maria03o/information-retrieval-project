from .config_base import *
import os

# Pointwise-specific directories
POINTWISE_MODELS_DIR = os.path.join(RESULTS_DIR, 'models', 'pointwise')
POINTWISE_METRICS_DIR = os.path.join(RESULTS_DIR, 'metrics')

# Dataset parameters
NEGATIVE_SAMPLING_RATIO = 10  # Number of non-relevant docs per relevant doc

# Model hyperparameters
REGRESSION_PARAMS = {
    'gradient_boosting': {
        'n_estimators': 100,
        'max_depth': 5,
        'learning_rate': 0.1
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 10
    },
    'ridge': {
        'alpha': 1.0
    },
    'lasso': {
        'alpha': 0.1
    }
}

CLASSIFICATION_PARAMS = {
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 10
    },
    'logistic': {
        'max_iter': 1000,
        'C': 1.0
    }
}

ORDINAL_PARAMS = {
    'ridge': {
        'alpha': 1.0
    },
    'lasso': {
        'alpha': 0.1
    }
}

# Create directories
os.makedirs(POINTWISE_MODELS_DIR, exist_ok=True)
os.makedirs(POINTWISE_METRICS_DIR, exist_ok=True)