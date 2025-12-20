import numpy as np
from sklearn.metrics import ndcg_score, mean_squared_error, accuracy_score, f1_score


def compute_ndcg(y_true, y_pred, query_ids, k=10):
    '''Compute NDCG@k'''
    ndcg_scores = []
    
    for qid in np.unique(query_ids):
        mask = query_ids == qid
        true_relevance = y_true[mask]
        pred_scores = y_pred[mask]
        
        if len(true_relevance) == 0:
            continue
        
        ndcg = ndcg_score(
            true_relevance.reshape(1, -1),
            pred_scores.reshape(1, -1),
            k=min(k, len(true_relevance))
        )
        ndcg_scores.append(ndcg)
    
    return np.mean(ndcg_scores) if ndcg_scores else 0


def compute_map(y_true, y_pred, query_ids):
    '''Compute Mean Average Precision'''
    ap_scores = []
    
    for qid in np.unique(query_ids):
        mask = query_ids == qid
        true_relevance = y_true[mask]
        pred_scores = y_pred[mask]
        
        sorted_indices = np.argsort(-pred_scores)
        sorted_relevance = true_relevance[sorted_indices]
        
        num_relevant = np.sum(sorted_relevance)
        if num_relevant == 0:
            continue
        
        precision_sum = 0
        num_relevant_seen = 0
        
        for i, rel in enumerate(sorted_relevance):
            if rel == 1:
                num_relevant_seen += 1
                precision_at_i = num_relevant_seen / (i + 1)
                precision_sum += precision_at_i
        
        ap = precision_sum / num_relevant
        ap_scores.append(ap)
    
    return np.mean(ap_scores) if ap_scores else 0


def compute_precision_at_k(y_true, y_pred, query_ids, k=5):
    '''Compute Precision@k'''
    precision_scores = []
    
    for qid in np.unique(query_ids):
        mask = query_ids == qid
        true_relevance = y_true[mask]
        pred_scores = y_pred[mask]
        
        sorted_indices = np.argsort(-pred_scores)
        top_k_relevance = true_relevance[sorted_indices[:k]]
        
        precision = np.sum(top_k_relevance) / k
        precision_scores.append(precision)
    
    return np.mean(precision_scores) if precision_scores else 0


def evaluate_model(model, X_test, y_test, qid_test, model_name="Model"):
    '''
    Comprehensive evaluation of a ranking model
    
    Returns:
        Dictionary with all evaluation metrics
    '''
    print(f"\\n{'='*70}")
    print(f"{model_name}")
    print(f"{'='*70}")
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Ranking metrics
    results = {
        'ndcg5': compute_ndcg(y_test, y_pred, qid_test, k=5),
        'ndcg10': compute_ndcg(y_test, y_pred, qid_test, k=10),
        'map': compute_map(y_test, y_pred, qid_test),
        'p5': compute_precision_at_k(y_test, y_pred, qid_test, k=5),
        'p10': compute_precision_at_k(y_test, y_pred, qid_test, k=10)
    }
    
    print(f"NDCG@5:       {results['ndcg5']:.4f}")
    print(f"NDCG@10:      {results['ndcg10']:.4f}")
    print(f"MAP:          {results['map']:.4f}")
    print(f"Precision@5:  {results['p5']:.4f}")
    print(f"Precision@10: {results['p10']:.4f}")
    
    # Additional metrics based on model type
    from .models.pointwise.classification import PointwiseClassification
    from .models.pointwise.regression import PointwiseRegression
    from .models.pointwise.ordinal import PointwiseOrdinal
    
    if isinstance(model, PointwiseClassification):
        y_pred_class = model.predict_class(X_test)
        results['accuracy'] = accuracy_score(y_test, y_pred_class)
        results['f1'] = f1_score(y_test, y_pred_class)
        print(f"Accuracy:     {results['accuracy']:.4f}")
        print(f"F1-Score:     {results['f1']:.4f}")
    
    if isinstance(model, (PointwiseRegression, PointwiseOrdinal)):
        mse = mean_squared_error(y_test, y_pred)
        results['rmse'] = np.sqrt(mse)
        print(f"RMSE:         {results['rmse']:.4f}")
    
    # Feature importance
    importance = model.get_feature_importance()
    if importance is not None:
        from config import FEATURE_NAMES
        print(f"\\nTop 5 Most Important Features:")
        top_indices = np.argsort(importance)[-5:][::-1]
        for idx in top_indices:
            print(f"  {FEATURE_NAMES[idx]}: {importance[idx]:.4f}")
    
    return results