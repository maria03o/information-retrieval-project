import numpy as np
import sys
import os

# Add config to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'config'))

import config.config_pointwise as config
from src import (
    MedlineDataLoader, FeatureExtractor,
    prepare_dataset, split_by_queries, evaluate_model, save_results
)
from src.models.pointwise import (
    PointwiseRegression, PointwiseClassification, PointwiseOrdinal
)


def main():
    print("=" * 70)
    print("POINTWISE LEARNING TO RANK")
    print("=" * 70)
    
    # Set random seed
    np.random.seed(config.RANDOM_STATE)
    
    # Load data
    print("\\n[1/5] Loading data...")
    data_loader = MedlineDataLoader(
        doc_term_path=config.DOC_TERM_FILE,
        inverted_index_path=config.INVERTED_INDEX_FILE,
        queries_path=config.QUERIES_FILE,
        relevance_path=config.RELEVANCE_FILE
    )
    
    # Extract features
    print("\\n[2/5] Extracting features...")
    feature_extractor = FeatureExtractor(
        data_loader, 
        k1=config.BM25_K1, 
        b=config.BM25_B
    )
    
    # Prepare dataset
    print("\\n[3/5] Preparing dataset...")
    X, y, query_ids = prepare_dataset(
        data_loader, 
        feature_extractor,
        negative_sampling_ratio=config.NEGATIVE_SAMPLING_RATIO
    )
    
    # Split train/test
    X_train, X_test, y_train, y_test, qid_train, qid_test = split_by_queries(
        X, y, query_ids,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE
    )
    
    print(f"\\nTrain: {len(np.unique(qid_train))} queries, {len(X_train)} samples")
    print(f"Test:  {len(np.unique(qid_test))} queries, {len(X_test)} samples")
    
    # Store results
    all_results = {}
    
    # ========================================================================
    # REGRESSION MODELS
    # ========================================================================
    print("\\n" + "="*70)
    print("[4/5] TRAINING REGRESSION MODELS")
    print("="*70)
    
    regression_models = ['gradient_boosting', 'random_forest', 'ridge']
    
    for model_name in regression_models:
        print(f"\\n→ Training {model_name}...")
        model = PointwiseRegression(model_name=model_name)
        model.fit(X_train, y_train, qid_train)
        
        results = evaluate_model(
            model, X_test, y_test, qid_test,
            f"Regression - {model_name.replace('_', ' ').title()}"
        )
        all_results[f'regression_{model_name}'] = results
    
    # ========================================================================
    # CLASSIFICATION MODELS
    # ========================================================================
    print("\\n" + "="*70)
    print("TRAINING CLASSIFICATION MODELS")
    print("="*70)
    
    classification_models = ['random_forest', 'logistic']
    
    for model_name in classification_models:
        print(f"\\n→ Training {model_name}...")
        model = PointwiseClassification(model_name=model_name)
        model.fit(X_train, y_train, qid_train)
        
        results = evaluate_model(
            model, X_test, y_test, qid_test,
            f"Classification - {model_name.replace('_', ' ').title()}"
        )
        all_results[f'classification_{model_name}'] = results
    
    # ========================================================================
    # ORDINAL REGRESSION
    # ========================================================================
    print("\\n" + "="*70)
    print("TRAINING ORDINAL REGRESSION")
    print("="*70)
    
    ordinal_models = ['ridge', 'lasso']
    
    for model_name in ordinal_models:
        print(f"\\n→ Training {model_name}...")
        model = PointwiseOrdinal(model_type=model_name)
        model.fit(X_train, y_train, qid_train)
        
        results = evaluate_model(
            model, X_test, y_test, qid_test,
            f"Ordinal - {model_name.title()}"
        )
        all_results[f'ordinal_{model_name}'] = results
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\\n" + "="*70)
    print("[5/5] SUMMARY - BEST MODELS")
    print("="*70)
    
    metrics = ['ndcg5', 'ndcg10', 'map', 'p5', 'p10']
    
    for metric in metrics:
        best_model = max(all_results.items(), key=lambda x: x[1][metric])
        print(f"\\nBest {metric.upper():8s}: {best_model[0]:30s} = {best_model[1][metric]:.4f}")
    
    # Save results
    results_file = os.path.join(config.POINTWISE_METRICS_DIR, 'pointwise_results.json')
    save_results(all_results, results_file)
    
    print("\\n" + "="*70)
    print("✓ POINTWISE TRAINING COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()