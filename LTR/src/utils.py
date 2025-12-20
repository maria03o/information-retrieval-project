import numpy as np
from sklearn.model_selection import train_test_split


def prepare_dataset(data_loader, feature_extractor, negative_sampling_ratio=10):
    '''
    Prepare dataset for LTR training
    
    Args:
        data_loader: MedlineDataLoader instance
        feature_extractor: FeatureExtractor instance
        negative_sampling_ratio: Number of non-relevant docs per relevant doc
    
    Returns:
        X: Feature matrix
        y: Relevance labels
        query_ids: Query identifiers
    '''
    print("\\nPreparing dataset...")
    
    X_list = []
    y_list = []
    qid_list = []
    
    query_ids = data_loader.get_query_ids()
    all_docs = data_loader.get_all_doc_ids()
    
    for query_id in query_ids:
        relevant_docs = data_loader.qrels.get(query_id, set())
        docs_to_use = list(relevant_docs)
        
        # Sample non-relevant documents
        non_relevant = [d for d in all_docs if d not in relevant_docs]
        n_non_relevant = min(len(non_relevant), len(relevant_docs) * negative_sampling_ratio)
        if non_relevant and n_non_relevant > 0:
            sampled_non_relevant = np.random.choice(
                non_relevant, 
                size=n_non_relevant, 
                replace=False
            )
            docs_to_use.extend(sampled_non_relevant)
        
        # Extract features
        for doc_id in docs_to_use:
            features = feature_extractor.extract_features(query_id, doc_id)
            X_list.append(features)
            y_list.append(1 if doc_id in relevant_docs else 0)
            qid_list.append(query_id)
    
    X = np.array(X_list)
    y = np.array(y_list)
    query_ids = np.array(qid_list)
    
    print(f"✓ Dataset: {len(X)} samples, {X.shape[1]} features")
    print(f"✓ Relevant: {sum(y)} ({100*sum(y)/len(y):.1f}%)")
    print(f"✓ Non-relevant: {len(y) - sum(y)} ({100*(len(y)-sum(y))/len(y):.1f}%)")
    
    return X, y, query_ids


def split_by_queries(X, y, query_ids, test_size=0.3, random_state=42):
    '''
    Split dataset by queries to prevent data leakage
    
    Returns:
        X_train, X_test, y_train, y_test, qid_train, qid_test
    '''
    unique_queries = np.unique(query_ids)
    train_queries, test_queries = train_test_split(
        unique_queries, test_size=test_size, random_state=random_state
    )
    
    train_mask = np.isin(query_ids, train_queries)
    test_mask = np.isin(query_ids, test_queries)
    
    X_train, y_train, qid_train = X[train_mask], y[train_mask], query_ids[train_mask]
    X_test, y_test, qid_test = X[test_mask], y[test_mask], query_ids[test_mask]
    
    return X_train, X_test, y_train, y_test, qid_train, qid_test


def save_results(results, filename):
    '''Save evaluation results to file'''
    import json
    import os
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"Results saved to {filename}")