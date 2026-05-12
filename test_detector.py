# pyrefly: ignore [missing-import]
import pytest
# pyrefly: ignore [missing-import]
import numpy as np
from detector import get_embeddings, flag_anomalies

def test_anomaly_detection():
    # 10 very similar happy reviews
    happy_reviews = [
        "I absolutely love this product!",
        "This is the best purchase I have ever made.",
        "So happy with my order, it works perfectly.",
        "Fantastic quality and great customer service.",
        "I highly recommend this to everyone.",
        "Exceeded my expectations in every way.",
        "Will definitely be buying again.",
        "5 stars! Couldn't be happier.",
        "Amazing experience, the product is flawless.",
        "Such a great deal for the price."
    ]
    
    # 2 completely unrelated spam/scam messages
    spam_messages = [
        "CLICK HERE to claim your free $1000 gift card immediately!!!",
        "Your computer has a virus. Call Microsoft tech support at 1-800-FAKE-NUM."
    ]
    
    all_texts = happy_reviews + spam_messages
    
    # Get embeddings
    embeddings = get_embeddings(all_texts)
    
    assert embeddings is not None, "get_embeddings must return a numpy array"
    assert isinstance(embeddings, np.ndarray), "Embeddings must be a numpy array"
    assert len(embeddings) == 12, "Must return an embedding for every input string"
    
    # Flag anomalies
    anomalies = flag_anomalies(embeddings, threshold_std=2.0)
    
    assert len(anomalies) == 2, f"Expected 2 anomalies, found {len(anomalies)}"
    assert 10 in anomalies, "Failed to flag the first spam message (index 10)"
    assert 11 in anomalies, "Failed to flag the second spam message (index 11)"

def test_flag_anomalies_math():
    # Provide synthetic embeddings to purely test the math logic
    # 50 normal points clustered around [0, 0]
    np.random.seed(42) # Deterministic
    normal_points = np.random.normal(loc=0.0, scale=0.1, size=(50, 2))
    
    # One extreme outlier far away
    outlier = np.array([[10.0, 10.0]])
    
    dataset = np.vstack([normal_points, outlier])
    
    anomalies = flag_anomalies(dataset, threshold_std=2.0)
    
    assert isinstance(anomalies, list), "Must return a list of integers"
    assert 50 in anomalies, "Math logic failed to identify the synthetic outlier at index 50"
