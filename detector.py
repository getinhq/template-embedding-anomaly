import numpy as np
from sentence_transformers import SentenceTransformer

def get_embeddings(texts: list[str]) -> np.ndarray:
    """
    Generate embeddings for a list of strings using a local SentenceTransformer model.
    """
    # TODO: Load a small model (e.g. 'all-MiniLM-L6-v2') and encode the texts
    pass

def flag_anomalies(embeddings: np.ndarray, threshold_std: float = 2.0) -> list[int]:
    """
    1. Calculate the 'center' (mean vector) of all embeddings.
    2. Calculate the Euclidean distance of each embedding to this center.
    3. Calculate the mean and standard deviation of these distances.
    4. Flag the indices of any embeddings whose distance is > (mean + threshold_std * std).
    
    Returns a list of indices representing the anomalies.
    """
    # TODO: Implement the anomaly detection math using numpy
    pass
