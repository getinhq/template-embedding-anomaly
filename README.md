# Latent Space Anomaly Detector

## Objective
Traditional keyword search fails against sophisticated spam because scammers avoid obvious trigger words. However, if we map text into a **Latent Space** (using dense vector Embeddings), completely unrelated concepts will mathematically isolate themselves from the main cluster of normal data.

Your task is to build a mathematical Anomaly Detector that flags these unrelated data points without needing any labeled training data.

## Instructions
1. Open `detector.py`.
2. Implement `get_embeddings()` using a local `sentence-transformers` model.
3. Implement `flag_anomalies()`. It must:
    * Calculate the geometric center (mean vector) of all embeddings.
    * Calculate the Euclidean distance of every single point to that center.
    * Find the mean and standard deviation of those distances.
    * Return a list of indices where the distance is strictly greater than the mean distance plus `threshold_std` standard deviations.
4. Run tests using `pytest` to verify your math successfully flags the spam.

*(Optional Challenge: Run this locally and write a script using `matplotlib` and `scikit-learn` to project the embeddings down to 2D using PCA/t-SNE/UMAP to physically see the isolated spam points!)*

## Setup
```bash
pip install -r requirements.txt
```

## Running Tests
```bash
pytest test_detector.py
```
