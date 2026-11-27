# Grouping Methods

## Overview

This project performs a comparative study of three clustering algorithms — **K-Means**, **DBSCAN**, and **AGNES** (Agglomerative Nesting) — on a two-dimensional dataset (`Base9.csv`). For each algorithm, the pipeline:

1. Fits the model to the data.
2. Plots the clusters with decision boundaries overlaid on the ground-truth labels.
3. Reports internal and external validation metrics (cohesion, separation, silhouette, homogeneity, completeness, V-measure, Rand Index and Adjusted Rand Index).

The goal is to compare how each algorithm recovers the underlying structure of the dataset and how well the recovered clusters match the provided ground-truth `label` column.

---

## Requirements

- Python 3.8+
- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`

Install them with:

```bash
pip install numpy pandas matplotlib scikit-learn
```

---

## Dataset

| Column  | Type    | Description                                |
|---------|---------|--------------------------------------------|
| `x`     | float   | First feature (horizontal coordinate)      |
| `y`     | float   | Second feature (vertical coordinate)       |
| `label` | integer | Ground-truth class (`0`, `1`, or `2`)      |

---

## Configuration (`hiperparameters.py`)

All tunable parameters are centralized in `hiperparameters.py`. The following variables are expected:

| Variable                  | Description                                        | Example |
|---------------------------|----------------------------------------------------|---------|
| `KMEANS_N_CLUSTERS`       | Number of clusters for K-Means                     | `3`     |
| `KMEANS_MAX_ITER`         | Maximum number of iterations for K-Means           | `300`   |
| `DBSCAN_EPS`              | Neighborhood radius (`eps`) for DBSCAN             | `0.3`   |
| `DBSCAN_MIN_SAMPLES`      | Minimum number of samples in a neighborhood        | `5`     |
| `AGNES_N_CLUSTERS`        | Number of clusters for Agglomerative Clustering    | `3`     |
| `AGNES_LINKAGE`           | Linkage criterion (`ward`, `complete`, `average`, `single`) | `'ward'` |

---

## Usage

Simply run the script:

   ```bash
   python main.py
   ```