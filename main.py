import hiperparameters as hp

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import silhouette_score, silhouette_samples, homogeneity_score, completeness_score, v_measure_score, rand_score, adjusted_rand_score
from sklearn.metrics.pairwise import pairwise_distances

# -----------------------
# Reading and Preparation
# -----------------------

color_map = {
    0: 'red',
    1: 'green',
    2: 'blue'
}

df = pd.read_csv('Base9.csv')

X = df[['x', 'y']].values

# -----------------
# Grounping Methods
# -----------------

kmeans = KMeans(n_clusters=hp.KMEANS_N_CLUSTERS, max_iter=hp.KMEANS_MAX_ITER)
dbscan = DBSCAN(eps=hp.DBSCAN_EPS, min_samples=hp.DBSCAN_MIN_SAMPLES)
agnes = AgglomerativeClustering(n_clusters=hp.AGNES_N_CLUSTERS, linkage=hp.AGNES_LINKAGE)

labels_kmeans = kmeans.fit_predict(X)
labels_dbscan = dbscan.fit_predict(X)
labels_agnes = agnes.fit_predict(X)

# -------------
# Save Graphics
# -------------

def plot_with_boundaries(X, model_name, model, labels, is_kmeans):
    fig, ax = plt.subplots()

    for label, color, in color_map.items():
        subset = df[df['label'] == label]
        ax.scatter(subset['x'], subset['y'], c=color, label=f'label {label}', s=10)

    pad = 0.5
    x_min, x_max = X[:, 0].min() - pad, X[:, 0].max() + pad
    y_min, y_max = X[:, 1].min() - pad, X[:, 1].max() + pad
    h = 0.05
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    grid = np.c_[xx.ravel(), yy.ravel()]

    if is_kmeans:
        Z = model.predict(grid).reshape(xx.shape)
    else:
        knn = KNeighborsClassifier(n_neighbors=1).fit(X, labels)
        Z = knn.predict(grid).reshape(xx.shape)

    uniq = np.unique(Z)
    levels = (uniq[:-1] + uniq[1:]) / 2.0
    ax.contour(xx, yy, Z, levels=levels, colors='black', linewidths=1.2)

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'Disperção {model_name}')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'graphics/{model_name.lower()}.png')
    plt.close(fig)

plot_with_boundaries(X, 'KMeans', kmeans, labels_kmeans, True)
plot_with_boundaries(X, 'DBScan', dbscan, labels_dbscan, False)
plot_with_boundaries(X, 'AGNES', agnes, labels_agnes, False)

# ------------
# Show Metrics
# ------------

y_true = df['label'].values

def cohesion_separation(X, labels):
    cohesion = {}
    centroid = []
    for lbl in np.unique(labels):
        if lbl == -1:
            continue
        pts = X[labels == lbl]
        if len(pts) == 0:
            continue
        c = pts.mean(axis=0)
        centroid.append(c)
        cohesion[lbl] = np.mean(np.linalg.norm(pts - c, axis=1))

    centroid = np.array(centroid)
    if len(centroid) > 1:
        D = pairwise_distances(centroid)
        iu = np.triu_indices_from(D, k=1)
        sep_mean = D[iu].mean()
        sep_min = D[iu].min()
    else:
        sep_mean = sep_min = float('nan')

    return cohesion, sep_mean, sep_min

def evaluate(X, labels, y_true, name):
    print(f"\n===== {name} =====")

    cohesion, sep_mean, sep_min = cohesion_separation(X, labels)
    for lbl, c in cohesion.items():
        print(f'Cluster {lbl}: Coesão (dist. média ao centróide) = {c:.4f}')
    print(f'Separação média entre centróides = {sep_mean:.4f}')
    print(f'Separação mínima entre centróides = {sep_min:.4f}')

    mask = labels != -1
    X_v, l_v, y_v = X[mask], labels[mask], y_true[mask]

    if len(np.unique(l_v)) > 1:
        sil = silhouette_score(X_v, l_v)
        sil_s = silhouette_samples(X_v, l_v)
        print(f'Coef. de Silhueta Médio = {sil:.4f}')
        for lbl in np.unique(l_v):
            print(f'\tCluster {lbl}: Silhueta média = {sil_s[l_v == lbl].mean():.4f}')
    else:
        print('Silhueta indisponível (menos de 2 clusters).')

    print(f'Homogeneidade = {homogeneity_score(y_v, l_v):.4f}')
    print(f'Completude = {completeness_score(y_v, l_v):.4f}')
    print(f'V-Measure = {v_measure_score(y_v, l_v):.4f}')
    print(f'Índice Randômico (RI) = {rand_score(y_v, l_v):.4f}')
    print(f'Índice Randômico Ajustado (ARI) = {adjusted_rand_score(y_v, l_v):.4f}')

evaluate(X, labels_kmeans, y_true, 'KMeans')
evaluate(X, labels_dbscan, y_true, 'DBScan')
evaluate(X, labels_agnes, y_true, 'AGNES')