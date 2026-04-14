# K-Means Clustering on Mall Customers Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load Dataset ──────────────────────────────────────────────────────────
df = pd.read_csv('Mall_Customers.csv')
print("Dataset Shape:", df.shape)
print(df.head())

# ── 2. Select Features ───────────────────────────────────────────────────────
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# ── 3. Elbow Method – Compute WCSS for K = 1 to 10 ──────────────────────────
wcss = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plot Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(K_range, wcss, marker='o', color='blue', linewidth=2, markersize=8)
plt.title('Elbow Method - Optimal Number of Clusters')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Within-Cluster Sum of Squares)')
plt.xticks(K_range)
plt.grid(True)
plt.tight_layout()
plt.savefig('elbow_curve.png', dpi=150)
plt.show()
print("WCSS values:", wcss)

# ── 4. Train Final Model (K = 5) ─────────────────────────────────────────────
optimal_k = 5
kmeans_final = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42)
kmeans_final.fit(X)

labels    = kmeans_final.labels_
centroids = kmeans_final.cluster_centers_

print(f"\nOptimal K = {optimal_k}")
print("Centroids:\n", centroids)

# ── 5. Visualise Clusters ────────────────────────────────────────────────────
colors = ['red', 'blue', 'green', 'cyan', 'magenta']

plt.figure(figsize=(9, 6))
for i in range(optimal_k):
    plt.scatter(X[labels == i, 0], X[labels == i, 1],
                s=80, c=colors[i], label=f'Cluster {i+1}', alpha=0.7)

plt.scatter(centroids[:, 0], centroids[:, 1],
            s=200, c='black', marker='X', label='Centroids', zorder=5)
plt.title('K-Means Clustering - Mall Customers (K=5)')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('kmeans_clusters.png', dpi=150)
plt.show()

# ── 6. Cluster Summary ───────────────────────────────────────────────────────
df['Cluster'] = labels
print("\nCustomers per Cluster:")
print(df['Cluster'].value_counts().sort_index())
print("\nCluster Means:")
print(df.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean())

# ── 7. Save Model ────────────────────────────────────────────────────────────
joblib.dump(kmeans_final, 'kmeans_model.pkl')
print("\nModel saved as kmeans_model.pkl")