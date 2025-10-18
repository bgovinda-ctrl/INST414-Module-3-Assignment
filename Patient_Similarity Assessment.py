import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.decomposition import PCA

# Dataset Loading
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
           'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
df = pd.read_csv(url, header=None, names=columns, na_values='?')
df = df.dropna().reset_index(drop=True)

# Convert columns types
df['ca'] = df['ca'].astype(float)
df['thal'] = df['thal'].astype(float)
df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)  # Binary: 1 = heart disease

# Add simulated genetic markers (SNPs)
np.random.seed(42)
for i in range(1, 6):
    df[f'SNP{i}'] = np.random.randint(0, 2, size=len(df))

# Define features
feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'] + [f'SNP{i}' for i in range(1, 6)]

df_features = df[feature_cols].copy()


categorical_cols = ['cp', 'restecg', 'slope', 'thal']
df_cat = pd.get_dummies(df_features[categorical_cols].astype(str), prefix=categorical_cols)
df_features = df_features.drop(columns=categorical_cols)
df_features = pd.concat([df_features, df_cat], axis=1)

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_features)

# 3 query for patients by index and name
query_indices = [0, 50, 100]
query_names = [
    "Query 1: Chest Pain Type 1",
    "Query 2: No Heart Disease",
    "Query 3: ECG Abnormality"
]


# Details about each query

print("\n🧬 QUERY PATIENT DETAILS")
print("-" * 60)
for i, idx in enumerate(query_indices):
    print(f"\n🔹 {query_names[i]} (Patient Index: {idx})")
    print("Heart Disease:", "Yes" if df.loc[idx, 'target'] == 1 else "No")
    print(df.loc[idx, feature_cols].to_frame().T.to_string(index=False))


# Distance calculation of all patients to queries

distances = euclidean_distances(X_scaled, X_scaled[query_indices])


# Heatmap of distances

plt.figure(figsize=(10, 6))
sns.heatmap(distances.T, cmap="viridis", cbar_kws={'label': 'Euclidean Distance'})
plt.title("Heatmap of Distances to Query Samples")
plt.xlabel("Patient Index")
plt.ylabel("Query Patient")
plt.yticks(ticks=np.arange(3), labels=query_names)
plt.tight_layout()
plt.show()


# Bar plots: Top 10 similar patients

for i, q_idx in enumerate(query_indices):
    dist = distances[:, i]
    dist[q_idx] = np.inf  # Exclude self
    top_10_idx = np.argsort(dist)[:10]
    top_10_dist = dist[top_10_idx]

    print(f"\n📊 Top 10 most similar patients to {query_names[i]} (Index {q_idx}):")
    for rank, idx in enumerate(top_10_idx):
        print(f"{rank+1}. Patient {idx} - Distance: {top_10_dist[rank]:.3f} - Heart Disease: {'Yes' if df.loc[idx, 'target'] == 1 else 'No'}")

    # Bar plot
    plt.figure(figsize=(8, 4))
    sns.barplot(x=top_10_dist, y=[f"Patient {idx}" for idx in top_10_idx], palette="Blues_d")
    plt.title(f"Top 10 Most Similar to {query_names[i]} (Index {q_idx})")
    plt.xlabel("Euclidean Distance")
    plt.tight_layout()
    plt.show()


# Principal Component Analysis 2D visualization

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c='lightgrey', alpha=0.6, label='All Patients')

colors = ['red', 'green', 'blue']
for i, idx in enumerate(query_indices):
    plt.scatter(X_pca[idx, 0], X_pca[idx, 1], color=colors[i], edgecolor='black',
                s=120, label=f"{query_names[i]}")

    dist = distances[:, i]
    dist[idx] = np.inf
    top_10_idx = np.argsort(dist)[:10]
    plt.scatter(X_pca[top_10_idx, 0], X_pca[top_10_idx, 1],
                color=colors[i], alpha=0.6, marker='x', label=f"{query_names[i]} Neighbors")

plt.title("PCA Projection of Patients with Query and Neighbors")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.legend()
plt.tight_layout()
plt.show()
