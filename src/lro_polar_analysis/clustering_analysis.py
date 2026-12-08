import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
import plotly.graph_objects as go


N_CLUSTERS = 5
SAMPLE_SIZE = 30000
RNG = 42

N_INIT = 10
MAX_ITER = 300

DATA_PATH = "../../results/lro_hypercube.npz"
OUTPUT_CLUSTER_PLOT = "../../results/cluster_map.html"
OUTPUT_PCA_PLOT = "../../results/pca_clusters.html"
OUTPUT_DATA = "../../results/kmeans_results.npz"


def load_hypercube():
    """Load hypercube data."""
    with np.load(DATA_PATH) as data:
        hypercube = data["hypercube"]
        valid_mask = data["valid_mask"]
        layers = data["layer_names"]
        transform = data["transform"]
        crs_wkt = data["crs_wkt"]

    # only use real values
    finite_mask = np.all(np.isfinite(hypercube), axis=-1)
    mask = valid_mask & finite_mask
    X = hypercube[mask]

    print("Loaded hypercube data")
    print(f"Dimensions: {X.shape}")
    print(f"Features: {layers}")

    return X, layers, transform, crs_wkt, mask


def normalize_data(X):
    """Normalize data."""
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    print("Data normalized")

    return X_scaled, scaler


def perform_pca(X):
    """Perform PCA on the dataset."""
    # retain 99% of data
    pca = PCA(n_components=0.99)
    X_pca = pca.fit_transform(X)

    return X_pca, pca


def perform_clustering(X):
    """Perform K-means clustering."""
    model = KMeans(
        n_clusters=N_CLUSTERS,
        n_init=N_INIT,
        max_iter=MAX_ITER,
        random_state=RNG,
    )
    model.fit(X)

    labels = model.labels_

    return model, labels


def calculate_metrics(X, model, labels):
    """Calculate metrics."""
    print("Calculating metrics")

    # Inertia
    inertia = model.inertia_

    # Silhouette Score
    silhouette = silhouette_score(X, labels, sample_size=SAMPLE_SIZE, random_state=RNG)

    # CH index/variance ratio
    chi = calinski_harabasz_score(X, labels)

    # DB index
    dbi = davies_bouldin_score(X, labels)

    print(f"Inertia: {inertia}")
    print(f"Silhouette: {silhouette}")
    print(f"Chi-Squared: {chi}")
    print(f"Davies-Bouldin: {dbi}")

    metrics = {
        "inertia": inertia,
        "silhouette": silhouette,
        "chi-squared": chi,
        "davies-bouldin": dbi,
    }

    return metrics


def create_cluster_map(labels, mask, grid_shape):
    """Create cluster map and project data onto it."""
    # initialize map with NaNs
    cluster_map = np.full(grid_shape, np.nan, dtype=np.float32)

    cluster_map[mask] = labels

    return cluster_map


def create_pca_map(X, mask):
    """Reconstruct PCA components back to original grid."""
    n_components = X.shape[1]

    pca_map = np.full((*mask.shape, n_components), np.nan, dtype=np.float32)

    pca_map[mask] = X

    return pca_map


def plot_cluster_map(cluster_map):
    """Plot cluster map."""
    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            z=cluster_map,
            zmin=0,
            zmax=N_CLUSTERS-1,
            colorbar=dict(
                title="Cluster",
                tickmode="array",
                tickvals=list(range(N_CLUSTERS)),
            )
        )
    )

    fig.update_layout(
        title=f"K-Means Spatial Cluster Map",
        xaxis_title="Grid Column",
        yaxis_title="Grid Row",
        yaxis=dict(autorange="reversed"),
        width=900,
        height=900
    )

    fig.show()
    fig.write_html(OUTPUT_CLUSTER_PLOT)


def plot_pca_clusters(X_pca, labels):
    """Plot PCA cluster map."""
    fig = go.Figure()

    fig.add_trace(
        go.Scattergl(
            x=X_pca[:, 0],
            y=X_pca[:, 1],
            mode="markers",
            marker=dict(
                color=labels,
                colorscale="Viridis",
                size=3,
                opacity=0.6,
                colorbar=dict(title="Cluster"),
            ),
            showlegend=False,
        )
    )

    fig.update_layout(
        title="K-Means Clustering in PCA Feature Space",
        xaxis_title="Principal Component 1",
        yaxis_title="Principal Component 2",
        width=900,
        height=700,
    )

    fig.show()
    fig.write_html(OUTPUT_PCA_PLOT)


def main():
    """Cluster Lunar surface data.

    Steps:
    1. Load data
    2. Normalize data
    3. Perform PCA
    4. Fit model to dataset
    5. Extract clusters
    6. Calculate metrics
    7. Reconstruct cluster to original grid
    8. Visualize clusters
    """
    # Load data
    X, layers, transform, crs_wkt, mask = load_hypercube()
    grid_shape = mask.shape

    # Normalize data
    X_norm, scaler = normalize_data(X)

    # Perform PCA
    X_pca, pca = perform_pca(X_norm)

    # Cluster data
    model, labels = perform_clustering(X_pca)

    # Calculate metrics
    metrics = calculate_metrics(X_pca, model, labels)

    # Project cluster back to original map
    cluster_map = create_cluster_map(labels, mask, grid_shape)

    # Reconstruct PCA component map
    pca_map = create_pca_map(X_pca, mask)

    # Visualize clusters
    plot_cluster_map(cluster_map)

    plot_pca_clusters(X_pca, labels)


    # Save results
    np.savez_compressed(
        OUTPUT_DATA,
        clusters=cluster_map,
        cluster_centers=model.cluster_centers_,
        inertia=model.inertia_,
        scaler_mean=scaler.mean_,
        scaler_std=scaler.scale_,
        layer_names=layers,
        transform=transform,
        crs_wkt=crs_wkt,
        silhouette=np.array(metrics["silhouette"]),
        chi=np.array(metrics["chi-squared"]),
        davies_bouldin=np.array(metrics["davies-bouldin"],)
    )


if __name__ == "__main__":
    main()