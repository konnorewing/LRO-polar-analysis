import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

import plotly.graph_objects as go


K_VALUES = range(1,26)

SAMPLE_SIZE = 30000
RNG = 42

MAX_ITER = 300

DATA_PATH = "../../results/lro_hypercube.npz"
OUTPUT_PLOT_PATH = "../../results/elbow_analysis.html"


def load_hypercube():
    """Load hypercube data."""
    with np.load(DATA_PATH) as data:
        hypercube = data["hypercube"]
        valid_mask = data["valid_mask"]
        layers = data["layer_names"]

    # only use real values
    finite_mask = np.all(np.isfinite(hypercube), axis=-1)
    mask = valid_mask & finite_mask
    X = hypercube[mask]

    print("Loaded hypercube data")
    print(f"Dimensions: {X.shape}")
    print(f"Features: {layers}")

    return X, layers


def normalize_data(X):
    """Normalize data."""
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    print("Data normalized")

    return X_scaled, scaler


def sample_data(X):
    """Sample data."""
    rng = np.random.RandomState(RNG)

    indices = rng.choice(len(X), size=SAMPLE_SIZE, replace=False)

    X_sample = X[indices]

    print(f"Sample size: {len(X_sample)}")

    return X_sample


def elbow_analysis(X, k_values):
    """Elbow analysis."""
    inertia = []

    print("Running Elbow Analysis")

    for k in k_values:
        model = KMeans(
            n_clusters=k,
            n_init=10,
            max_iter=MAX_ITER,
            random_state=RNG,
        )

        model.fit(X)

        inertia.append(model.inertia_)

    return np.array(inertia)


def plot_elbow_analysis(k_values, clusters):
    """Plot elbow analysis."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=list(k_values),
            y=clusters,
            mode="lines+markers",
            marker=dict(size=9),
            line=dict(width=2),
        )
    )

    fig.update_layout(
        title="K-Means Elbow Method",
        xaxis_title="Number of Clusters (K)",
        yaxis_title="Inertia",
        width=900,
        height=600
    )

    fig.update_xaxes(
        tickmode="linear",
        dtick=1
    )

    fig.show()
    fig.write_html(OUTPUT_PLOT_PATH)


def main():
    """Data Analysis script to determine the number of clusters.

    Steps:
    1. Load in hypercube
    2. Normalize data
    3. Sample data
    4. Perform clustering with K clusters
    5. Save Results
    6. Plot Clusters
    """
    # Load data
    X, layers = load_hypercube()

    # Normalize data
    X_norm, scaler = normalize_data(X)

    # Sample data
    X_sample = sample_data(X_norm)

    # Perform elbow method
    k_values = list(K_VALUES)
    clusters = elbow_analysis(X_sample, k_values)

    # Plot results
    plot_elbow_analysis(k_values, clusters)


if __name__ == "__main__":
    main()
