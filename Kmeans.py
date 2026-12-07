
import numpy as np
import matplotlib.pyplot as plt

# 1. Create virtual data points
points = np.array([
    [1, 2], [2, 1], [2, 3], [3, 2],
    [8, 8], [9, 8], [8, 9], [9, 10],
    [4, 8], [5, 9], [4, 10], [5, 8]
])

# 2. Define number of clusters
K = 3

# 3. Initialize centroids
centroids = np.array([
    [1, 2],
    [8, 8],
    [4, 8]
], dtype=float)

# 4. K-Means algorithm
max_iterations = 100

for iteration in range(max_iterations):

    # Assign each point to its nearest centroid
    distances = np.linalg.norm(
        points[:, np.newaxis] - centroids,
        axis=2
    )

    labels = np.argmin(distances, axis=1)

    # Calculate new centroids
    new_centroids = np.array([
        points[labels == i].mean(axis=0)
        for i in range(K)
    ])

    # Check convergence
    if np.allclose(centroids, new_centroids):
        centroids = new_centroids
        break

    centroids = new_centroids

# 5. Print results
print("Final Centroids:")
for i, centroid in enumerate(centroids):
    print(f"Cluster {i + 1}: {centroid}")

print("\nCluster Assignments:")
for i, point in enumerate(points):
    print(f"Point {point} -> Cluster {labels[i] + 1}")

# 6. Visualize clusters
for i in range(K):
    cluster_points = points[labels == i]
    plt.scatter(
        cluster_points[:, 0],
        cluster_points[:, 1],
        label=f"Cluster {i + 1}"
    )

# Plot centroids
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=200,
    color="black",
    label="Centroids"
)

plt.title("K-Means Clustering on Virtual Points")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.grid(True)
plt.savefig("kmeans_result.png", dpi=300, bbox_inches="tight")
plt.show()
