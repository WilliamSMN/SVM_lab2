from amplpy import AMPL
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def svm_dual_plot(X, y, w, gamma, lambdas):
    import os
    from sklearn.decomposition import PCA

    # Prepare output folder
    output_dir = "./svm_results"
    os.makedirs(output_dir, exist_ok=True)

    # Compute scores and metrics
    decision_values = X.dot(w) + gamma
    norm_w = np.linalg.norm(w)
    distances = np.abs(decision_values) / norm_w

    # Support vectors : λᵢ > 0
    sv_idx = np.where(lambdas > 1e-6)[0]
    colors = ["red" if label == -1 else "blue" for label in y]

    # ---------- 1) Lambda histogram ----------
    plt.figure(figsize=(8,5))
    plt.hist(lambdas, bins=30)
    plt.title("Dual Variables (λᵢ) Distribution")
    plt.xlabel("λ value")
    plt.ylabel("Count")
    plt.savefig(f"{output_dir}/01_lambda_histogram.png")
    plt.show()

    # ---------- 2) Decision values ----------
    plt.figure(figsize=(8,5))
    plt.scatter(range(len(decision_values)), decision_values, c=colors)
    plt.axhline(1, ls="--", color="gray")
    plt.axhline(0, ls="-", color="black")
    plt.axhline(-1, ls="--", color="gray")
    plt.title("Decision Values wᵀx + γ")
    plt.xlabel("Sample Index")
    plt.ylabel("Decision Value")
    plt.savefig(f"{output_dir}/02_decision_values.png")
    plt.show()

    # ---------- 3) Support vectors ----------
    plt.figure(figsize=(8,5))
    plt.scatter(sv_idx, lambdas[sv_idx])
    plt.title("Support Vectors (λᵢ > 0)")
    plt.xlabel("Sample Index")
    plt.ylabel("λ value")
    plt.savefig(f"{output_dir}/03_support_vectors.png")
    plt.show()

    # ---------- 4) Weight vector ----------
    plt.figure(figsize=(8,5))
    plt.bar(range(1, len(w)+1), w)
    plt.title("Weight Vector (w)")
    plt.xlabel("Feature Index")
    plt.ylabel("Weight")
    plt.savefig(f"{output_dir}/04_weight_vector.png")
    plt.show()

    # ---------- 5) Distances to decision boundary ----------
    plt.figure(figsize=(8,5))
    plt.hist(distances, bins=30)
    plt.title("Distances |wᵀx + γ| / ||w||")
    plt.xlabel("Distance")
    plt.ylabel("Count")
    plt.savefig(f"{output_dir}/05_distances.png")
    plt.show()

    # ---------- 6) PCA Visualization ----------
    X_2d = PCA(n_components=2).fit_transform(X)
    plt.figure(figsize=(8,5))
    plt.scatter(X_2d[:, 0], X_2d[:, 1], c=colors)
    plt.title("PCA 2D Visualization")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.savefig(f"{output_dir}/06_pca_visualization.png")
    plt.show()


def svm_dual_analysis(ampl):
    # Retrieve lambdas
    lambda_list = ampl.get_data("lambda").toList()
    lambdas = np.array([v for (_, v) in lambda_list])

    # Retrieve X, y, nu
    m = len(lambdas)
    n = ampl.getParameter("n").value()

    X = np.array([[ampl.get_value(f"X[{i},{j}]")
                   for j in range(1, n+1)]
                   for i in range(1, m+1)])
    y = np.array([ampl.get_value(f"y[{i}]") for i in range(1, m+1)])

    nu = ampl.get_value("nu")

    # Compute w
    w = np.sum((lambdas * y)[:, None] * X, axis=0)

    # Get support vectors with 0 < λᵢ < nu
    sv_mask = (lambdas > 1e-6) & (lambdas < nu - 1e-6)
    if np.any(sv_mask):
        idx = np.where(sv_mask)[0][0]
    else:
        # fallback: average over λᵢ > 0
        idx = np.where(lambdas > 1e-6)[0][0]

    gamma = y[idx] - np.dot(w, X[idx])

    print("=== Dual SVM Diagnostics ===")
    print("w:", w)
    print("gamma:", gamma)
    print("Dual objective:", ampl.get_value("Dual_objective"))

    svm_dual_plot(X, y, w, gamma, lambdas)


def run_svm_dual():
    ampl = AMPL()

    print("--- Loading SVM primal model ---")
    ampl.read("svm_dual.mod")

    print("--- Loading data ---")
    ampl.readData("breast_cancer.dat")

    print("--- Selecting solver ---")
    ampl.setOption("solver", "cplex")

    print("--- Solving ---")
    ampl.solve()

    print("\n--- Generating Diagnostic Plots ---")
    svm_dual_analysis(ampl)

    ampl.close()

if __name__ == "__main__":
    run_svm_dual()
