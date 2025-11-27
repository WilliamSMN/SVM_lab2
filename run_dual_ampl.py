from amplpy import AMPL
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def svm_dual_plot(X, y, w, gamma, lambdas):
    decision_values = X.dot(w) + gamma
    norm_w = np.linalg.norm(w)
    distances = np.abs(decision_values) / norm_w

    # Support vectors = lambda_i > 0 (more precisely 0 < λ < nu)
    sv_idx = np.where(lambdas > 1e-6)[0]

    fig, axs = plt.subplots(3, 2)
    fig.suptitle("SVM Dual Global Diagnostic Overview", fontsize=20)

    # 1) Lambdas histogram
    axs[0, 0].hist(lambdas, bins=30, color="skyblue")
    axs[0, 0].set_title("Dual Variables (λᵢ) Distribution")
    axs[0, 0].set_xlabel("λ value")
    axs[0, 0].set_ylabel("Count")

    # 2) Decision values
    colors = ["red" if label == -1 else "blue" for label in y]
    axs[0, 1].scatter(range(len(decision_values)), decision_values, c=colors)
    axs[0, 1].axhline(1, ls="--", color="gray")
    axs[0, 1].axhline(0, ls="-", color="black")
    axs[0, 1].axhline(-1, ls="--", color="gray")
    axs[0, 1].set_title("Decision Values wᵀx + γ")

    # 3) Support vectors (λᵢ > 0)
    axs[1, 0].scatter(sv_idx, lambdas[sv_idx], color="purple")
    axs[1, 0].set_title("Support Vectors (λᵢ > 0)")
    axs[1, 0].set_ylabel("λ value")

    # 4) Weight vector w
    axs[1, 1].bar(range(1, len(w) + 1), w, color="orange")
    axs[1, 1].set_title("Weight Vector (w)")
    axs[1, 1].set_xlabel("Feature Index")

    # 5) Distances to decision boundary
    axs[2, 0].hist(distances, bins=30, color="green")
    axs[2, 0].set_title("Distances |wᵀx + γ| / ||w||")

    # 6) PCA 2D visualization
    X_2d = PCA(n_components=2).fit_transform(X)
    axs[2, 1].scatter(X_2d[:, 0], X_2d[:, 1], c=colors)
    axs[2, 1].set_title("PCA 2D Visualization")

    plt.tight_layout()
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
    ampl.readData("formatted_data1000.dat")

    print("--- Selecting solver ---")
    ampl.setOption("solver", "cplex")

    print("--- Solving ---")
    ampl.solve()

    print("\n--- Generating Diagnostic Plots ---")
    svm_dual_analysis(ampl)

    ampl.close()

if __name__ == "__main__":
    run_svm_dual()
