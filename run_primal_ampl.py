import os
import numpy as np
import matplotlib.pyplot as plt
from amplpy import AMPL

def svm_plot(X, y, w, gamma, s):
    import os
    from sklearn.decomposition import PCA

    # Prepare output folder
    output_dir = "./svm_results"
    os.makedirs(output_dir, exist_ok=True)

    # Compute decision values and distances
    decision_values = X.dot(w) + gamma
    norm_w = np.linalg.norm(w)
    distances = np.abs(decision_values) / norm_w
    sv_idx = np.where(s > 1e-3)[0]
    colors = ["red" if label == -1 else "blue" for label in y]

    # ---------- 1) Slack histogram ----------
    plt.figure(figsize=(8,5))
    plt.hist(s, bins=30)
    plt.title("Slack Variable Distribution (sᵢ)")
    plt.xlabel("Slack")
    plt.ylabel("Count")
    plt.savefig(f"{output_dir}/01_primal_slack_histogram.png")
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
    plt.savefig(f"{output_dir}/02_primal_decision_values.png")
    plt.show()

    # ---------- 3) Support vector slacks ----------
    plt.figure(figsize=(8,5))
    plt.scatter(sv_idx, s[sv_idx])
    plt.title("Support Vectors (sᵢ > 0)")
    plt.xlabel("Sample Index")
    plt.ylabel("Slack Value")
    plt.savefig(f"{output_dir}/03_primal_support_vector_slacks.png")
    plt.show()

    # ---------- 4) Weight vector ----------
    plt.figure(figsize=(8,5))
    plt.bar(range(1, len(w)+1), w)
    plt.title("Weight Vector (w)")
    plt.xlabel("Feature Index")
    plt.ylabel("Weight")
    plt.savefig(f"{output_dir}/04_primal_weight_vector.png")
    plt.show()

    # ---------- 5) Distances to decision boundary ----------
    plt.figure(figsize=(8,5))
    plt.hist(distances, bins=30)
    plt.title("Distances to Decision Boundary |wᵀx + γ| / ||w||")
    plt.xlabel("Distance")
    plt.ylabel("Count")
    plt.savefig(f"{output_dir}/05_primal_distances.png")
    plt.show()

    # ---------- 6) PCA 2D visualization ----------
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)

    plt.figure(figsize=(8,5))
    plt.scatter(X_2d[:, 0], X_2d[:, 1], c=colors, alpha=0.7)
    plt.title("PCA 2D Visualization of Data")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.savefig(f"{output_dir}/06_primal_pca_visualization.png")
    plt.show()


def svm_primal_analysis(ampl):
    # Retrieve variables
    w = np.array([v[1] for v in ampl.get_data("w").toList()])
    gamma = ampl.get_value("gamma")
    s = np.array([v[1] for v in ampl.get_data("s").toList()])
    
    X = np.array([[ampl.get_value(f"X[{i},{j}]") 
                   for j in range(1, len(w)+1)]
                   for i in range(1, len(s)+1)])
    y = np.array([ampl.get_value(f"y[{i}]") for i in range(1, len(s)+1)])

    print("=== Primal SVM Diagnostics ===")
    print("w:", w)
    print("gamma:", gamma)
    print("Dual objective:", ampl.get_value("SVM_objective"))

    svm_plot(X, y, w, gamma, s)

    
def run_svm_primal():
    ampl = AMPL()

    try:
        print("--- Loading SVM primal model ---")
        ampl.read("svm_primal.mod")

        print("--- Loading data ---")
        ampl.readData("breast_cancer.dat")

        print("--- Selecting solver ---")
        ampl.setOption("solver", "cplex")

        print("--- Solving ---")
        ampl.solve()

        print("\n--- Generating Diagnostic Plots ---")
        svm_primal_analysis(ampl)

    except Exception as e:
        print(f"An error occurred: {e}")

    finally:
        ampl.close()

if __name__ == "__main__":
    run_svm_primal()
    