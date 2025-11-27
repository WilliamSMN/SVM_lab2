import os
import numpy as np
import matplotlib.pyplot as plt
from amplpy import AMPL

def svm_plot(X, y, w, gamma, s):
    

    # Compute decision values
    decision_values = X.dot(w) + gamma
    norm_w = np.linalg.norm(w)
    distances = np.abs(decision_values) / norm_w
    sv_idx = np.where(s > 1e-3)[0]

    # Create the big figure
    fig, axs = plt.subplots(3, 2)
    fig.suptitle("SVM Primal Global Diagnostic Overview", fontsize=20)

    # 1) Histogram of slack variables
    axs[0, 0].hist(s, bins=30, color="skyblue")
    axs[0, 0].set_title("Slack Variable Distribution (sᵢ)")
    axs[0, 0].set_xlabel("Slack")
    axs[0, 0].set_ylabel("Count")

    # 2) Decision values scatter plot
    colors = ["red" if label == -1 else "blue" for label in y]
    axs[0, 1].scatter(range(len(decision_values)), decision_values, c=colors)
    axs[0, 1].axhline(1, ls="--", color="gray")
    axs[0, 1].axhline(0, ls="-", color="black")
    axs[0, 1].axhline(-1, ls="--", color="gray")
    axs[0, 1].set_title("Decision Values wᵀx + γ")
    axs[0, 1].set_xlabel("Sample Index")
    axs[0, 1].set_ylabel("Decision Value")

    # 3) Support vector slack plot
    axs[1, 0].scatter(sv_idx, s[sv_idx], color="purple")
    axs[1, 0].set_title("Support Vectors (sᵢ > 0)")
    axs[1, 0].set_xlabel("Sample Index")
    axs[1, 0].set_ylabel("Slack Value")

    # 4) Weight vector bar plot
    axs[1, 1].bar(range(1, len(w)+1), w, color="orange")
    axs[1, 1].set_title("Weight Vector (w)")
    axs[1, 1].set_xlabel("Feature Index")
    axs[1, 1].set_ylabel("Weight")

    # 5) Distances to the decision boundary
    axs[2, 0].hist(distances, bins=30, color="green")
    axs[2, 0].set_title("Distances to Decision Boundary |wᵀx + γ| / ||w||")
    axs[2, 0].set_xlabel("Distance")
    axs[2, 0].set_ylabel("Count")

    # 6) Optional PCA 2D visualization for high-dimensional data
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)

    axs[2, 1].scatter(X_2d[:, 0], X_2d[:, 1], c=colors, alpha=0.7)
    axs[2, 1].set_title("PCA 2D Visualization of Data")
    axs[2, 1].set_xlabel("PCA Component 1")
    axs[2, 1].set_ylabel("PCA Component 2")

    plt.tight_layout()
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
        ampl.readData("formatted_data1000.dat")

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
    