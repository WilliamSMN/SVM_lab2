import numpy as np
from sklearn.datasets import load_breast_cancer

def export_breast_cancer_to_dat(filename="breast_cancer.dat"):
    data = load_breast_cancer()
    X = data.data
    y = data.target  # 0 or 1

    # Convert labels to -1 / +1 for my AMPL model
    y = np.where(y == 0, -1, 1)

    m, n = X.shape

    with open(filename, "w") as f:
        f.write(f"param m := {m};\n")
        f.write(f"param n := {n};\n")
        f.write("param nu := 1;\n\n")

        # Write X matrix
        f.write("param X : ")
        f.write(" ".join(str(j+1) for j in range(n)))
        f.write(" :=\n")

        for i in range(m):
            row = " ".join(f"{X[i,j]:.6f}" for j in range(n))
            f.write(f"{i+1}\t{row}\n")
        f.write(";\n\n")

        # Write labels
        f.write("param y :=\n")
        for i in range(m):
            f.write(f"{i+1}\t{y[i]}\n")
        f.write(";\n")

    print(f"✔ Dataset exported to {filename}")

export_breast_cancer_to_dat()
