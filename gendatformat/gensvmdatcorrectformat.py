raw_dat = "data1000.dat"
output = "formatted_data1000.dat"

print(f"Reading raw data from: {raw_dat}")

x_rows = []
y_rows = []
index = 1

try:
    with open(raw_dat, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

except FileNotFoundError:
    print(f"ERROR: The raw data file '{raw_dat}' was not found. Please create it or check the path.")
    exit()

for line in lines:
    parts = line.split()

    if len(parts) != 5:
        print(f"Warning: Skipping malformed line (expected 5 columns): {line}")
        continue

    f1, f2, f3, f4, label = parts

    clean_label = label.replace('*', '')
    
    x_rows.append(f"{index}\t{f1}\t{f2}\t{f3}\t{f4}")

    y_rows.append(f"{index}\t{clean_label}")
    
    index += 1

num_samples = index - 1
print(f"Successfully processed {num_samples} samples.")

if num_samples == 0:
    print("No valid data rows were found. Aborting file generation.")
    exit()

with open(output, "w") as out:

    out.write(f"param n := 4; # Number of features\n")
    out.write(f"param m := {num_samples}; # Number of samples\n\n")
    out.write("param nu := 1;\n\n")
    out.write("param X: 1 2 3 4 :=\n")
    for row in x_rows:
        out.write(row + "\n")
    out.write(";\n\n")

    out.write("param y :=\n")
    for row in y_rows:
        out.write(row + "\n")
    out.write(";\n") 

print(f"AMPL formatted data saved to {output}. It contains {num_samples} samples.")