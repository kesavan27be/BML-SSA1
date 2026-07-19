import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# =====================================================
# Load Dataset
# =====================================================

DATASET = "diabetic_retinopathy.csv"

try:
    df = pd.read_csv(DATASET)
except FileNotFoundError:
    print("Error: diabetic_retinopathy.csv not found.")
    exit()

print("Dataset Loaded Successfully!")

# =====================================================
# Data Cleaning
# =====================================================

# Replace infinity values with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Numeric columns
numeric = df.select_dtypes(include=np.number)

# Fill missing values with median
for col in numeric.columns:
    df[col] = df[col].fillna(df[col].median())

numeric = df.select_dtypes(include=np.number)

# =====================================================
# Dataset Information
# =====================================================

with open("dataset_information.txt", "w") as f:

    f.write("DIABETIC RETINOPATHY DATASET ANALYSIS\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Shape : {df.shape}\n\n")

    f.write("Columns\n")
    f.write(str(df.columns.tolist()))
    f.write("\n\n")

    f.write("Data Types\n")
    f.write(str(df.dtypes))
    f.write("\n\n")

    f.write("Missing Values\n")
    f.write(str(df.isnull().sum()))

# =====================================================
# Missing Values
# =====================================================

df.isnull().sum().to_csv("missing_values.csv")

# =====================================================
# Statistical Summary
# =====================================================

df.describe(include='all').to_csv("statistical_summary.csv")

# =====================================================
# Correlation Matrix
# =====================================================

if not numeric.empty:
    corr = numeric.corr()
    corr.to_csv("correlation_matrix.csv")

# =====================================================
# Histograms
# =====================================================

if not numeric.empty:

    valid_cols = []

    for col in numeric.columns:
        values = numeric[col].dropna()

        if len(values) > 1 and np.isfinite(values).all():
            valid_cols.append(col)

    if valid_cols:

        numeric[valid_cols].hist(figsize=(15,12))

        plt.tight_layout()

        plt.savefig("histograms.png")

        plt.close()

# =====================================================
# Boxplots
# =====================================================

if not numeric.empty and valid_cols:

    rows = (len(valid_cols)+2)//3

    numeric[valid_cols].plot(
        kind="box",
        subplots=True,
        layout=(rows,3),
        figsize=(15,5*rows),
        sharex=False
    )

    plt.tight_layout()

    plt.savefig("boxplots.png")

    plt.close()

# =====================================================
# Correlation Heatmap
# =====================================================

if not numeric.empty:

    plt.figure(figsize=(10,8))

    plt.imshow(corr,
               cmap="coolwarm",
               interpolation="nearest")

    plt.colorbar()

    plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
    )

    plt.yticks(
        range(len(corr.columns)),
        corr.columns
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.savefig("correlation_heatmap.png")

    plt.close()

# =====================================================
# Missing Values Plot
# =====================================================

plt.figure(figsize=(10,5))

df.isnull().sum().plot(kind="bar")

plt.title("Missing Values")

plt.xlabel("Columns")

plt.ylabel("Count")

plt.tight_layout()

plt.savefig("missing_values.png")

plt.close()

# =====================================================
# Class Distribution
# =====================================================

possible_targets = [
    "class",
    "label",
    "target",
    "grade",
    "level",
    "diagnosis",
    "retinopathy",
    "Outcome"
]

target = None

for col in possible_targets:
    if col in df.columns:
        target = col
        break

if target:

    plt.figure(figsize=(6,5))

    df[target].value_counts().plot(kind="bar")

    plt.title("Disease Severity Distribution")

    plt.xlabel(target)

    plt.ylabel("Count")

    plt.tight_layout()

    plt.savefig("class_distribution.png")

    plt.close()

# =====================================================
# Unique Values
# =====================================================

pd.DataFrame({
    "Column": df.columns,
    "Unique Values":[df[c].nunique() for c in df.columns]
}).to_csv("unique_values.csv", index=False)

# =====================================================
# Data Types
# =====================================================

pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str)
}).to_csv("data_types.csv", index=False)

# =====================================================
# First Five Rows
# =====================================================

df.head().to_csv("first_five_rows.csv", index=False)

# =====================================================
# Completed
# =====================================================

print("\n" + "="*60)
print("DIABETIC RETINOPATHY DATASET ANALYSIS COMPLETED")
print("="*60)

print("\nGenerated Files:")
print("-------------------------------")
print("dataset_information.txt")
print("missing_values.csv")
print("statistical_summary.csv")
print("correlation_matrix.csv")
print("unique_values.csv")
print("data_types.csv")
print("first_five_rows.csv")
print("histograms.png")
print("boxplots.png")
print("correlation_heatmap.png")
print("missing_values.png")
print("class_distribution.png")
print("-------------------------------")
print("All files are saved in the current folder.")
