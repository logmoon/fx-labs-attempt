import pandas as pd

df = pd.read_parquet("output/final/unified_matrix.parquet")

print("=== SHAPE ===")
print(df.shape)

print("\n=== COLUMNS ===")
print(df.columns.tolist())

print("\n=== DTYPES ===")
print(df.dtypes)

print("\n=== HEAD ===")
print(df.head(3))

print("\n=== NULL COUNTS ===")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\n=== TARGET DISTRIBUTION ===")
if 'target' in df.columns:
    print(df['target'].value_counts())

print("\n=== INDEX INFO ===")
print(type(df.index), df.index[:5])
