# preprocess_custom.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# Load dataset (chunked loading for large CSVs)
# ---------------------------------------------------------
def load_dataset(file_path, chunksize=500000):
    """
    Load large CSV file using chunks to avoid memory errors.
    Automatically removes spaces from column names.
    """
    print("📥 Loading dataset...")
    chunks = []

    for chunk in pd.read_csv(file_path, chunksize=chunksize, low_memory=False):
        chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)
    print(f"✔ Loaded {len(df)} rows")

    # Clean column names
    df.columns = [c.strip() for c in df.columns]
    print("✔ Cleaned column names")

    return df


# ---------------------------------------------------------
# Clean data
# ---------------------------------------------------------
def clean_data(df):
    """
    Basic cleaning:
    - Drop duplicates
    - Replace inf with NaN
    - Fill NaN with 0
    """
    df = df.drop_duplicates()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.fillna(0)
    print("✔ Cleaned NaN & infinite values")

    return df


# ---------------------------------------------------------
# Normalize numeric columns
# ---------------------------------------------------------
def normalize_data(df, numeric_cols=None):
    """
    Normalizes ALL numeric columns to the range [0,1].
    """
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    # Avoid overflow
    df[numeric_cols] = df[numeric_cols].clip(lower=-1e10, upper=1e10)

    scaler = MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    print("✔ Normalized numeric columns")
    return df


# ---------------------------------------------------------
# Encode labels (Binary: 0 = benign, 1 = attack)
# ---------------------------------------------------------
def encode_labels(df, target_column=None):
    """
    Auto-detects label column from possible names.
    Converts labels to binary:
       benign → 0
       any attack → 1
    """

    # Auto-detect target column
    possible_cols = ["Label", "Class", "Attack", "attack", "category"]
    if target_column is None:
        found = [c for c in possible_cols if c in df.columns]
        if not found:
            raise ValueError(f"❌ No target label column found. Checked: {possible_cols}")
        target_column = found[0]

    print(f"✔ Using target column: {target_column}")

    # Binary encoding
    df[target_column] = df[target_column].apply(
        lambda x: 0 if str(x).lower() == "benign" else 1
    )

    print("✔ Encoded labels → (0 = benign, 1 = attack)")
    return df, target_column


# ---------------------------------------------------------
# Train-test split
# ---------------------------------------------------------
def split_data(df, target_column, test_size=0.2, random_state=42):
    """
    Stratified split so that train/test maintain attack/benign balance.
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print("✔ Split dataset into train & validation sets")
    return X_train, X_val, y_train, y_val


# ---------------------------------------------------------
# Balancing data by oversampling minority class (binary)
# ---------------------------------------------------------
def balance_data(X, y):
    """
    Oversamples minority class to balance dataset.
    Works only for binary classification.
    """
    class_counts = y.value_counts()

    if len(class_counts) != 2:
        print("⚠ Dataset is not binary → Skipping oversampling")
        return X, y

    max_count = class_counts.max()
    dfs = []

    for cls in class_counts.index:
        X_cls = X[y == cls]
        y_cls = y[y == cls]

        repeats = max_count // len(X_cls)
        remainder = max_count % len(X_cls)

        X_rep = pd.concat([X_cls] * repeats + [X_cls.sample(n=remainder, replace=True)], ignore_index=True)
        y_rep = pd.concat([y_cls] * repeats + [y_cls.sample(n=remainder, replace=True)], ignore_index=True)

        dfs.append((X_rep, y_rep))

    X_bal = pd.concat([d[0] for d in dfs], ignore_index=True)
    y_bal = pd.concat([d[1] for d in dfs], ignore_index=True)

    print(f"✔ Balanced dataset → {len(X_bal)} samples")
    return X_bal, y_bal


# ---------------------------------------------------------
# Standalone test (optional)
# ---------------------------------------------------------
if __name__ == "__main__":
    file_path = r"C:\Users\Ishita\OneDrive\Desktop\MAJOR-1\CIC-IDS2017\data\CICIDS2017_merged.csv"

    df = load_dataset(file_path)
    df = clean_data(df)
    df, target_column = encode_labels(df)
    df = normalize_data(df)

    X_train, X_test, y_train, y_test = split_data(df, target_column)
    X_train, y_train = balance_data(X_train, y_train)

    print("Test run complete.")
