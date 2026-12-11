import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_data


SEED = 42          
TEST_FRACTION = 0.20      
COLUMNS_TO_SCALE = ["Time", "Amount"]


def clean_data(df):
    """Drop completely empty rows and duplicate rows; make Class an int."""
    rows_at_start = len(df)

    df = df.dropna(how="all")      
    df = df.drop_duplicates()      
    df = df.reset_index(drop=True) 
    df["Class"] = df["Class"].astype(int)

    print(f"Cleaning: {rows_at_start} rows -> {len(df)} rows")
    return df


def separate_inputs_and_answer(df):
    """Return X (all columns except Class) and y (the Class column)."""
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y


def make_train_test_split(X, y):
    """Split into training and testing parts.

    stratify=y -> both parts get the same share of fraud cases.
    random_state -> the split is the same every time we run it.
    """
    return train_test_split(
        X,
        y,
        test_size=TEST_FRACTION,
        random_state=SEED,
        stratify=y,
    )

def scale_columns(X_train, X_test):
    """Scale Time and Amount (mean 0, standard deviation 1).

    The scaler LEARNS only from the training data (fit), then the same
    numbers are APPLIED to the test data (transform). Learning from the
    test data would be "data leakage" and would make results look too good.
    """
    scaler = StandardScaler()

    train_scaled = X_train.copy() 
    test_scaled = X_test.copy()

    train_scaled[COLUMNS_TO_SCALE] = scaler.fit_transform(X_train[COLUMNS_TO_SCALE])
    test_scaled[COLUMNS_TO_SCALE] = scaler.transform(X_test[COLUMNS_TO_SCALE])

    return train_scaled, test_scaled, scaler

def get_train_test_data(path=None):
    """Run every step and return: X_train, X_test, y_train, y_test.

    Other modules use it like this:
        from src.preprocess import get_train_test_data
        X_train, X_test, y_train, y_test = get_train_test_data()
    """
    df = load_data() if path is None else load_data(path)
    df = clean_data(df)
    X, y = separate_inputs_and_answer(df)
    X_train, X_test, y_train, y_test = make_train_test_split(X, y)
    X_train, X_test, _ = scale_columns(X_train, X_test)
    return X_train, X_test, y_train, y_test


def show_summary(X_train, X_test, y_train, y_test):
    """Print how big each part is and how much fraud it holds."""
    print("Training rows:", len(X_train), "| Testing rows:", len(X_test))
    print(f"Fraud in training: {y_train.sum()} ({y_train.mean() * 100:.3f}%)")
    print(f"Fraud in testing:  {y_test.sum()} ({y_test.mean() * 100:.3f}%)")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_train_test_data()
    show_summary(X_train, X_test, y_train, y_test)
    print("\nScaled training columns (mean should be ~0, std ~1):")
    print(X_train[COLUMNS_TO_SCALE].agg(["mean", "std"]).round(3))
