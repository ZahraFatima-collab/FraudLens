import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_data

# ---- Settings (kept at the top so they are easy to find and change) ----
SEED = 42                 # same seed = same random split for everyone
TEST_FRACTION = 0.20      # 20% of rows are kept for testing
COLUMNS_TO_SCALE = ["Time", "Amount"]


# ======================= PART A: cleaning =======================
def clean_data(df):
    """Drop completely empty rows and duplicate rows; make Class an int."""
    rows_at_start = len(df)

    df = df.dropna(how="all")      # a row with NO values at all is useless
    df = df.drop_duplicates()      # keep only the first copy of repeated rows
    df = df.reset_index(drop=True) # renumber rows 0, 1, 2, ...
    df["Class"] = df["Class"].astype(int)

    print(f"Cleaning: {rows_at_start} rows -> {len(df)} rows")
    return df


if __name__ == "__main__":
    data = load_data()
    data = clean_data(data)
    print("Shape after cleaning:", data.shape)