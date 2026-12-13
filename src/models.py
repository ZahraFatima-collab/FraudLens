import time

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from src.preprocess import get_train_test_data



RANDOM_STATE = 42   # same number everywhere, so results can be repeated


def train_decision_tree(X_train, y_train, class_weight=None, max_depth=None):
    """Train a Decision Tree.

    class_weight="balanced" tells the tree that a fraud case is much more
    important than a normal one (fraud is only ~0.17% of the data).
    max_depth=None lets the tree grow until it cannot split any more.
    """
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model

def train_knn(X_train, y_train, n_neighbors=5):
    model = KNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def train_all_models(X_train, y_train):
    """Train every model we compare. Returns a dictionary: name -> model."""
    models = {}

    start = time.time()
    models["Decision Tree"] = train_decision_tree(X_train, y_train)
    print(f"Decision Tree trained in {time.time() - start:.1f} s")

    start = time.time()
    models["Decision Tree (balanced)"] = train_decision_tree(
        X_train, y_train, class_weight="balanced")
    print(f"Decision Tree (balanced) trained in {time.time() - start:.1f} s")

    start = time.time()
    models["KNN"] = train_knn(X_train, y_train)
    print(f"KNN trained in {time.time() - start:.1f} s")

    return models

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_train_test_data()

    models = train_all_models(X_train, y_train)

    print()
    for name, model in models.items():
        predicted = model.predict(X_test)
        print(f"{name}: predicted {predicted.sum()} frauds "
              f"(real number: {y_test.sum()})")