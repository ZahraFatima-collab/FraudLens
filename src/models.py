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

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_train_test_data()

    tree = train_decision_tree(X_train, y_train)
    print("Tree depth:", tree.get_depth(), "| leaves:", tree.get_n_leaves())
    print("Tree: frauds predicted on test set:", tree.predict(X_test).sum(),
          "(real number:", y_test.sum(), ")")

    knn = train_knn(X_train, y_train)
    print("KNN: frauds predicted on test set:", knn.predict(X_test).sum(),
          "(real number:", y_test.sum(), ")")