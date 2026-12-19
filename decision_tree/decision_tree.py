
import numpy as np
from collections import Counter


class DecisionTree:

    def __init__(self, max_depth=5, max_features=None, random_state=None):
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state
        self.tree = None
        self.rng = np.random.default_rng(random_state)

    def gini_impurity(self, y):

        total = len(y)

        if total == 0:
            return 0.0

        counts = Counter(y)

        return 1.0 - sum(
            (count / total) ** 2
            for count in counts.values()
        )

    def split_dataset(self, X, y, feature, threshold):

        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        X_left = X[left_mask]
        y_left = y[left_mask]

        X_right = X[right_mask]
        y_right = y[right_mask]

        return X_left, y_left, X_right, y_right

    def find_best_split(self, X, y):

        best_gain = 0
        best_feature = None
        best_threshold = None

        parent_impurity = self.gini_impurity(y)

        n_features = X.shape[1]

        # Random feature selection
        if self.max_features is None:
            n_selected = n_features

        elif self.max_features == "sqrt":
            n_selected = max(1, int(np.sqrt(n_features)))

        elif isinstance(self.max_features, int):
            n_selected = min(self.max_features, n_features)

        else:
            raise ValueError("Invalid max_features")

        features = self.rng.choice(
            n_features,
            size=n_selected,
            replace=False
        )

        for j in features:

            unique_values = np.unique(X[:, j])

            # Candidate thresholds: midpoints between values
            thresholds = (
                unique_values[:-1] + unique_values[1:]
            ) / 2

            for threshold in thresholds:

                X_left, y_left, X_right, y_right = (
                    self.split_dataset(X, y, j, threshold)
                )

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                left_gini = self.gini_impurity(y_left)
                right_gini = self.gini_impurity(y_right)

                weighted_impurity = (
                    len(y_left) * left_gini +
                    len(y_right) * right_gini
                ) / len(y)

                gain = parent_impurity - weighted_impurity

                if gain > best_gain:

                    best_gain = gain
                    best_feature = j
                    best_threshold = threshold

        return best_feature, best_threshold

    def most_common_label(self, y):

        return Counter(y).most_common(1)[0][0]

    def build_tree(self, X, y, depth=0):
        X = np.asarray(X)
        y = np.asarray(y)
        

        n_samples = len(y)
        n_classes = len(set(y))

        if (
            n_samples < 2 or
            n_classes == 1 or
            depth >= self.max_depth
        ):

            return {
                "leaf": True,
                "value": self.most_common_label(y)
            }

        best_feature, best_threshold = self.find_best_split(X, y)

        if best_feature is None:

            return {
                "leaf": True,
                "value": self.most_common_label(y)
            }

        X_left, y_left, X_right, y_right = (
            self.split_dataset(
                X, y, best_feature, best_threshold
            )
        )

        if len(y_left) == 0 or len(y_right) == 0:

            return {
                "leaf": True,
                "value": self.most_common_label(y)
            }

        left_subtree = self.build_tree(
            X_left, y_left, depth + 1
        )

        right_subtree = self.build_tree(
            X_right, y_right, depth + 1
        )

        return {
            "leaf": False,
            "feature": best_feature,
            "threshold": best_threshold,
            "left": left_subtree,
            "right": right_subtree
        }

    def fit(self, X, y):

        X = np.asarray(X)
        y = np.asarray(y)

        self.tree = self.build_tree(X, y)

        return self

    def predict_tree(self, tree, sample):

        if tree["leaf"]:
            return tree["value"]

        feature = tree["feature"]
        threshold = tree["threshold"]

        if sample[feature] <= threshold:

            return self.predict_tree(
                tree["left"], sample
            )

        else:

            return self.predict_tree(
                tree["right"], sample
            )

    def predict(self, X):

        X = np.asarray(X)

        return np.array([
            self.predict_tree(self.tree, sample)
            for sample in X
        ])
