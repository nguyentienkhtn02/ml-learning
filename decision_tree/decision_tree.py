import numpy as np
import pandas as pd
from collections import Counter
class DecisionTree:
        def __init__(self, max_depth = 0):
                self.max_depth = max_depth
                self.tree = None

        
        def gini_impurity(self, y):
                total = len(y)
                if total == 0:
                        return 0.0
                counts = Counter(y)
                return 1.0 - sum((count / total) ** 2 for count in counts.values())
        
        def split_dataset(self, X, y, feature, threshold):
                #find the row numbers where feature is less than threshold
                row_numbers = [i for i, row in enumerate(X) if row[feature] <= threshold]
                X_left = [X[i] for i in row_numbers]
                y_left = [y[i] for i in row_numbers]
                X_right = [X[i] for i in range(len(X)) if i not in set(row_numbers)]
                y_right = [y[i] for i in range(len(y)) if i not in set(row_numbers)]
                return X_left, y_left, X_right, y_right
        
        def calculate_split_gini(self, y_left, y_right):
                return self.gini_impurity(y_left), self.gini_impurity(y_right)
        
        def find_best_split(self, X,y):
                X = np.asarray(X)
                y = np.asarray(y)
                best_gain = 0
                best_feature = None
                best_threshold = None
                parent_impurity = self.gini_impurity(y)
                n_features = X.shape[1]
                for j in range(n_features):
                        thresholds = set(X[:,j])
                        
                        for thre in thresholds:
                                X_left, y_left, X_right, y_right = self.split_dataset(X, y, j,thre)
                                if len(y_left) == 0 or len(y_right) == 0:
                                        continue
                                l,r = self.calculate_split_gini(y_left, y_right)
                                weighted_impurity = len(y_left)*l/len(y) + len(y_right)*r/len(y)
                                gain = parent_impurity - weighted_impurity
                                if gain > best_gain:
                                        best_gain = gain
                                        best_threshold = thre
                                        best_feature = j
                return best_feature,best_threshold

        def most_common_label(self, y):
                values, counts = np.unique(y, return_counts=True)
                return values[np.argmax(counts)]
        
        def build_tree(self, X, y, depth=0):
                MAX_DEPTH = 5
                MIN_SAMPLES_SPLIT = 2
             
                n_samples = len(y)
                n_classes = len(np.unique(y))
                if (
                        n_samples < MIN_SAMPLES_SPLIT or
                        n_classes == 1 or 
                        depth >= MAX_DEPTH
                ):
                
                        return {"leaf": True, "value": self.most_common_label(y)}
                best_feature, best_threshold = self.find_best_split(X, y)
                if best_feature is None:
                        return {"leaf": True, "value": self.most_common_label(y)}
                
                X_left, y_left, X_right, y_right = self.split_dataset(
                        X, y, best_feature, best_threshold
                )

                if len(y_left) == 0 or len(y_right) == 0:
                        return {"leaf": True, "value": self.most_common_label(y)}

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
                        "right": right_subtree,
                }
        # Train the model
        def fit(self, X, y):
                X = np.asarray(X)
                y = np.asarray(y)
                self.tree = self.build_tree(X, y)

        def predict_tree(self, tree, sample):
               
                if tree['leaf']:
                        return tree['value']
                feature = tree['feature']
                threshold = tree['threshold']
                if(sample[feature] <= threshold):
                        return self.predict_tree(tree['left'], sample)
                else:
                        return self.predict_tree(tree['right'], sample)

        def predict(self, X):

                X = np.asarray(X)

                return np.array([
                        self.predict_tree(self.tree, sample)
                        for sample in X
                ])