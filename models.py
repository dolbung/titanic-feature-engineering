"""Small NumPy implementations of binary classifiers used in this analysis."""

import numpy as np


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -40, 40)))


class LogisticRegression:
    def __init__(self, penalty=1.0):
        self.penalty = penalty

    def fit(self, x, y):
        design = np.column_stack([np.ones(len(x)), x])
        self.weights = np.zeros(design.shape[1])
        regularizer = np.diag([0, *([self.penalty] * x.shape[1])])

        def loss(weights):
            logits = design @ weights
            return (
                np.sum(np.logaddexp(0, logits) - y * logits)
                + 0.5 * weights @ regularizer @ weights
            )

        for _ in range(100):
            probabilities = sigmoid(design @ self.weights)
            curvature = probabilities * (1 - probabilities)
            gradient = design.T @ (probabilities - y) + regularizer @ self.weights
            hessian = (design.T * curvature) @ design + regularizer
            update = np.linalg.solve(hessian, gradient)
            if np.max(np.abs(update)) < 1e-7:
                break
            rate = 1.0
            current_loss = loss(self.weights)
            while loss(self.weights - rate * update) > current_loss and rate > 1e-8:
                rate *= 0.5
            self.weights -= rate * update
        return self

    def predict_proba(self, x):
        return sigmoid(self.weights[0] + x @ self.weights[1:])


class RandomForest:
    def __init__(self, depth=6, min_leaf=4, n_trees=60, seed=42):
        self.depth = depth
        self.min_leaf = min_leaf
        self.n_trees = n_trees
        self.seed = seed

    def fit(self, x, y):
        rng = np.random.default_rng(self.seed)
        self.trees = []
        for _ in range(self.n_trees):
            rows = rng.integers(len(y), size=len(y))
            self.trees.append(self._grow(x[rows], y[rows], 0, rng))
        return self

    def _grow(self, x, y, level, rng):
        count = len(y)
        probability = y.mean()
        if level == self.depth or count < 2 * self.min_leaf or probability in (0, 1):
            return float(probability)

        feature_count = max(1, int(np.sqrt(x.shape[1])))
        best_loss = count * probability * (1 - probability) * 2
        best_split = None
        for feature in rng.choice(x.shape[1], size=feature_count, replace=False):
            order = np.argsort(x[:, feature], kind="stable")
            values = x[order, feature]
            boundaries = np.flatnonzero(np.diff(values) > 0) + 1
            left_count = boundaries[
                (boundaries >= self.min_leaf) & (boundaries <= count - self.min_leaf)
            ]
            if len(left_count) == 0:
                continue
            left_positive = np.cumsum(y[order])[left_count - 1]
            right_positive = y.sum() - left_positive
            right_count = count - left_count
            loss = 2 * (
                left_positive * (1 - left_positive / left_count)
                + right_positive * (1 - right_positive / right_count)
            )
            best = int(loss.argmin())
            if loss[best] < best_loss - 1e-12:
                best_loss = loss[best]
                split = left_count[best]
                lower, upper = values[split - 1], values[split]
                midpoint = lower + (upper - lower) / 2
                threshold = min(midpoint, np.nextafter(upper, lower))
                best_split = int(feature), float(threshold)
        if best_split is None:
            return float(probability)
        feature, threshold = best_split
        left = x[:, feature] <= threshold
        return (
            feature,
            threshold,
            self._grow(x[left], y[left], level + 1, rng),
            self._grow(x[~left], y[~left], level + 1, rng),
        )

    def _predict_tree(self, tree, x):
        if isinstance(tree, float):
            return np.full(len(x), tree)
        feature, threshold, left, right = tree
        go_left = x[:, feature] <= threshold
        scores = np.empty(len(x))
        scores[go_left] = self._predict_tree(left, x[go_left])
        scores[~go_left] = self._predict_tree(right, x[~go_left])
        return scores

    def predict_proba(self, x):
        return np.mean([self._predict_tree(tree, x) for tree in self.trees], axis=0)
