"""Учебные реализации моделей на NumPy."""
import numpy as np


class Neighbors:
    def __init__(self, classification, k=5):
        self.classification = classification
        self.k = k

    def fit(self, X, y):
        self.X, self.y = np.asarray(X), np.asarray(y)
        return self

    def predict(self, X):
        distances = ((X[:, None, :] - self.X[None, :, :]) ** 2).sum(axis=2)
        indices = np.argsort(distances, axis=1, kind="stable")[:, :self.k]
        targets = self.y[indices]
        if self.classification:
            return np.array([np.bincount(row).argmax() for row in targets])
        return targets.mean(axis=1)


class LinearModel:
    def __init__(self, classification, alpha=0.0):
        self.classification = classification
        self.alpha = alpha

    def fit(self, X, y):
        X = np.column_stack((np.ones(len(X)), X))
        penalty = np.ones(X.shape[1])
        penalty[0] = 0
        if not self.classification:
            regularizer = np.diag(np.sqrt(self.alpha * penalty))
            self.weights = np.linalg.lstsq(
                np.vstack((X, regularizer)), np.r_[y, np.zeros(X.shape[1])], rcond=None
            )[0]
            return self
        self.classes, labels = np.unique(y, return_inverse=True)
        target = np.eye(len(self.classes))[labels]
        self.weights = np.zeros((X.shape[1], len(self.classes)))
        # Верхняя граница гладкости обеспечивает устойчивый шаг.
        step = len(X) / (np.linalg.norm(X, ord=2) ** 2 + self.alpha)
        for _ in range(1400):
            gradient = X.T @ (softmax(X @ self.weights) - target)
            gradient += self.alpha * penalty[:, None] * self.weights
            self.weights -= step * gradient / len(X)
        return self

    def predict(self, X):
        scores = np.column_stack((np.ones(len(X)), X)) @ self.weights
        if self.classification:
            return self.classes[scores.argmax(axis=1)]
        return scores


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class Tree:
    def __init__(self, classification, depth=None, leaf=1, features=None, rng=None):
        self.classification = classification
        self.depth = depth
        self.leaf = leaf
        self.features = features
        self.rng = np.random.default_rng(42) if rng is None else rng

    def fit(self, X, y):
        self.classes, encoded = np.unique(y, return_inverse=True) if self.classification else (None, None)
        targets = np.eye(len(self.classes))[encoded] if self.classification else np.asarray(y, float)[:, None]
        self.root = self._grow(X, targets, 0)
        return self

    def _grow(self, X, y, depth):
        n = len(y)
        value = y.mean(axis=0)
        if self.classification:
            value = self.classes[value.argmax()]
        else:
            value = value.item()
        if (self.depth is not None and depth >= self.depth) or n < 2 * self.leaf:
            return value
        if np.all(y == y[0]):
            return value

        # При фиксированном узле минимизация Gini или SSE равна максимизации
        # суммы квадратов накопленных статистик дочерних узлов.
        positions = np.arange(self.leaf, n - self.leaf + 1)
        total = y.sum(axis=0)
        best = (np.dot(total, total) / n + 1e-9, None, None)
        features = np.arange(X.shape[1])
        if self.features is not None:
            features = self.rng.choice(features, self.features, replace=False)
        for feature in features:
            order = np.argsort(X[:, feature], kind="stable")
            sorted_x = X[order, feature]
            cuts = positions[sorted_x[positions - 1] < sorted_x[positions]]
            if not len(cuts):
                continue
            left = np.cumsum(y[order], axis=0)[cuts - 1]
            right = total - left
            quality = (left ** 2).sum(axis=1) / cuts + (right ** 2).sum(axis=1) / (n - cuts)
            index = quality.argmax()
            if quality[index] > best[0]:
                cut = cuts[index]
                best = (quality[index], feature, (sorted_x[cut - 1] + sorted_x[cut]) / 2)
        _, feature, threshold = best
        if feature is None:
            return value
        mask = X[:, feature] <= threshold
        return (feature, threshold, self._grow(X[mask], y[mask], depth + 1),
                self._grow(X[~mask], y[~mask], depth + 1))

    def predict(self, X):
        def descend(row):
            node = self.root
            while isinstance(node, tuple):
                feature, threshold, left, right = node
                node = left if row[feature] <= threshold else right
            return node
        return np.array([descend(row) for row in X])


class Forest:
    def __init__(self, classification, trees=24, depth=None, leaf=1, max_features=None):
        self.classification = classification
        self.trees = trees
        self.depth = depth
        self.leaf = leaf
        self.max_features = max_features

    def fit(self, X, y):
        rng = np.random.default_rng(42)
        features = X.shape[1]
        if self.max_features == "sqrt":
            features = max(1, int(np.sqrt(features)))
        self.models = []
        for _ in range(self.trees):
            sample = rng.integers(len(X), size=len(X))
            model = Tree(self.classification, self.depth, self.leaf, features, rng)
            self.models.append(model.fit(X[sample], y[sample]))
        return self

    def predict(self, X):
        predictions = np.array([model.predict(X) for model in self.models]).T
        if self.classification:
            return np.array([np.bincount(row).argmax() for row in predictions])
        return predictions.mean(axis=1)


class Boosting:
    def __init__(self, classification, trees=30, depth=2, rate=0.1):
        self.classification = classification
        self.trees = trees
        self.depth = depth
        self.rate = rate

    def fit(self, X, y):
        if self.classification:
            self.classes, indices = np.unique(y, return_inverse=True)
            target = np.eye(len(self.classes))[indices]
            self.initial = np.log(target.mean(axis=0))
        else:
            target = y[:, None]
            self.initial = target.mean(axis=0)
        scores = np.tile(self.initial, (len(X), 1))
        self.stages = []
        for _ in range(self.trees):
            residuals = target - (softmax(scores) if self.classification else scores)
            models = []
            for column in range(residuals.shape[1]):
                tree = Tree(False, self.depth).fit(X, residuals[:, column])
                scores[:, column] += self.rate * tree.predict(X)
                models.append(tree)
            self.stages.append(models)
        return self

    def predict(self, X):
        scores = np.tile(self.initial, (len(X), 1))
        for models in self.stages:
            scores += self.rate * np.column_stack([model.predict(X) for model in models])
        if self.classification:
            return self.classes[scores.argmax(axis=1)]
        return scores[:, 0]

