"""Бинарное решающее дерево с числовыми и категориальными признаками."""

from math import ceil
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def find_best_split(feature_vector, target_vector, *, min_samples_leaf=1):
    """Вернуть допустимые пороги, их критерии Джини и лучший порог с оценкой.

    Метки классов — 0 и 1. Чем ближе критерий к нулю, тем чище потомки.
    Если разделить выборку нельзя, последние два результата равны None.
    """
    feature = np.asarray(feature_vector, dtype=float)
    target = np.asarray(target_vector)
    order = np.argsort(feature, kind="stable")
    values = feature[order]
    n = values.size

    # Допустимый порог находится строго после группы одинаковых значений.
    left_size = np.flatnonzero(values[1:] > values[:-1]) + 1
    left_size = left_size[(left_size >= min_samples_leaf) & (n - left_size >= min_samples_leaf)]
    if left_size.size == 0:
        return np.empty(0), np.empty(0), None, None

    lower, upper = values[left_size - 1], values[left_size]
    thresholds = lower / 2 + upper / 2
    thresholds = np.where(thresholds > lower, thresholds, upper)
    positives = np.cumsum(target[order], dtype=float)
    left_pos = positives[left_size - 1]
    right_pos = positives[-1] - left_pos
    right_size = n - left_size
    # Общий знаменатель устраняет разное округление двух равных сумм долей.
    mixed_pairs = (left_pos * (left_size - left_pos) * right_size
                   + right_pos * (right_size - right_pos) * left_size)
    ginis = (-2 / n) * (mixed_pairs / (left_size * right_size))
    best = np.argmax(ginis)  # При равенстве выбирается первый, наименьший порог.
    return thresholds, ginis, thresholds[best], ginis[best]


def _sample_limit(value, minimum, n, name):
    """Перевести целый размер или долю полной обучающей выборки в число строк."""
    if value is None:
        return minimum
    if isinstance(value, Integral) and value >= minimum:
        return int(value)
    if isinstance(value, Real) and not isinstance(value, Integral) and 0 < value <= 1:
        return max(minimum, ceil(value * n))
    raise ValueError(f"{name} должен быть целым >= {minimum} или долей в (0, 1].")


class DecisionTree(ClassifierMixin, BaseEstimator):
    """feature_types задаёт типы по столбцам или один тип для всей матрицы."""

    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=None)
        self.feature_types_ = (
            [self.feature_types] * X.shape[1] if isinstance(self.feature_types, str) else self.feature_types
        )
        if len(self.feature_types_) != X.shape[1] or any(
            kind not in ("real", "categorical") for kind in self.feature_types_
        ):
            raise ValueError("Для каждого признака укажите 'real' или 'categorical'.")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, Integral) or self.max_depth < 1
        ):
            raise ValueError("max_depth должен быть положительным целым числом или None.")
        self.classes_, encoded = np.unique(y, return_inverse=True)
        if self.classes_.size > 2:
            raise ValueError("Дерево поддерживает бинарную классификацию.")
        self._min_leaf = _sample_limit(self.min_samples_leaf, 1, len(y), "min_samples_leaf")
        self._min_split = _sample_limit(self.min_samples_split, 2, len(y), "min_samples_split")
        self.depth_ = 0
        self._tree = self._fit_node(X, encoded, depth=0)
        return self

    def _fit_node(self, X, y, depth):
        self.depth_ = max(self.depth_, depth)
        counts = np.bincount(y, minlength=2)
        leaf = {"type": "terminal", "class": self.classes_[counts.argmax()]}
        if (counts.min() == 0 or len(y) < max(self._min_split, 2 * self._min_leaf)
                or depth == self.max_depth):
            return leaf

        best_score = -np.inf
        best_rule = None
        for feature, kind in enumerate(self.feature_types_):
            values = X[:, feature]
            if np.all(values == values[0]):
                continue
            if kind == "categorical":
                categories, codes, sizes = np.unique(values, return_inverse=True, return_counts=True)
                rates = np.bincount(codes, weights=y) / sizes
                order = np.argsort(rates, kind="stable")
                ranks = np.empty_like(order)
                ranks[order] = np.arange(len(order))
                values = ranks[codes]
            else:
                values = values.astype(float, copy=False)

            _, _, threshold, score = find_best_split(values, y, min_samples_leaf=self._min_leaf)
            if threshold is None or score <= best_score:
                continue
            best_score = score
            best_mask = values < threshold
            best_rule = {"type": "nonterminal", "feature_split": feature}
            if kind == "categorical":
                best_rule["categories_split"] = frozenset(categories[ranks < threshold])
            else:
                best_rule["threshold"] = threshold

        if best_rule is None:
            return leaf
        best_rule["left_child"] = self._fit_node(X[best_mask], y[best_mask], depth + 1)
        best_rule["right_child"] = self._fit_node(X[~best_mask], y[~best_mask], depth + 1)
        return best_rule

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            value = x[node["feature_split"]]
            if "threshold" in node:
                go_left = float(value) < node["threshold"]
            else:
                go_left = value in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def predict(self, X):
        check_is_fitted(self, "_tree")
        X = validate_data(self, X, reset=False, dtype=None)
        return np.asarray([self._predict_node(row, self._tree) for row in X])
