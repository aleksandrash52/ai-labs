"""Общие данные, конфигурации и протокол оценки."""
import numpy as np
import pandas as pd
from statsmodels.datasets import engel, star98
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from models import Neighbors, LinearModel, Tree, Forest, Boosting

SEED = 42
TASKS = ("Классификация", "Регрессия")
VARIANTS = ("sklearn базовый", "sklearn улучшенный", "NumPy базовый", "NumPy улучшенный")
NAMES = ("KNN", "Логистическая и линейная регрессии", "Решающее дерево",
         "Случайный лес", "Градиентный бустинг")


def dataset(classification):
    if classification:
        district = star98.load_pandas()
        features = ["AVYRSEXP", "AVSALK", "PERSPENK", "PTRATIO", "PCTAF", "PCTCHRT", "PCTYRRND"]
        X = district.exog[features].to_numpy()
        y = (district.endog["NABOVE"] > district.endog["NBELOW"]).to_numpy(dtype=int)
        return X, y
    households = engel.load_pandas().data
    return households[["income"]].to_numpy(), households["foodexp"].to_numpy()


def split(classification):
    X, y = dataset(classification)
    return train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y if classification else None
    )


def configuration(lab, c):
    # Возвращаем базовую модель, фабрику собственной модели и сетку sklearn.
    if lab == 1:
        model = KNeighborsClassifier() if c else KNeighborsRegressor()
        return model, lambda p: Neighbors(c, p["n_neighbors"]), {"n_neighbors": [3, 5, 9, 17]}
    if lab == 2:
        if c:
            model = LogisticRegression(max_iter=3000, C=1.0)
            return model, lambda p: LinearModel(c, 1 / p["C"]), {"C": [0.01, 0.1, 1, 10]}
        return LinearRegression(), lambda p: LinearModel(c, p.get("alpha", 0)), {}
    if lab == 3:
        model = DecisionTreeClassifier if c else DecisionTreeRegressor
        return model(random_state=SEED), lambda p: Tree(c, p["max_depth"], p["min_samples_leaf"]), {
            "max_depth": [3, 6, None], "min_samples_leaf": [1, 4, 10]
        }
    if lab == 4:
        model = RandomForestClassifier if c else RandomForestRegressor
        return model(n_estimators=24, random_state=SEED), lambda p: Forest(
            c, p["n_estimators"], p["max_depth"], p["min_samples_leaf"], p["max_features"]
        ), {"n_estimators": [24, 48], "max_depth": [5, None],
            "min_samples_leaf": [1, 4], "max_features": ["sqrt", 1.0]}
    model = GradientBoostingClassifier if c else GradientBoostingRegressor
    return model(n_estimators=30, max_depth=2, random_state=SEED), lambda p: Boosting(
        c, p["n_estimators"], p["max_depth"], p["learning_rate"]
    ), {"n_estimators": [30, 60], "max_depth": [1, 2, 3], "learning_rate": [0.05, 0.15]}


def metrics(y, pred, c):
    if c:
        return {"F1 macro": f1_score(y, pred, average="macro"),
                "Accuracy": accuracy_score(y, pred)}
    return {"MAE": mean_absolute_error(y, pred),
            "RMSE": root_mean_squared_error(y, pred), "R²": r2_score(y, pred)}


def baseline(lab, c, data):
    X_train, X_test, y_train, y_test = data
    model, own, _ = configuration(lab, c)
    library = model.fit(X_train, y_train)
    custom = own(model.get_params()).fit(X_train, y_train)
    return metrics(y_test, library.predict(X_test), c), metrics(y_test, custom.predict(X_test), c)


def improve(lab, c, data):
    X_train, X_test, y_train, y_test = data
    model, own, grid = configuration(lab, c)
    scoring = "f1_macro" if c else "neg_mean_absolute_error"
    folds = (StratifiedKFold if c else KFold)(n_splits=5, shuffle=True, random_state=SEED)
    scalers = ["passthrough", StandardScaler()] if lab <= 2 else ["passthrough"]
    candidates = {"scale": scalers, **{"model__" + key: values for key, values in grid.items()}}
    if lab == 2 and not c:
        candidates = [
            {"scale": scalers, "model": [LinearRegression()]},
            {"scale": scalers, "model": [Ridge()], "model__alpha": [0.001, 0.1, 1, 10, 100]},
        ]
    pipe = Pipeline([("scale", "passthrough"), ("model", model)])
    search = GridSearchCV(pipe, candidates, cv=folds, scoring=scoring, error_score="raise")
    search.fit(X_train, y_train)
    sign = 1 if c else -1
    trials = pd.DataFrame({
        "Параметры": [str(p) for p in search.cv_results_["params"]],
        "Среднее CV": sign * search.cv_results_["mean_test_score"],
        "Стандартное отклонение CV": search.cv_results_["std_test_score"],
        "Ранг": search.cv_results_["rank_test_score"],
    }).sort_values("Ранг")
    selected = search.best_estimator_
    prep = selected[:-1]
    custom = own(selected[-1].get_params()).fit(prep.transform(X_train), y_train)
    return (trials, search.best_params_, metrics(y_test, selected.predict(X_test), c),
            metrics(y_test, custom.predict(prep.transform(X_test)), c))


def comparison(lab, c, base, tuned):
    scores = (base[0], tuned[2], base[1], tuned[3])
    return pd.DataFrame([{"Алгоритм": NAMES[lab - 1], "Задача": TASKS[0 if c else 1],
                          "Вариант": variant, **score}
                         for variant, score in zip(VARIANTS, scores)])


def report(rows, c):
    metric = "F1 macro" if c else "MAE"
    library, improved, own, own_improved = rows[metric].to_numpy()
    sign = 1 if c else -1
    for label, change in (
        ("Эффект подбора sklearn", sign * (improved - library)),
        ("Разница собственной и библиотечной моделей на базовых настройках", sign * (own - library)),
        ("Эффект переноса настроек на собственную модель", sign * (own_improved - own)),
        ("Разница собственной и библиотечной моделей после подбора", sign * (own_improved - improved)),
    ):
        direction = "выше качество" if change > 1e-8 else "ниже качество" if change < -1e-8 else "равное качество"
        print(f"{label}. {metric}: изменение по направлению улучшения {change:+.4f} ({direction}).")

