from sklearn.tree import (
    DecisionTreeClassifier,
    ExtraTreeClassifier
)

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.linear_model import (
    LogisticRegression,
    PassiveAggressiveClassifier,
    Perceptron,
    SGDClassifier
)

from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.multiclass import OneVsRestClassifier


def get_classifiers():
    return {

        # Gaussian Naive Bayes - 1 configuration
        "GaussianNB": [
            GaussianNB(
                priors=[0.1] * 10,
                var_smoothing=1e-9
            )
        ],

        # Extra Tree - 3 configurations
        "ExtraTreeClassifier": [
            ExtraTreeClassifier(
                criterion="gini",
                max_depth=depth,
                splitter="best"
            )
            for depth in [10, 50, 100]
        ],

        # Perceptron - 3 configurations
        "Perceptron": [
            Perceptron(
                penalty=penalty,
                max_iter=5,
                tol=None
            )
            for penalty in ["l1", "l2", "elasticnet"]
        ],

        # Passive Aggressive - 3 configurations
        "PassiveAggressiveClassifier": [
            PassiveAggressiveClassifier(
                C=c,
                max_iter=5,
                tol=None
            )
            for c in [1, 10, 100]
        ],

        # Stochastic Gradient Descent - 3 configurations
        "SGDClassifier": [
            SGDClassifier(
                loss=loss,
                penalty="l2",
                max_iter=5,
                tol=None
            )
            for loss in [
                "hinge",
                "log_loss",
                "modified_huber"
            ]
        ],

        # Decision Tree - 3 configurations
        "DecisionTreeClassifier": [
            DecisionTreeClassifier(
                criterion="entropy",
                max_depth=depth,
                splitter="best"
            )
            for depth in [10, 50, 100]
        ],

        # Logistic Regression - 2 configurations
        "LogisticRegression": [
            OneVsRestClassifier(
                LogisticRegression(
                    C=1,
                    l1_ratio=ratio,
                    solver="liblinear",
                    max_iter=100,
                    tol=1e-4
                )
            )
            for ratio in [1.0, 0.0]
        ],

        # Linear SVC - 2 configurations
        "LinearSVC": [
            LinearSVC(
                C=1,
                loss=loss,
                penalty="l2",
                multi_class="ovr",
                dual=True
            )
            for loss in ["hinge", "squared_hinge"]
        ],

        # K-Nearest Neighbors - 2 configurations
        "KNeighborsClassifier": [
            KNeighborsClassifier(
                weights="distance",
                n_neighbors=5,
                p=p,
                n_jobs=1
            )
            for p in [1, 2]
        ],

        # Random Forest - 2 configurations
        "RandomForestClassifier": [
            RandomForestClassifier(
                n_estimators=n,
                criterion="entropy",
                max_depth=100,
                n_jobs=1
            )
            for n in [10, 50]
        ],

        # Multilayer Perceptron - 2 configurations
        "MLPClassifier": [
            MLPClassifier(
                activation="relu",
                hidden_layer_sizes=layers
            )
            for layers in [(10,), (100,)]
        ],

        # Gradient Boosting - 2 configurations
        "GradientBoostingClassifier": [
            GradientBoostingClassifier(
                n_estimators=n,
                loss="log_loss",
                max_depth=3
            )
            for n in [10, 50]
        ],

        # Support Vector Classifier - 2 configurations
        "SVC": [
            SVC(
                C=c,
                kernel="rbf",
                gamma="auto",
                cache_size=512
            )
            for c in [1, 10]
        ]
    }


if __name__ == "__main__":
    classifiers = get_classifiers()

    total = sum(
        len(models)
        for models in classifiers.values()
    )

    for name, models in classifiers.items():
        print(f"{name}: {len(models)}")

    print(f"\nTotal configurations: {total}")
    print(f"Total experiments: {total * 2}")
    print(f"Total training runs: {total * 2 * 5}")

    assert total == 30