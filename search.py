import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# This file documents our 3 hyperparameter searches for the report.
# final.py only contains the best hyperparameters we found.
# main() at the bottom runs all 3 searches; comment out any you don't need.
#
# We score with F1 instead of accuracy because only ~15% of sessions
# end in a purchase. A model that always guesses "no purchase" would
# get 84.5% accuracy while being useless.


# Function: load_training_data
# Purpose: Loads the data and makes the SAME train/test split as final.py
# Parameters: None
# Returns: training features, training labels, preprocessor
# Side effects: None

def load_training_data():
    shoppers = pd.read_csv("online_shoppers_intention.csv")

    train_set, test_set = train_test_split(
        shoppers, test_size=0.2,
        random_state=42, stratify=shoppers["Revenue"]
    )

    features = train_set.drop(["Revenue", "PageValues"], axis=1)
    labels = train_set["Revenue"]

    categorical = [
        "Month", "VisitorType", "Weekend",
        "OperatingSystems", "Browser",
        "Region", "TrafficType"
    ]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ], remainder="passthrough")

    return features, labels, preprocessor


# Function: show_results
# Purpose: Prints the best hyperparameters and every combination tried
# Parameters: name, search (a fitted GridSearchCV or RandomizedSearchCV)
# Returns: None
# Side effects: Prints results

def show_results(name, search):
    print("\n=====", name, "=====")
    results = search.cv_results_
    print("train F1 | CV F1 | params")
    for train_score, cv_score, params in zip(results["mean_train_score"],
                                             results["mean_test_score"],
                                             results["params"]):
        print(round(train_score, 4), "|", round(cv_score, 4), "|", params)
    print("Best params:", search.best_params_)
    print("Best CV F1:", round(search.best_score_, 4))
    # A big gap between train and CV F1 means the model is overfitting
    print("Train F1 of best:", round(results["mean_train_score"][search.best_index_], 4))


# Function: search_round_1
# Purpose: Broad RandomizedSearchCV on BOTH models to see which is better
# Parameters: features, labels, preprocessor
# Returns: None
# Side effects: Prints results

def search_round_1(features, labels, preprocessor):

    tree = Pipeline([
        ("prep", preprocessor),
        ("model", DecisionTreeClassifier(random_state=42))
    ])

    forest = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(random_state=42))
    ])

    # "model__" means "send this setting to the pipeline step named model"
    tree_params = {
        "model__max_depth": [3, 5, 8, 12, 20, None],
        "model__min_samples_split": [2, 5, 10, 20, 50],
        "model__min_samples_leaf": [1, 2, 5, 10, 20],
        "model__criterion": ["gini", "entropy"],
        "model__class_weight": [None, "balanced"],
    }

    forest_params = {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [5, 10, 20, 30, None],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__max_features": ["sqrt", "log2", 0.5],
        "model__class_weight": [None, "balanced"],
    }

    tree_search = RandomizedSearchCV(tree, tree_params, n_iter=30, cv=5,
                                     scoring="f1", random_state=42, n_jobs=-1,
                                     return_train_score=True)
    tree_search.fit(features, labels)
    show_results("Round 1 - Decision Tree", tree_search)

    forest_search = RandomizedSearchCV(forest, forest_params, n_iter=30, cv=5,
                                       scoring="f1", random_state=42, n_jobs=-1,
                                     return_train_score=True)
    forest_search.fit(features, labels)
    show_results("Round 1 - Random Forest", forest_search)


# Function: search_round_2
# Purpose: Narrower RandomizedSearchCV on the Random Forest only,
#          centered on the best values from round 1
# Parameters: features, labels, preprocessor
# Returns: None
# Side effects: Prints results

def search_round_2(features, labels, preprocessor):

    # Round 1 showed class_weight="balanced" won every time, so we
    # stop searching it and just set it.
    forest = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(class_weight="balanced",
                                         random_state=42))
    ])

    forest_params = {
        "model__n_estimators": [300, 500, 800],      # more trees helped in round 1
        "model__max_depth": [20, 25, 30, 40, None],  # deep trees did best
        "model__min_samples_split": [10, 15, 20, 30, 40],  # around 20
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.3, 0.5],   # sqrt and 0.5 both did well
        "model__bootstrap": [True, False],           # from the lecture example
    }

    forest_search = RandomizedSearchCV(forest, forest_params, n_iter=30, cv=5,
                                       scoring="f1", random_state=42, n_jobs=-1,
                                     return_train_score=True)
    forest_search.fit(features, labels)
    show_results("Round 2 - Random Forest", forest_search)


# Function: search_round_3
# Purpose: Small GridSearchCV (tries every combination) around the
#          best values from round 2
# Parameters: features, labels, preprocessor
# Returns: None
# Side effects: Prints results

def search_round_3(features, labels, preprocessor):

    # Round 2 showed bootstrap=False was always worse and 300 vs 500
    # trees barely mattered, so we fix those and search the rest.
    forest = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(n_estimators=500,
                                         class_weight="balanced",
                                         random_state=42))
    ])

    forest_params = {
        "model__max_depth": [15, 20, 25],
        "model__min_samples_split": [10, 15],
        "model__min_samples_leaf": [3, 4, 6],
        "model__max_features": ["sqrt", 0.2, 0.3],
    }

    # 3 * 2 * 3 * 3 = 54 combinations, each with 5-fold CV = 270 fits
    forest_search = GridSearchCV(forest, forest_params, cv=5,
                                 scoring="f1", n_jobs=-1,
                                 return_train_score=True)
    forest_search.fit(features, labels)
    show_results("Round 3 - Random Forest", forest_search)


def main():
    features, labels, preprocessor = load_training_data()

    # Comment out any round you don't want to rerun (all 3 take ~8 min)
    search_round_1(features, labels, preprocessor)
    search_round_2(features, labels, preprocessor)
    search_round_3(features, labels, preprocessor)


main()
