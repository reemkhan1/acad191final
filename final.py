'''
Reem Khan, Sahil Kochhar
ACAD 191, Fall 2026
reemkhan@usc.edu, sahilkoc@usc.edu
Final Project
'''

# AI Disclosure: Used to improve chart colors, dimensions, and readability in explore_data() and visualize_data(). AI also helped implement the interactive histogram slider in browse_histograms(). 
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# Function: explore_data
# Purpose: Explores the dataset
# Parameters: shoppers
# Side effects: Prints data and displays histograms
# Returns: None

def explore_data(shoppers):
    shoppers.info()
    print(shoppers.describe())
    print(shoppers["VisitorType"].value_counts())
    shoppers.hist(figsize=(15, 10), bins=30, color="#262626",
                  edgecolor="white")
    plt.suptitle("Online Shopping: Numerical Attributes", fontsize=17)
    plt.tight_layout()
    plt.show()


# Function: visualize_data
# Purpose: Create a scatter plot
# Parameters: shoppers
# Returns: None
# Side effects: Displays scatter plot

def visualize_data(shoppers):
    ax = shoppers.plot(kind="scatter",
                       x="ProductRelated",
                       y="ProductRelated_Duration",
                       figsize=(10, 6), color="#262626",
                       alpha=0.25, s=12)
    ax.set_title("ProductRelated vs. ProductRelated_Duration")
    ax.set_xlabel("ProductRelated")
    ax.set_ylabel("ProductRelated_Duration")
    ax.grid(alpha=0.15)
    plt.tight_layout()
    plt.show()


# Function: browse_histograms
# Purpose: Lets the user switch between numerical attributes
# Parameters: shoppers
# Returns: None
# Side effects: Displays an interactive histogram

def browse_histograms(shoppers):
    attributes = ["ProductRelated", "ProductRelated_Duration",
                  "BounceRates", "ExitRates", "Administrative",
                  "Informational", "SpecialDay", "PageValues"]

    fig, ax = plt.subplots(figsize=(11, 6))
    plt.subplots_adjust(bottom=0.23)
    slider_area = plt.axes((0.23, 0.09, 0.62, 0.04))
    slider = Slider(slider_area, "Attribute", 0, len(attributes)-1,
                    valinit=0, valstep=1, color="#97BC37")

    def update(value):
        ax.clear()
        name = attributes[int(value)]
        shoppers.hist(column=name, bins=35, ax=ax,
                      color="#262626", edgecolor="white", grid=False)
        median = shoppers[name].median()
        ax.axvline(median, color="#97BC37", linewidth=2,
                   label="Median")
        ax.set_title(name.replace("_", " "), fontsize=16)
        ax.set_xlabel(name.replace("_", " "))
        ax.set_ylabel("Sessions")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.15)
        fig.canvas.draw_idle()

    slider.on_changed(update)
    update(0)
    plt.show()

# Function: find_correlations
# Purpose: Finds linear correlations between attributes
# Parameters: shoppers
# Returns: None
# Side effects: Prints correlations

def find_correlations(shoppers):
    corr_matrix = shoppers.corr(numeric_only=True)
    print(corr_matrix)
    print(corr_matrix["Revenue"].sort_values(ascending=False))


# Function: prepare_data
# Purpose: Prepares data for machine learning
# Parameters: shoppers
# Returns: Features, labels and preprocessor
# Side effects: Prints missing values

def prepare_data(shoppers):
    print("Missing values:")
    print(shoppers.isnull().sum())

    features = shoppers.drop(["Revenue", "PageValues"], axis=1)
    labels = shoppers["Revenue"]

    categorical = [
        "Month", "VisitorType", "Weekend",
        "OperatingSystems", "Browser",
        "Region", "TrafficType"
    ]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ], remainder="passthrough")

    return features, labels, preprocessor


# Function: train_models
# Purpose: Compares Decision Tree and Random Forest
# Parameters: features, labels, preprocessor
# Returns: None
# Side effects: Prints cross-validation scores

def train_models(features, labels, preprocessor):

    tree = Pipeline([
        ("prep", preprocessor),
        ("model", DecisionTreeClassifier(random_state=42))
    ])

    forest = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(random_state=42))
    ])

    tree_scores = cross_val_score(
        tree, features, labels, cv=5, scoring="accuracy"
    )

    forest_scores = cross_val_score(
        forest, features, labels, cv=5, scoring="accuracy"
    )

    print("Decision Tree scores:", tree_scores)
    print("Decision Tree mean accuracy:", tree_scores.mean())

    print("Random Forest scores:", forest_scores)
    print("Random Forest mean accuracy:", forest_scores.mean())

    tree_f1 = cross_val_score(
        tree, features, labels, cv=5, scoring="f1"
    )

    forest_f1 = cross_val_score(
        forest, features, labels, cv=5, scoring="f1"
    )

    print("Decision Tree mean F1:", tree_f1.mean())
    print("Random Forest mean F1:", forest_f1.mean())


# Function: build_final_model
# Purpose: Creates the Random Forest with the best hyperparameters
#          found in our 3 searches (see search.py)
# Parameters: preprocessor
# Returns: Pipeline with the tuned Random Forest
# Side effects: None

def build_final_model(preprocessor):
    final_model = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=500,
            max_depth=20,
            max_features=0.3,
            min_samples_leaf=4,
            min_samples_split=15,
            class_weight="balanced",
            random_state=42
        ))
    ])
    return final_model


# Function: evaluate_cv
# Purpose: Cross-validates the tuned model on the training data
# Parameters: final_model, features, labels
# Returns: None
# Side effects: Prints mean CV accuracy, precision, recall and F1

def evaluate_cv(final_model, features, labels):
    print("\nTuned Random Forest - 5-fold cross-validation on training data:")
    for metric in ["accuracy", "precision", "recall", "f1"]:
        scores = cross_val_score(
            final_model, features, labels, cv=5, scoring=metric, n_jobs=-1
        )
        print(metric, "mean:", round(scores.mean(), 4),
              "std:", round(scores.std(), 4))


# Function: show_feature_importances
# Purpose: Shows which features the tuned model relies on most
# Parameters: final_model (already fitted)
# Returns: None
# Side effects: Prints the top 10 features

def show_feature_importances(final_model):
    importances = final_model.named_steps["model"].feature_importances_
    names = final_model.named_steps["prep"].get_feature_names_out()
    print("\nTop 10 feature importances:")
    for importance, name in sorted(zip(importances, names), reverse=True)[:10]:
        print(round(importance, 4), name)


# Function: evaluate_test
# Purpose: Runs the tuned model ONCE on the untouched test set
# Parameters: final_model (already fitted), test_set
# Returns: None
# Side effects: Prints test accuracy, precision, recall and F1

def evaluate_test(final_model, test_set):
    test_features = test_set.drop(["Revenue", "PageValues"], axis=1)
    test_labels = test_set["Revenue"]

    # The pipeline only transforms the test data; it is NOT refit on it
    predictions = final_model.predict(test_features)

    print("\nTuned Random Forest - test set results:")
    print("accuracy:", round(accuracy_score(test_labels, predictions), 4))
    print("precision:", round(precision_score(test_labels, predictions), 4))
    print("recall:", round(recall_score(test_labels, predictions), 4))
    print("f1:", round(f1_score(test_labels, predictions), 4))


# Function: main
# Purpose: Runs the program
# Parameters: None
# Returns: None
# Side effects: Displays results

def main():
    try:
        shoppers = pd.read_csv("online_shoppers_intention.csv")
    except Exception as error:
        print(error)
        return

    explore_data(shoppers)
    browse_histograms(shoppers)

    train_set, test_set = train_test_split(
        shoppers, test_size=0.2,
        random_state=42, stratify=shoppers["Revenue"]
    )

    visualize_data(train_set)
    find_correlations(train_set)
    features, labels, preprocessor = prepare_data(train_set)
    train_models(features, labels, preprocessor)

    # Tuned model: cross-validate, train on the full training set,
    # inspect it, then score the test set once
    final_model = build_final_model(preprocessor)
    evaluate_cv(final_model, features, labels)
    final_model.fit(features, labels)
    show_feature_importances(final_model)
    evaluate_test(final_model, test_set)

main()
