import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# Function: explore_data
# Purpose: Explores the dataset
# Parameters: shoppers
# Side effects: Prints data and displays histograms
# Returns: None

def explore_data(shoppers):
    shoppers.info()
    print(shoppers.describe())
    print(shoppers["VisitorType"].value_counts())
    shoppers.hist()
    plt.show()


# Function: visualize_data
# Purpose: Create a scatter plot
# Parameters: shoppers
# Returns: None
# Side effects: Displays scatter plot

def visualize_data(shoppers):
    shoppers.plot(kind="scatter",
                  x="ProductRelated",
                  y="ProductRelated_Duration")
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

    train_set, test_set = train_test_split(
        shoppers, test_size=0.2,
        random_state=42, stratify=shoppers["Revenue"]
    )

    visualize_data(train_set)
    find_correlations(train_set)
    features, labels, preprocessor = prepare_data(train_set)
    train_models(features, labels, preprocessor)

main()
