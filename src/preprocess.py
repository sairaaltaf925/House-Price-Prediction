
# Import pandas to work with datasets
import pandas as pd
# Load the training and testing datasets
def load_data(train_path, test_path):

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    return train, test
# Separate input features and target column
def separate_features(train, test):

    X = train.drop(columns=["SalePrice", "Id"])
    y = train["SalePrice"]

    X_test = test.drop(columns=["Id"], errors="ignore")

    return X, y, X_test
# Fill missing values in the datasets
def handle_missing_values(X, X_test):

    # Find numerical and categorical columns
    numerical_columns = X.select_dtypes(include=["number"]).columns
    categorical_columns = X.select_dtypes(include=["object"]).columns

    # Fill numerical missing values using training medians
    for column in numerical_columns:
        median_value = X[column].median()
        X[column] = X[column].fillna(median_value)
        X_test[column] = X_test[column].fillna(median_value)

    # Fill categorical missing values using training modes
    for column in categorical_columns:
        mode_value = X[column].mode()[0]
        X[column] = X[column].fillna(mode_value)
        X_test[column] = X_test[column].fillna(mode_value)

    return X, X_test
# Convert categorical columns into numerical columns
def encode_data(X, X_test):

    # Convert categorical data into dummy columns
    X = pd.get_dummies(X, drop_first=True)
    X_test = pd.get_dummies(X_test, drop_first=True)

    # Make sure both datasets have the same columns
    X, X_test = X.align(
        X_test,
        join="left",
        axis=1,
        fill_value=0
    )

    return X, X_test
# Save processed datasets as CSV files
def save_data(X, y, X_test):

    # Create a training dataset with the target column
    train_processed = X.copy()
    train_processed["SalePrice"] = y

    # Save both datasets
    train_processed.to_csv(
        "data/processed/processed_train.csv",
        index=False
    )

    X_test.to_csv(
        "data/processed/processed_test.csv",
        index=False
    )
    # Run all preprocessing steps
def preprocess_data(train_path, test_path):

    # Load datasets
    train, test = load_data(train_path, test_path)

    # Separate features and target
    X, y, X_test = separate_features(train, test)

    # Handle missing values
    X, X_test = handle_missing_values(X, X_test)

    # Encode categorical columns
    X, X_test = encode_data(X, X_test)

    # Save processed datasets
    save_data(X, y, X_test)

    return X, y, X_test