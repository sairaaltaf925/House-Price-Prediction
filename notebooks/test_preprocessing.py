# Import the preprocessing function
from src.preprocess import preprocess_data

# Give the paths of original datasets
train_path = "data/raw/House Price Prediction (train Data Set).csv"
test_path = "data/raw/House Price Prediction (test Data Set).csv"

# Run preprocessing
X, y, X_test = preprocess_data(train_path, test_path)

# Display dataset shapes
print("Training features:", X.shape)
print("Target:", y.shape)
print("Testing features:", X_test.shape)
# Check missing values in processed datasets
print("Missing values in training:", X.isnull().sum().sum())
print("Missing values in testing:", X_test.isnull().sum().sum())