#google colab coding 
#Install libreries
# Most are pre-installed, but safe to run
!pip install pandas numpy matplotlib seaborn scikit-learn

#cell 2
#import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings('ignore')

#CREATE SYNTHETIC DDATASETS 
np.random.seed(42)

data_size = 500

data = pd.DataFrame({
    "area": np.random.randint(500, 5000, data_size),
    "bedrooms": np.random.randint(1, 6, data_size),
    "bathrooms": np.random.randint(1, 4, data_size),
    "age": np.random.randint(0, 30, data_size),
    "parking": np.random.randint(0, 3, data_size)
})

# Simulated price formula
data["price"] = (
    data["area"] * 3000 +
    data["bedrooms"] * 50000 +
    data["bathrooms"] * 30000 -
    data["age"] * 10000 +
    data["parking"] * 20000 +
    np.random.randint(-50000, 50000, data_size)
)
print(" Dataset Created Successfully")
data.head()

#DATASET INFO
print("\nDataset Info:")
data.info()

print("\nStatistical Summary:")
data.describe()

#EDA (EXPLORATORY DATA ANALYSIS)
sns.pairplot(data)
plt.show()

#Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

#SPLIT DATA
X = data.drop("price", axis=1)
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

#TRAIN MODELS
# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

print(" Models Trained Successfully")

#MODEL EVALUATION FUNCTION
  def evaluate_model(model, name):
    preds = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    
    print(f"\n {name} Performance:")
    print("MAE :", mae)
    print("RMSE:", rmse)
    print("R2  :", r2)
    
    return preds
    
 #EVALUATE BOTH MODELS   
    
 lr_preds = evaluate_model(lr, "Linear Regression")
 rf_preds = evaluate_model(rf, "Random Forest")

#ACTUAL vs PREDICTED GRAPH
plt.figure(figsize=(6,6))
plt.scatter(y_test, rf_preds)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Price (Random Forest)")
plt.show()

#FEATURE IMPORTANCE
importance = rf.feature_importances_

features = X.columns

plt.figure(figsize=(8,5))
plt.bar(features, importance)
plt.title("Feature Importance")
plt.show()

#PREDICT NEW HOUSE PRICE
# Example house
new_house = pd.DataFrame({
    "area": [2000],
    "bedrooms": [3],
    "bathrooms": [2],
    "age": [5],
    "parking": [1]
})

predicted_price = rf.predict(new_house)

print(" Predicted Price for New House:", predicted_price[0])

#SAVE MODEL
import joblib

joblib.dump(rf, "house_price_model.pkl")

print("✅ Model Saved Successfully!")

#DOWNLOAD MODEL FILE
from google.colab import files
files.download("house_price_model.pkl")