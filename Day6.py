# Today’s Goal

# Learn how to:

# Save a trained ML model
# Load it later without retraining
# Use it in real projects (APIs, apps)

# Why Save a Model?

# Training can be expensive
# Clients want reusable models
# Required for deployment


# Example: Save & Load Model

import joblib

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


data = {
    "customer_visits": [1, 2, 3, 4, 5, 6],
    "purchase": [0, 0, 0, 1, 1, 1]
}

df=pd.DataFrame(data)
X=df[["customer_visits"]]
y=df["purchase"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=LogisticRegression()
model.fit(X,y)


# Save model
joblib.dump(model,"purchase_model.pk1")

# Load model
loaded_model = joblib.load("purchase_model.pk1")

# Predict using loaded model
prediction = loaded_model.predict([[4]])
print("Prediction:", prediction[0])



# Practice Tasks (Must Do)

# Task 1:
# Save your customer purchase model

# Task 2:
# Load it back

# Task 3:

# Predict using loaded model