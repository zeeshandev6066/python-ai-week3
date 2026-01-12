# Today’s Goal

# Learn how to:

# Measure model performance
# Explain results to clients
# Decide if a model is good or bad

# What is Model Evaluation?

# After training a model, we must ask:
# “How accurate is it?”

# Example: Accuracy Score

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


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


# Predictions on test data

y_pred=model.predict(X_test)
accuracy=accuracy_score(y_test,y_pred)
print("Model Accuracy:", accuracy)


# What is Accuracy?
# Accuracy = Correct Predictions / Total Predictions


# Task 1:

# Calculate accuracy for your customer purchase model

# Task 2:

# Print accuracy in percentage

y_pred=model.predict(X_test)
accuracy=accuracy_score(y_test,y_pred)
print("Model Accuracy:", accuracy)
print("Model Accuracy:", accuracy * 100, "%")
