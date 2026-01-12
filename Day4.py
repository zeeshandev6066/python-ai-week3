# Today’s Goal

# Learn how to:

# Build a classification model
# Predict categories (Yes/No, Spam/Not Spam)
# Handle very common freelance AI tasks


# What is Classification?

# Classification predicts labels, not numbers.

# Examples:

# Spam vs Not Spam
# Pass vs Fail
# Churn vs Not Churn

# Example: Logistic Regression

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data={
    "hours_studied":[1,2,3,4,5],
    "passed":[0,0,0,1,1]
}


df=pd.DataFrame(data)

X=df[["hours_studied"]]
y=df["passed"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=LogisticRegression()
model.fit(X_train,y_train)

prediction=model.predict([[6]])

print("Pass (1) or Fail(0) : ",prediction[0])


# Practice Tasks (Must Do)

# Task 1:

# Create dataset:
# customer_visits
# purchase (1 = Yes, 0 = No)

# Task 2:

# Train a classification model.

# Task 3:

# Predict if a new customer will purchase.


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

new_customer=[[3]]
prediction=model.predict(new_customer)

if prediction[0]==1 :
    print("New Customer will purchase")
else:
    print("New Customer will not purchase")