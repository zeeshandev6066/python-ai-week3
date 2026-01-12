# Today’s Goal

# Learn how to:

# Train a regression model
# Make numeric predictions
# Build a freelance-ready prediction project

# What is Regression?

# Regression predicts numbers, for example:
# House price
# Salary
# Sales


import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


#Sample Data

data = {
    "experience": [1, 2, 3, 4, 5],
    "salary": [20000, 25000, 30000, 35000, 40000]
}

df=pd.DataFrame(data)
X=df[["experience"]]
y=df["salary"]

#Split Data
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#Train model

model=LinearRegression()
model.fit(X_train,y_train)

prediction=model.predict([[6]])
print("Prediction Salary : ",prediction[0])



# Practice Tasks (Must Do)
# Task 1:

# Create dataset:

# house_size
# house_price

# Task 2:

# Train a regression model.

# Task 3:

# Predict price for a new house.



data = {
    "house_size": [500, 800, 1000, 1200, 1500],
    "house_price": [30000, 45000, 60000, 72000, 90000]
}

df=pd.DataFrame(data)
X=df[["house_size"]]
y=df["house_price"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=LinearRegression()
model.fit(X_train,y_train)

new_house_size = [[1600]]
prediction=model.predict(new_house_size)
print("Prediction House Price : ",prediction[0])

