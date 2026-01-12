# Today’s Goal

# Understand:

# What Machine Learning is
# Types of ML
# How ML fits into AI workflows


# What is Machine Learning?

# ML allows computers to learn patterns from data instead of hard-coding rules.

# Example:

# Predict house prices
# Detect spam emails
# Predict customer churn


# Types of Machine Learning

# 1- Supervised Learning

# Data has inputs + output

# Examples:
# House price prediction
# Salary prediction

# 2-Unsupervised Learning

# No labeled output

# Examples:
# Customer segmentation
# Clustering

# ML Library (We’ll Use)

# pip install scikit-learn

# Simple ML Example (No Fear)


from sklearn.linear_model import LinearRegression

x=[[1],[2],[3],[4]]
y=[10,20,30,40]

model=LinearRegression()
model.fit(x,y)

print(model.predict([[5]]))
