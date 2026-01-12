# Today’s Goal

# Learn how to:

# Split data into training & testing sets
# Avoid overfitting
# Build models clients can trust

# Why Split Data?

# To check if your model works on new, unseen data.

# Typical split:

# 80% training
# 20% testing

from sklearn.model_selection import train_test_split

X=[[1],[2],[3],[4],[5]]
y=[10,20,30,40,50]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=142)

print("Training data:", X_train)
print("Testing data:", X_test)



# Practice Tasks (Must Do)
# Task 1:

# Split this data:

X = [[50], [60], [70], [80], [90]]
y = [150, 180, 210, 240, 270]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print("Training X Data : ",X_train)
print("Test X Data : ",X_test)
