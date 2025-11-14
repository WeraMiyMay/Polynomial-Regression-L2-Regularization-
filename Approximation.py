import numpy as np 
import matplotlib.pyplot as plt

# Function to approximate (original function)
def function(x):
    return -0.1 * x**5 + 5 * x**4 - 700 * x**2

# Data generation
x = np.arange(0, 10.1, 0.1)
y = function(x)

# Training set (even indices)
train_indices = np.arange(0, len(x), 2)
X_train = x[train_indices].reshape(-1, 1)
y_train = y[train_indices]

# Creating a matrix for 13-degree polynomial regression
X_poly = np.hstack([X_train ** i for i in range(14)])

# Calculating coefficients using the least squares method
a = np.linalg.inv(X_poly.T @ X_poly) @ X_poly.T @ y_train

# Prediction function
def predict(x, a):
    return sum(a[i] * x ** i for i in range(14))

# Predicting values
y_pred = predict(x, a)

# Plotting the approximation
plt.figure(figsize=(10, 6))
plt.plot(x, y, label='Original Function')
plt.plot(x, y_pred, label='13-Degree Polynomial Approximation', linestyle='--')
plt.scatter(X_train, y_train, color='red', label='Training Data')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.title('Function Approximation Using 13-Degree Polynomial Regression')
plt.show()

# Adding L2-regularization
lambda_reg = 0.1
E = np.eye(X_poly.shape[1])
a_reg = np.linalg.inv(X_poly.T @ X_poly + lambda_reg * E) @ X_poly.T @ y_train

# Prediction with regularization
y_pred_reg = predict(x, a_reg)

# Plotting approximation with regularization
plt.figure(figsize=(10, 6))
plt.plot(x, y, label='Original Function')
plt.plot(x, y_pred_reg, label='L2-Regularized Approximation', linestyle='--')
plt.scatter(X_train, y_train, color='red', label='Training Data')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.title('Function Approximation Using L2-Regularization')
plt.show()

