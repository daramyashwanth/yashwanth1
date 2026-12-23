import numpy as np
from helpers import train_test_split

x = np.array([1,2,3,4,5,6])
y = np.array([3,5,7,9,11,13])
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size = 0.4,seed=42)

w = 0
b = 0
alpha = 0.02
n = len(x_train)
mse_history = []

for i in range(2000):
    y_pred = w*x_train + b
    error = y_pred - y_train

    dw = (2*np.sum(error*x_train))/n
    db = (2*np.sum(error))/n

    w = w - alpha*dw
    b = b - alpha*db

    y_new = w*x_train + b
    mse = np.mean((y_new - y_train)**2)
    mse_history.append(mse)

    if (i + 1) % 500 == 0:
        print("Iteration:", i + 1, "MSE:", mse)

print("\nTraining complete")
print("Final slope : ",w)
print("Final intercept : ",b)

#Test
test_pred = w*x_test + b
print(x_test,y_test,test_pred)

