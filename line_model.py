import numpy as np

x = np.array([1,2,3,4])
y = np.array([3,5,7,9])

w = 0
b = 0
alpha = 0.02
n = len(x)
mse_history = []

for i in range(2000):
    y_pred = w*x + b
    error = y_pred - y

    dw = (2*np.sum(error*x))/n
    db = (2*np.sum(error))/n

    w = w - alpha*dw
    b = b - alpha*db

    y_new = w*x + b
    mse = np.mean((y_new - y)**2)
    mse_history.append(mse)

    if (i + 1) % 500 == 0:
        print("Iteration:", i + 1, "MSE:", mse)

print("\nTraining complete")
print("Final slope : ",w)
print("Final intercept : ",b)

#Test
x1 = 5
y1_pred = w*x1 + b
print(x1," : ",y1_pred)



