import numpy as np

x1 = np.array([1, 2, 3, 4])
x2 = np.array([1, 1, 2, 3])
y = np.array([6, 8, 13, 18])

w1 = 0
w2 = 0
b = 0
alpha = 0.02
n = len(y)

for i in range(5000):
    y_pred = w1 * x1 + w2 * x2 + b
    error = y_pred - y

    dw1 = (2 * np.sum(error * x1)) / n
    dw2 = (2 * np.sum(error * x2)) / n
    db = (2 * np.sum(error)) / n

    w1 = w1 - alpha * dw1
    w2 = w2 - alpha * dw2
    b = b - alpha * db

    y_new = w1 * x1 + w2 * x2 + b
    mse = np.mean((y_new - y) ** 2)

    if (i + 1) % 1000 == 0:
        print("Iteration:", i + 1, "MSE:", mse)

print("\nTraining complete")
print("Final w1:", w1)
print("Final w2:", w2)
print("Final b:", b)

# Test (new house the loop never saw: size = 5, rooms = 2)
test_pred = w1 * 5 + w2 * 2 + b
print("Real:", 17, "Predicted:", test_pred)