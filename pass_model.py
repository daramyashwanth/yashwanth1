import numpy as np

x = np.array([1,2,3,4,5,6,20])
y = np.array([0,0,0,1,1,1,1])

w = 0
b = 0
alpha = 0.5
n = len(y)

for i in range(2000):
    z = w*x + b
    p = 1/(1 + np.exp(-z))
    error = p - y

    dw = np.sum(error*x)/n
    db = np.sum(error)/n
    w = w - alpha*dw
    b = b - alpha*db

print(w,b,(-b)/w,p , p>=0.5)
