import numpy as np
from helpers import train_test_split

x = np.array([1,2,3,4,5,6])
y = np.array([3,5,7,9,11,13])
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size = 0.4,seed=42)

class linemodel:
    def __init__(self,iterations ,alpha):
        self.iterations = iterations
        self.alpha = alpha
        self.w = 0
        self.b = 0
        self.mse_history = []

    def fit(self,x_train,y_train):
        n = len(x_train)

        for i in range(self.iterations):
            y_pred = self.w*x_train + self.b
            error = y_pred - y_train
            
            dw = (2*np.sum(error*x_train))/n
            db = (2*np.sum(error))/n
            
            self.w = self.w - self.alpha*dw
            self.b = self.b - self.alpha*db
            
            y_new = self.w*x_train + self.b
            mse = np.mean((y_new - y_train)**2)
            self.mse_history.append(mse)
            
            if (i + 1) % 500 == 0:
                print("Iteration:", i + 1, "MSE:", mse)
    def predict(self,x):
        return self.w*x + self.b

model = linemodel(2000,0.02)
model.fit(x_train,y_train)

print("\nTraining complete")
print("Final slope : ",model.w)
print("Final intercept : ",model.b)

#Test
test_pred = model.predict(x_test)
test_mse = np.mean((test_pred - y_test)**2)
print("x_test:", x_test)
print("y_test:", y_test)
print("Predicted:", test_pred)
print("Test MSE:", test_mse)

