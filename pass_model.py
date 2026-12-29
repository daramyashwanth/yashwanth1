import numpy as np
from helpers import train_test_split

x = np.array([1,2,3,4,5,6,20])
y = np.array([0,0,0,1,1,1,1])
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size = 0.3,seed=42)

class passmodel:
    def __init__(self,alpha=0.5,iterations=2000):
        self.alpha = alpha
        self.iterations = iterations
        self.w = 0
        self.b = 0

    def predict_prob(self,x):
        z = self.w*x + self.b
        return 1/(1 + np.exp(-z))

    def fit(self,x_train,y_train):
        n = len(x_train)
        for i in range(self.iterations):
            z = self.w*x_train + self.b
            p = 1/(1 + np.exp(-z))
            error = p - y_train

            dw = np.sum(error*x_train)/n
            db = np.sum(error)/n
            self.w = self.w - self.alpha*dw
            self.b = self.b - self.alpha*db
    def predict(self,x):
        return (self.predict_prob(x) >= 0.5).astype(int)

if __name__ == "__main__":
    model = passmodel(alpha=0.5, iterations=2000)
    model.fit(x_train, y_train)

    probs = model.predict_prob(x_test)
    preds = model.predict(x_test)
    accuracy = np.mean(preds == y_test)

    print("w:", model.w, "b:", model.b)
    print("Cutoff (-b/w):", -model.b / model.w)
    print("x_test:", x_test)
    print("y_test:", y_test)
    print("Probabilities:", probs)
    print("Predicted:", preds)
    print("Accuracy:", accuracy)