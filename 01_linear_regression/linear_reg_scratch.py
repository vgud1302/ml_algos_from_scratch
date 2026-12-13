import numpy as np

class LinearRegression_scratch:
    def __init__(self, lr, epochs): 
        self.lr = lr
        self.epochs = epochs
        self.w = None  # set in fit, once the number of features is known. self.w pass be it 0
        self.b = 0.0
        self.losses = [] # track the losses for each epoch

    def fit(self, X, y):
        m,n = X.shape
        self.w = np.zeros(n) # n(features) number of weights
        self.b = 0.0
        self.losses = []

        for _ in range(self.epochs):

            error = X @ self.w + self.b - y
            self.losses.append(np.sum(error**2)/(2*m))

            #gradients
            dw = X.T @ error / m #transpose to n,m to get one per weight(n number)
            db = np.sum(error)/m

            #update
            self.w -= self.lr*dw
            self.b -= self.lr*db

        return self
    
    def predict(self, X):
        return X @ self.w + self.b  # same as np.matmul(X,self.w) + self.b 
    



