import numpy as np

def sig(z):
    z_safe = np.clip(z, -500, 500)
    denominator = 1 + (1/np.exp(z_safe))
    return 1/denominator

class LogisticRegression_scratch:
    def __init__(self, lr = 0.1, epochs = 1000, lam = 0.0):
        self.lr = lr
        self.epochs = epochs
        self.lam = lam
        self.w = None
        self.b = 0.0
        self.losses = []

    def fit(self, X, y):
        m,n = X.shape
        self.w = np.zeros(n)
        self.b = 0.0
        self.losses = []

        for _ in range(self.epochs):

            z = X @ self.w + self.b
            p = sig(z)
            p_safe = np.clip(p, 1e-15, 1 - 1e-15)   # use p_safe in the loss

            log_loss = (np.sum(y*np.log(p_safe) + (1-y)*np.log(1-p_safe))/(-m)) + (self.lam/(2*m))*np.sum(self.w**2) 
            self.losses.append(log_loss)

            #gradients
            dw = ((X.T @ (p - y))/ m) + (self.lam/m)*self.w 
            db = np.mean(p - y) 

            #update
            self.w -= dw*self.lr
            self.b -= db*self.lr

        return self
    
    def predict_prob(self, X):
        z_final = X @ self.w + self.b
        return sig(z_final)

    def predict(self, X, threshold: float = 0.5):

        prob = np.array(self.predict_prob(X))
        return (prob >= threshold).astype(int)
