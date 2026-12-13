import numpy as np

def sgd_update(X: np.ndarray, y: np.ndarray, weights: np.ndarray, learning_rate: float, n_iter: int) -> list:
    """
    Perform n_iter steps of stochastic gradient descent on a linear regression
    model with MSE loss, cycling through samples in order.

    Returns the final weight vector as a Python list.
    """
    m,n = X.shape

    for i in range(n_iter):
        #for j in range(X.shape[0]):
        idx = i % X.shape[0]

        y_hat = X[idx] @ weights
        gradient = 2 * X[idx] * (y_hat - y[idx])
        weights -= (learning_rate * gradient)


    return weights.tolist()
