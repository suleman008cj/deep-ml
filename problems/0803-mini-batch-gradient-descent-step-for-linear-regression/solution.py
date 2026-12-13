import numpy as np

def mini_batch_gd_step(X: np.ndarray, y: np.ndarray, weights: np.ndarray, bias: float, batch_indices: list, lr: float) -> np.ndarray:
    """
    Perform one mini-batch gradient descent update step for linear regression with MSE loss.
    Returns a 1D array of length D+1: updated weights followed by updated bias.
    """

    m = len(batch_indices)
    
    y_hat = X[batch_indices] @ weights + bias 
    db = 2 * np.mean(y_hat - y[batch_indices]) 
    bias -= lr * db 

    dw = 2 * np.dot((y_hat - y[batch_indices]),X[batch_indices])/m
    weights -= lr*dw 

    return np.append(weights,bias)
