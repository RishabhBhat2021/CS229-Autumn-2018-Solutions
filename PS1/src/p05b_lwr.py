import matplotlib.pyplot as plt
import numpy as np
import util

from linear_model import LinearModel


def main(tau, train_path, eval_path):
    """Problem 5(b): Locally weighted regression (LWR)

    Args:
        tau: Bandwidth parameter for LWR.
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    # Fit a LWR model
    lwlinreg = LocallyWeightedLinearRegression(tau)
    lwlinreg.fit(x_train, y_train)

    x_valid, y_valid = util.load_dataset(eval_path, add_intercept=True)
    prediction = lwlinreg.predict(x_valid)
    # print("Test Accuracy", np.mean(prediction == y_valid))
    # Get MSE value on the validation set
    mse = np.mean((prediction - y_valid) ** 2)
    print("MSE:", mse)
    # Plot validation predictions on top of training set
    plt.scatter(x_train[:, 1], y_train, color='blue', label='Training Data', marker='x')
    plt.scatter(x_valid[:, 1], prediction, color='red', label='LWR Prediction', marker='o')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('Locally Weighted Linear Regression')
    plt.legend()
    plt.savefig(f"plots/ps05/{__name__}.png")
    # plt.show()
    # No need to save predictions
    # Plot data
    # *** END CODE HERE ***


class LocallyWeightedLinearRegression(LinearModel):
    """Locally Weighted Regression (LWR).

    Example usage:
        > clf = LocallyWeightedLinearRegression(tau)
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def __init__(self, tau):
        super(LocallyWeightedLinearRegression, self).__init__()
        self.tau = tau
        self.x = None
        self.y = None

    def compute_w(self, x_input):
        n = x_input.shape[0]
        x_input = x_input.reshape((-1, n))

        # L-2 norm: || x_i - x ||^2
        # Taking norm for each example [x_1 x_2]x300
        distance_l2_norm = np.linalg.norm(self.X - x_input, axis=1)**2
        # All w^(i)'s
        w_i_s = np.exp((-distance_l2_norm) / (2*(self.tau)**2))

        # Return a diagonal matrix with diagonal elements as w^(i)'s
        return np.diag(w_i_s)

    def fit(self, x, y):
        """Fit LWR by saving the training set.

        """
        # *** START CODE HERE ***
        self.X = x
        self.Y = y
        # *** END CODE HERE ***

    def predict(self, x):
        """Make predictions given inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        y_pred = []
        for x_query in x:            
            w = self.compute_w(x_query)

            # theta = (X^TWX)^-1 X^TWy
            theta = (np.linalg.inv(self.X.T @ w @ self.X) @ self.X.T @ w @ self.Y)

            y_pred.append(theta.T @ x_query)
        return np.array(y_pred)
        # *** END CODE HERE ***
