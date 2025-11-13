import numpy as np
import util

from linear_model import LinearModel


def main(lr, train_path, eval_path, pred_path):
    """Problem 3(d): Poisson regression with gradient ascent.

    Args:
        lr: Learning rate for gradient ascent.
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)
    # The line below is the original one from Stanford. It does not include the intercept, but this should be added.
    # x_train, y_train = util.load_dataset(train_path, add_intercept=False)

    # *** START CODE HERE ***
    n = x_train.shape[1]
    theta_0 = np.zeros(n, dtype=float)
    poisson_regression = PoissonRegression(step_size=lr, theta_0=theta_0, max_iter=5000)
    # Fit a Poisson Regression model
    poisson_regression.fit(x_train, y_train)
    # Run on the validation set, and use np.savetxt to save outputs to pred_path
    x_valid, y_valid = util.load_dataset(eval_path, add_intercept=True)
    
    prediction = poisson_regression.predict(x_valid)
    print(prediction)
    print(y_valid)
    print("Test Accuracy", np.mean(prediction == y_valid))

    mae = np.mean(np.abs(prediction - y_valid))
    print("MAE:", mae)

    mse = np.mean((prediction - y_valid) ** 2)
    print("MSE:", mse)

    # *** END CODE HERE ***

class PoissonRegression(LinearModel):
    """Poisson Regression.

    Example usage:
        > clf = PoissonRegression(step_size=lr)
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """
    def h_theta(self, x):
        return np.exp(x @ self.theta)

    def fit(self, x, y):
        """Run gradient ascent to maximize likelihood for Poisson regression.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).
        """
        # *** START CODE HERE ***
        epoch = 1
        m = x.shape[0]

        while True:
            old_theta = self.theta

            if epoch > self.max_iter:
                print("epoch complete", epoch-1)
                return
            
            # Partial derivative of log likelihood: del l / del theta
            del_l = (y - self.h_theta(x)) / m
            self.theta = self.theta + (self.step_size * (x.T @ del_l))

            if np.linalg.norm(old_theta-self.theta) < self.eps:
                print("convergence", epoch-1)
                return
            
            epoch += 1
        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Floating-point prediction for each input, shape (m,).
        """
        # *** START CODE HERE ***
        return self.h_theta(x)
        # *** END CODE HERE ***
