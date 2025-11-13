import numpy as np
import util

from linear_model import LinearModel


def main(train_path, eval_path, pred_path):
    """Problem 1(e): Gaussian discriminant analysis (GDA)

    Args:
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    # Load dataset
    x_train, y_train = util.load_dataset(train_path, add_intercept=False)

    # *** START CODE HERE ***
    gda = GDA()
    theta, theta_0 = gda.fit(x_train, y_train)
    util.plot(x_train, y_train, np.hstack([theta_0, theta]), f"plots/{train_path.split('/')[-1].split('.')[0]}_gda.png")

    x_valid, y_valid = util.load_dataset(eval_path, add_intercept=False)
    prediction = gda.predict(x_valid)
    print("Test Accuracy", np.mean(prediction == y_valid))
    util.plot(x_valid, y_valid, np.hstack([theta_0, theta]), f"plots/{eval_path.split('/')[-1].split('.')[0]}_gda.png")

    # *** END CODE HERE ***


class GDA(LinearModel):
    """Gaussian Discriminant Analysis.

    Example usage:
        > clf = GDA()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def compute_phi(self, y):
        """
        phi i.e. the probability

        :returns phi: Probability
        """
        return np.mean(y==1)

    def compute_mu_0(self, x, y):
        """
        Mean for input

        :returns mu_0: Mean vector (n x 1)
        """
        return x.T @ (y==0) / np.sum(y==0)
    
    def compute_mu_1(self, x, y):
        """
        Mean for output

        :returns mu_1: Mean vector (n x 1)
        """
        return x.T @ (y==1) / np.sum(y==1)
    
    def compute_sigma(self, x, y, mu_0, mu_1):
        y_vec = y[:, None] # convert from (m,) to (m,1) 
        mu = np.where(y_vec==0, mu_0, mu_1)

        return ( (x - mu).T @ (x - mu) ) / x.shape[0]

    def fit(self, x, y):
        """Fit a GDA model to training set given by x and y.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).

        Returns:
            theta: GDA model parameters.
        """
        # *** START CODE HERE ***
        phi = self.compute_phi(y)
        mu_0 = self.compute_mu_0(x, y)
        mu_1 = self.compute_mu_1(x, y)
        sigma = self.compute_sigma(x, y, mu_0, mu_1)
        sigma_inv = np.linalg.inv(sigma)
        
        # Theta and theta_0 is found after comparing the probablity
        # with general logistic regression model.
        self.theta = sigma_inv @ (mu_1 - mu_0)
        self.theta_0 = ((-1/2) * mu_1.T @ sigma_inv @ mu_1) + ((1/2) * mu_0.T @ sigma_inv @ mu_0) + (np.log(phi / (1-phi)))

        return self.theta, self.theta_0
        # *** END CODE HERE ***

    def g(self, z):
        """
        Sigmoid Function: g(z)
        """
        return 1 / (1 + np.exp(-z))
    
    def h_theta(self, x):
        """
        Hypothesis Function: h_theta(x)
        g( (theta^T x) + theta_0), where g is sigmoid function
        """
        # Hypothesis
        z = (x @ self.theta.T) + self.theta_0
        return self.g(z)
    
    def predict(self, x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        probability = self.h_theta(x)
        prediction = probability >= 0.5
        return prediction.astype(int)
        # *** END CODE HERE
