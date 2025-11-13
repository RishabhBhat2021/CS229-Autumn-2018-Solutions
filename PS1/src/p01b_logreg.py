import numpy as np
import util

from linear_model import LinearModel


def main(train_path, eval_path, pred_path):
    """Problem 1(b): Logistic regression with Newton's Method.

    Args:
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    m = x_train.shape[0] # Number of examples
    n = x_train.shape[1] # Number of paramters 3 i.e. x_0, x_1, x_2
    # x_0 is 1
    theta_0 = np.zeros(n, dtype=float) # Inital parameters as all zeros

    logistic_regression = LogisticRegression(theta_0=theta_0)
    
    # Training
    logistic_regression.fit(x_train, y_train)
    util.plot(x_train, y_train, logistic_regression.theta, f"plots/{train_path.split('/')[-1].split('.')[0]}.png")

    # Evaluation / Validation / Testing
    x_eval, y_eval = util.load_dataset(eval_path, add_intercept=True)
    prediction = logistic_regression.predict(x_eval)
    print("Test Accuracy", np.mean(prediction == y_eval))
    util.plot(x_eval, y_eval, logistic_regression.theta, f"plots/{eval_path.split('/')[-1].split('.')[0]}.png")
    # *** END CODE HERE ***


class LogisticRegression(LinearModel):
    """Logistic regression with Newton's Method as the solver.

    Example usage:
        > clf = LogisticRegression()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def __init__(self, step_size=0.2, max_iter=100, eps=0.00001, 
                 theta_0=None, verbose=True):
        super().__init__(step_size, max_iter, eps, theta_0, verbose)

    def g(self, z):
        """
        Sigmoid Function: g(z)
        """
        return 1 / (1 + np.exp(-z))

    def h_theta(self, x):
        """
        Hypothesis Function: h_theta(x)

        value for one sample is 1 / (1 + np.exp(-np.dot(self.theta, x)))
        """
        return self.g(-np.dot(x, self.theta))
    
    def compute_J(self, theta, x, y):
        """
        Compute Cost Function: J(theta)
        """
        m = x.shape[0] # 800

        # Log Likelihood: l(theta) = log(L(theta))
        # l_vector m x 1
        l_vector = (y*np.log(self.h_theta(x))) + ((1-y)*np.log(1-self.h_theta(x)))
        l = np.sum(l_vector)
        # Cost Function: J(theta) = -1/m * l
        J = - l/m

        return J
    
    def compute_gradient_l(self, x, y):
        """
        Compute Gradient of Log Likelihood l(theta)
        i.e. nabla l(theta) = x^T (y-h_theta)

        :returns Gradient of l: m x 1
        """
        return np.dot(x.T, y-self.h_theta(x))

    def compute_hessian(self, x):
        """
        Hessian H = -x^T D x
        where D = diag( h(theta) * (1 - h(theta) )) i.e. element wise multiplication
        
        :param x: m x n
        :returns Hessian: nxn
        """
        D = np.diag(self.h_theta(x)*(1-self.h_theta(x)))
        return - x.T @ D @ x

    def fit(self, x, y):
        """Run Newton's Method to minimize J(theta) for logistic regression.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).
        """
        # *** START CODE HERE ***
        epoch = 1

        while True:
            old_theta = self.theta

            if epoch > self.max_iter:
                break
            
            self.compute_J(self.theta, x, y)
            H = self.compute_hessian(x)
            H_inverse = np.linalg.inv(H)

            gradient = self.compute_gradient_l(x, y)

            self.theta = self.theta + H_inverse @ gradient

            if np.linalg.norm(old_theta-self.theta) < self.eps:
                return

            epoch += 1

        print("Finished training in", epoch, "epochs")
        print("Final Parameters Theta", self.theta)
        # *** END CODE HERE ***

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
        # *** END CODE HERE ***
