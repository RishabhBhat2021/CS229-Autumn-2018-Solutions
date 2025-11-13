import matplotlib.pyplot as plt
import numpy as np
import util

from p05b_lwr import LocallyWeightedLinearRegression


def main(tau_values, train_path, valid_path, test_path, pred_path):
    """Problem 5(b): Tune the bandwidth paramater tau for LWR.

    Args:
        tau_values: List of tau values to try.
        train_path: Path to CSV file containing training set.
        valid_path: Path to CSV file containing validation set.
        test_path: Path to CSV file containing test set.
        pred_path: Path to save predictions.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    # Search tau_values for the best tau (lowest MSE on the validation set)
    lowest_mse = float('inf')
    best_tau = None
    for tau in tau_values:
        if best_tau is None:
            best_tau = tau
        
        local_weighted_linear_regressor = LocallyWeightedLinearRegression(tau)
        local_weighted_linear_regressor.fit(x_train, y_train)

        x_valid, y_valid = util.load_dataset(valid_path, add_intercept=True)
        prediction = local_weighted_linear_regressor.predict(x_valid)
        
        mse = np.mean((prediction - y_valid) ** 2)
        print(f"MSE: {mse} for tau: {tau}")

        if mse < lowest_mse:
            lowest_mse = mse
            best_tau = tau

        plt.scatter(x_valid[:, 1], prediction, label=f'LWR Prediction (tau={tau})', marker='o')
    
    print(f"best tau: {best_tau} with MSE: {lowest_mse}")
    plt.scatter(x_train[:, 1], y_train, color='blue', label=f'Training Data (tau={tau})', marker='x')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('Locally Weighted Linear Regression')
    plt.legend()
    plt.savefig(f"plots/ps05/{__name__}_all_taus.png")
    plt.close()
    # plt.show()

    # Fit a LWR model with the best tau value
    local_weighted_linear_regressor = LocallyWeightedLinearRegression(best_tau)
    local_weighted_linear_regressor.fit(x_train, y_train)
    # Run on the test set to get the MSE value
    x_test, y_test = util.load_dataset(test_path, add_intercept=True)
    prediction = local_weighted_linear_regressor.predict(x_test)
    mse_test = np.mean((prediction - y_test) ** 2)
    print(f"MSE: {mse_test} for tau: {best_tau}")
    # Save predictions to pred_path
    # Plot data
    plt.scatter(x_test[:, 1], y_test, color='blue', label='Test Data', marker='x')
    plt.scatter(x_test[:, 1], prediction, color='red', label='LWR Prediction', marker='o')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('Locally Weighted Linear Regression')
    plt.legend()
    plt.savefig(f"plots/ps05/{__name__}_best_tau.png")
    plt.show()

    # *** END CODE HERE ***