import numpy as np


def _ridge_predictions_for_alphas(
    train_features: np.ndarray,
    test_features: np.ndarray,
    train_targets: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    """Dual Ridge predictions for every alpha and target after train-only scaling."""
    feature_mean = train_features.mean(axis=0, dtype=np.float64).astype(np.float32)
    feature_std = train_features.std(axis=0, dtype=np.float64).astype(np.float32)
    feature_std[feature_std < 1e-12] = 1.0
    x_train = ((train_features - feature_mean) / feature_std).astype(np.float32)
    x_test = ((test_features - feature_mean) / feature_std).astype(np.float32)
    target_mean = train_targets.mean(axis=0, dtype=np.float64)
    centered_targets = train_targets.astype(np.float64) - target_mean

    predictions = np.empty(
        (len(alphas), len(test_features), train_targets.shape[1]), dtype=np.float64
    )
    if x_train.shape[1] <= x_train.shape[0]:
        # Primal form is much faster for low-dimensional covariates and is also
        # used whenever its eigensystem is smaller than the sample-space one.
        gram = (x_train.T @ x_train).astype(np.float64)
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        projected_targets = eigenvectors.T @ (
            x_train.T.astype(np.float64) @ centered_targets
        )
        for alpha_index, alpha in enumerate(alphas):
            coefficients = eigenvectors @ (
                projected_targets / (eigenvalues[:, None] + alpha)
            )
            predictions[alpha_index] = x_test @ coefficients + target_mean
    else:
        gram = (x_train @ x_train.T).astype(np.float64)
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        projected_targets = eigenvectors.T @ centered_targets
        test_kernel = (x_test @ x_train.T).astype(np.float64)
        for alpha_index, alpha in enumerate(alphas):
            dual = eigenvectors @ (projected_targets / (eigenvalues[:, None] + alpha))
            predictions[alpha_index] = test_kernel @ dual + target_mean
    return predictions


def ridge(x, y, i, j, folds):
    grid = np.logspace(-2, 6, 9)
    loss = sum(
        abs(_ridge_predictions_for_alphas(x[a], x[b], y[a], grid) - y[b]).sum(1)
        for a, b in folds
    )
    opt = loss.argmin(0)
    predictions = _ridge_predictions_for_alphas(x[i], x[j], y[i], grid)
    return np.column_stack([predictions[k, :, t] for t, k in enumerate(opt)]), grid[opt]
