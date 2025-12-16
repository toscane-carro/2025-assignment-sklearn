"""Assignment - making a sklearn estimator and cv splitter.

The goal of this assignment is to implement by yourself:

- a scikit-learn estimator for the KNearestNeighbors for classification
  tasks and check that it is working properly.
- a scikit-learn CV splitter where the splits are based on a Pandas
  DateTimeIndex.

Detailed instructions for question 1:
The nearest neighbor classifier predicts for a point X_i the target y_k of
the training sample X_k which is the closest to X_i. We measure proximity with
the Euclidean distance. The model will be evaluated with the accuracy (average
number of samples corectly classified). You need to implement the `fit`,
`predict` and `score` methods for this class. The code you write should pass
the test we implemented. You can run the tests by calling at the root of the
repo `pytest test_sklearn_questions.py`. Note that to be fully valid, a
scikit-learn estimator needs to check that the input given to `fit` and
`predict` are correct using the `validate_data, check_is_fitted` functions
imported in this file.
You can find more information on how they should be used in the following doc:
https://scikit-learn.org/stable/developers/develop.html#rolling-your-own-estimator.
Make sure to use them to pass `test_nearest_neighbor_check_estimator`.


Detailed instructions for question 2:
The data to split should contain the index or one column in
datatime format. Then the aim is to split the data between train and test
sets when for each pair of successive months, we learn on the first and
predict of the following. For example if you have data distributed from
november 2020 to march 2021, you have have 4 splits. The first split
will allow to learn on november data and predict on december data, the
second split to learn december and predict on january etc.

We also ask you to respect the pep8 convention: https://pep8.org. This will be
enforced with `flake8`. You can check that there is no flake8 errors by
calling `flake8` at the root of the repo.

Finally, you need to write docstrings for the methods you code and for the
class. The docstring will be checked using `pydocstyle` that you can also
call at the root of the repo.

Hints
-----
- You can use the function:

from sklearn.metrics.pairwise import pairwise_distances

to compute distances between 2 sets of samples.
"""
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.base import ClassifierMixin
from sklearn.model_selection import BaseCrossValidator
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.validation import validate_data
from sklearn.metrics.pairwise import pairwise_distances


class KNearestNeighbors(ClassifierMixin, BaseEstimator):
    """KNearestNeighbors classifier."""

    def __init__(self, n_neighbors=1):  # noqa: D107
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        """Fitting function.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data to train the model.
        y : ndarray, shape (n_samples,)
            Labels associated with the training data.

        Returns
        -------
        self : instance of KNearestNeighbors
            The current instance of the classifier
        """
        X, y = validate_data(self, X, y, reset=True)

        if not isinstance(self.n_neighbors, int) or self.n_neighbors <= 0:
            raise ValueError("n_neighbors must be a positive integer.")

        if self.n_neighbors > X.shape[0]:
            msg = (
                "n_samples={n} (1 sample) is too small for "
                "n_neighbors={k}"
            ).format(n=X.shape[0], k=self.n_neighbors)
            raise ValueError(msg)

        y_1d = np.asarray(y).ravel()

        # Reject continuous targets (required by sklearn estimator checks)
        if np.issubdtype(y_1d.dtype, np.floating):
            y_as_int = y_1d.astype(int)
            if not np.all(y_1d == y_as_int):
                raise ValueError("Unknown label type: continuous")

        self.X_ = X
        self.y_ = y_1d
        self.classes_ = np.unique(self.y_)
        self._y_encoded_ = np.searchsorted(self.classes_, self.y_)

        return self

    def predict(self, X):
        """Predict function.

        Parameters
        ----------
        X : ndarray, shape (n_test_samples, n_features)
            Data to predict on.

        Returns
        -------
        y : ndarray, shape (n_test_samples,)
            Predicted class labels for each test data sample.
        """
        check_is_fitted(self, attributes=["X_", "y_", "classes_"])
        X = validate_data(self, X, reset=False)

        distances = pairwise_distances(X, self.X_, metric="euclidean")
        nn_idx = np.argsort(distances, axis=1)[:, : self.n_neighbors]
        neighbor_encoded = self._y_encoded_[nn_idx]

        n_classes = self.classes_.shape[0]
        y_pred_encoded = np.empty(X.shape[0], dtype=int)

        for i in range(X.shape[0]):
            counts = np.bincount(neighbor_encoded[i], minlength=n_classes)
            y_pred_encoded[i] = np.argmax(counts)

        return self.classes_[y_pred_encoded]

    def score(self, X, y):
        """Calculate the score of the prediction.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data to score on.
        y : ndarray, shape (n_samples,)
            target values.

        Returns
        ----------
        score : float
            Accuracy of the model computed for the (X, y) pairs.
        """
        y_pred = self.predict(X)
        y = np.asarray(y).ravel()
        return float(np.mean(y_pred == y))


class MonthlySplit(BaseCrossValidator):
    """CrossValidator based on monthly split.

    Split data based on the given `time_col` (or default to index). Each split
    corresponds to one month of data for the training and the next month of
    data for the test.

    Parameters
    ----------
    time_col : str, defaults to 'index'
        Column of the input DataFrame that will be used to split the data. This
        column should be of type datetime. If split is called with a DataFrame
        for which this column is not a datetime, it will raise a ValueError.
        To use the index as column just set `time_col` to `'index'`.
    """

    def __init__(self, time_col='index'):  # noqa: D107
        self.time_col = time_col

    def get_n_splits(self, X, y=None, groups=None):
        """Return the number of splitting iterations in the cross-validator.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where `n_samples` is the number of samples
            and `n_features` is the number of features.
        y : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.
        groups : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.

        Returns
        -------
        n_splits : int
            The number of splits.
        """
        if self.time_col == "index":
            if (
                not hasattr(X, "index")
                or not isinstance(X.index, pd.DatetimeIndex)
            ):
                raise ValueError("X index must be datetime.")
            times = X.index
        else:
            if not hasattr(X, "columns"):
                msg = "X must be a DataFrame when time_col is not 'index'."
                raise ValueError(msg)
            if self.time_col not in X.columns:
                raise ValueError("time_col must exist in X.")
            times = X[self.time_col]
            if not pd.api.types.is_datetime64_any_dtype(times):
                raise ValueError("time_col must be datetime.")

        months = pd.Series(times).dt.to_period("M")
        unique_months = np.array(sorted(months.unique()))
        return max(len(unique_months) - 1, 0)

    def split(self, X, y, groups=None):
        """Generate indices to split data into training and test set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where `n_samples` is the number of samples
            and `n_features` is the number of features.
        y : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.
        groups : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.

        Yields
        ------
        idx_train : ndarray
            The training set indices for that split.
        idx_test : ndarray
            The testing set indices for that split.
        """
        if self.time_col == "index":
            if (
                not hasattr(X, "index")
                or not isinstance(X.index, pd.DatetimeIndex)
            ):
                raise ValueError("X index must be datetime.")
            times = X.index
        else:
            if not hasattr(X, "columns"):
                msg = "X must be a DataFrame when time_col is not 'index'."
                raise ValueError(msg)
            if self.time_col not in X.columns:
                raise ValueError("time_col must exist in X.")
            times = X[self.time_col]
            if not pd.api.types.is_datetime64_any_dtype(times):
                raise ValueError("time_col must be datetime.")

        months = pd.Series(times).dt.to_period("M")
        unique_months = np.array(sorted(months.unique()))
        n_splits = max(len(unique_months) - 1, 0)

        for i in range(n_splits):
            train_month = unique_months[i]
            test_month = unique_months[i + 1]

            idx_train = np.flatnonzero(months == train_month).astype(int)
            idx_test = np.flatnonzero(months == test_month).astype(int)

            yield idx_train, idx_test
