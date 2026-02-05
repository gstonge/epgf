import jax.numpy as jnp


def mixture_cumulants(mean_batch, cov_batch, weights=None):
    """
    Compute the mean and covariance of a mixture distribution.

    Parameters
    ----------
    mean_batch : array, shape (n_samples, d)
        Means of each component.
    cov_batch : array, shape (n_samples, d, d)
        Covariance matrices of each component.
    weights : array, shape (n_samples,), optional
        Weights for each component. If None, uniform weights are used.
        Weights are normalized to sum to 1.

    Returns
    -------
    mean : array, shape (d,)
        Mixture mean.
    cov : array, shape (d, d)
        Mixture covariance.
    """
    n_samples = mean_batch.shape[0]

    if weights is None:
        weights = jnp.ones(n_samples) / n_samples
    else:
        weights = weights / jnp.sum(weights)

    # Mixture mean: E[X] = sum_i w_i * mu_i
    mean = jnp.einsum('i,ij->j', weights, mean_batch)

    # Law of total covariance:
    # Cov(X) = E[Cov(X|I)] + Cov(E[X|I])

    # Within-component: E[Cov(X|I)] = sum_i w_i * Sigma_i
    within_cov = jnp.einsum('i,ijk->jk', weights, cov_batch)

    # Between-component: Cov(E[X|I]) = sum_i w_i * (mu_i - mu)(mu_i - mu)^T
    deviations = mean_batch - mean
    between_cov = jnp.einsum('i,ij,ik->jk', weights, deviations, deviations)

    cov = within_cov + between_cov

    return mean, cov
