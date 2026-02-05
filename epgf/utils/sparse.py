import jax.numpy as jnp
from jax.experimental import sparse


def stack_bcoo(*arrays):
    """
    Stack multiple sparse BCOO arrays along a new batch dimension.
    Useful when creating time-varying sparse matrices (e.g., mobility/contact)

    Parameters
    ----------
    *arrays : BCOO
        Variable number of sparse matrices, all with shape (n_rows, n_cols)

    Returns
    -------
    BCOO
        Stacked sparse array of shape (n_arrays, n_rows, n_cols)
    """
    if len(arrays) == 0:
        raise ValueError("At least one array must be provided")

    # Validate all shapes match
    first_shape = arrays[0].shape
    for i, arr in enumerate(arrays[1:], 1):
        if arr.shape != first_shape:
            raise ValueError(f"Shape mismatch: array 0 has shape {first_shape}, "
                           f"array {i} has shape {arr.shape}")

    n_rows, n_cols = first_shape
    n_arrays = len(arrays)

    # Collect all data and indices
    all_data = []
    all_indices = []

    for batch_idx, arr in enumerate(arrays):
        # Add data
        all_data.append(arr.data)

        # Add batch dimension to indices
        nse = arr.nse
        batch_column = jnp.full((nse, 1), batch_idx, dtype=arr.indices.dtype)
        indices_with_batch = jnp.concatenate([batch_column, arr.indices], axis=1)
        all_indices.append(indices_with_batch)

    # Concatenate all data and indices
    stacked_data = jnp.concatenate(all_data, axis=0)
    stacked_indices = jnp.concatenate(all_indices, axis=0)

    # Create stacked BCOO array
    return sparse.BCOO((stacked_data, stacked_indices),
                       shape=(n_arrays, n_rows, n_cols))
