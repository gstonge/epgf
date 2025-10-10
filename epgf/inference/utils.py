import jax

def unstack_samples(stacked_samples):
    """Unstack pytree arrays along first dimension into list of pytrees."""
    num_samples = jax.tree.leaves(stacked_samples)[0].shape[0]
    return [
        jax.tree.map(lambda x: x[i], stacked_samples)
        for i in range(num_samples)
    ]
