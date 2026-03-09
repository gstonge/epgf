# Flexible Observables API Design

## Motivation

The current `add_observable` ties one observable to one state. In practice, a single observed quantity (e.g., total cases, wastewater signal) can be the sum of contributions from multiple states, each with different categories and transformation functions.

**Example: wastewater surveillance** — latent, infectious, and post-infectious individuals all contribute to the signal with different shedding rates, potentially across different category subsets.

## Key Insight

Decouple the **observable** (a named slot in `y` with a time schedule) from **contributions** (how that `y` feeds into specific states in the `{state: array(T+1, num_categories)}` dict).

## Core API

### Storage

```python
self.observables = {}  # {name: {'t_obs': ..., 'contributions': [...]}}
self._observable_count = 0
```

### `define_observable` — create a named observable slot

```python
def define_observable(self, name, t_obs):
    # validates name not already used, updates self.T
    self.observables[name] = {
        't_obs': jnp.atleast_1d(jnp.array(t_obs)),
        'contributions': []
    }
    self.T = max(self.T, int(max(t_obs)))
    self._rebuild()
```

### `add_contribution` — convenience method for identity or simple transforms

```python
def add_contribution(self, observable_name, state, categories=None, func=None):
    # validates observable exists, state in self.states
    if func is None:
        func = lambda y, params: y
    if categories is None:
        categories = jnp.arange(self.num_categories)
    self.observables[observable_name]['contributions'].append({
        'state': state,
        'categories': jnp.array(categories),
        'func': func
    })
    self._rebuild()
```

### `contribution` — decorator for complex transforms

```python
def contribution(self, observable_name, state, categories=None):
    def decorator(func):
        self.add_contribution(observable_name, state, categories=categories, func=func)
        return func
    return decorator
```

### `add_observable` — backward-compatible one-liner

```python
def add_observable(self, state, t_obs, categories=None, func=None, observable_name=None):
    if observable_name is None:
        observable_name = f'unnamed_{self._observable_count}'
    self._observable_count += 1
    self.define_observable(observable_name, t_obs)
    self.add_contribution(observable_name, state, categories=categories, func=func)
```

## Usage Examples

### Current one-liner (backward compatible)

```python
model.add_observable('new_infectious', t_obs=[7, 14, 21])
```

### One-liner with explicit name

```python
model.add_observable('new_infectious', t_obs=[7, 14, 21], observable_name='cases')
```

### Multi-state observable (cases = mild + severe)

```python
model.define_observable('cases', t_obs=[7, 14, 21])
model.add_contribution('cases', 'new_infectious', categories=cats_young)
model.add_contribution('cases', 'new_hospitalized', categories=cats_all,
                        func=lambda y, params: params['ihr'] * y)
```

### Wastewater with decorator

```python
model.define_observable('wastewater', t_obs=sampling_dates)

@model.contribution('wastewater', 'new_infectious')
def infectious_shedding(y, params):
    return params['shed_rate'] * y

@model.contribution('wastewater', 'recovered', categories=cats_all)
def post_shedding(y, params):
    return params['post_shed_rate'] * y

model.add_contribution('wastewater', 'new_latent')  # identity
```

## Impact on `_get_observables_function`

The `y` vector has one entry per key in `self.observables` (ordered by insertion). For each observable `i`:

1. Get `y[i]`
2. Loop over its contributions
3. For each contribution, compute `func(y[i], params)`
4. Multiply into the corresponding state's array at `(t_obs, categories)` mask

The grouping logic in `_get_observables_function` changes from grouping by single state to iterating over observables and distributing each observable's contributions across potentially multiple states.

## What doesn't change

- `pgf`, `cgf`, `_get_pgf`, `_get_cgf` — untouched
- `_get_step_function` — untouched
- `mean`, `cov`, `dmean`, `dcov` — untouched, `y = jnp.zeros(len(self.observables))` still works
- The boolean mask approach (`jnp.isin` + `jnp.where`) in `_get_observables_function` stays the same per contribution
- The scan body in `pgf` still just multiplies `x` by `obs_t` — it doesn't know or care how many contributions built that obs dict
