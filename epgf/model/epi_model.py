import jax
import jax.numpy as jnp
from .base import Model, ParamName
from epgf.utils.sparse import diagonal
from typing import List, Set, Optional, Any, Callable, TypeAlias

# Type alias for clarity
StateName: TypeAlias = str


class EpiModel(Model):
    """
    Epidemiological model class extending Model with compartmental states.

    Attributes
    ----------
    states : set
        Set of compartmental state names. For each provided state, a corresponding
        'new_<state>' is automatically created (e.g., 'infectious' -> 'new_infectious').
        When mobility is first registered, 'imp_<state>' variables are also created for
        each original state to track importation.
    num_categories : int
        Number of categories for individuals (e.g., number of age groups)
    T : int
        Number of time steps for model evolution, determined by latest observable
    transition_processes : list
        List of transition process functions that modify state x in place
    contagion_processes : list
        List of contagion process functions with signature func(x, x_next, params) -> None
    mobility_processes : list
        List of mobility process functions that modify state x in place
    observables : list
        List of observable specifications
    initial_condition_func : callable or None
        Function to set initial condition with signature func(x, params) -> x
    """

    def __init__(self, states: List[StateName], num_categories: int):
        """
        Initialize the EpiModel.

        Parameters
        ----------
        states : list of StateName
            List of compartmental state names. For each state, a corresponding
            'new_<state>' will be automatically created.
        num_categories : int
            Number of categories for individuals (e.g., number of age groups)

        Examples
        --------
        >>> model = EpiModel(states=['latent', 'infectious', 'recovered'], num_categories=1)
        >>> # model.states will contain: {'latent', 'infectious', 'recovered',
        >>> #                             'new_latent', 'new_infectious', 'new_recovered'}
        >>> # After adding mobility: also 'imp_latent', 'imp_infectious', 'imp_recovered'
        """
        super().__init__()

        self.num_categories = num_categories
        self.states = set(states)
        # Automatically create new_<state> for each state
        self.new_states = {f'new_{state}' for state in states}
        self.states.update(self.new_states)
        # imp_<state> variables are created on first mobility registration
        self.imp_states = set()

        self.T = 1 #default
        self.transition_processes = []
        self.contagion_processes = []
        self.mobility_processes = []
        self.observables = []
        self.initial_condition_func = None

        self._rebuild() #redefine jit compiled functions


    def transition(self):
        """
        Decorator for adding custom transition functions.
        Transition functions should have signature: func(x, params) -> None
        where x is a dict mapping state names to arrays of shape (num_categories,)
        and params is a dict of parameter values. The function modifies x in place.

        Notes
        -----
        Transitions are applied in the order they are defined, so define them from the
        first to the last stage of the disease. Otherwise, an individual could go through
        two transitions in the same time step.

        Returns
        -------
        decorator : callable
            Decorator function that registers the transition

        Examples
        --------
        >>> @model.transition()
        >>> def recovery(x, params):
        >>>     p = params['recovery_prob']
        >>>     x['infectious'] = x['infectious'] * (1 - p) + x['new_recovered'] * x['recovered'] * p
        """
        def decorator(transition_func: Callable) -> Callable:
            self.transition_processes.append(transition_func)
            self._rebuild()
            return transition_func
        return decorator

    def contagion(self):
        """
        Decorator for adding custom contagion process functions.
        Contagion process functions should have signature: func(x, x_next, params) -> None
        where x, x_next are dict mapping state names to arrays of shape (num_categories,)
        params is a dict of parameter values.
        The function modifies x in place.

        Returns
        -------
        decorator : callable
            Decorator function that registers the contagion process

        Examples
        --------
        >>> @model.contagion()
        >>> def infection(x, x_next, params):
        >>>     p = params['transmission_prob']
        >>>     C = params['contact_matrix']
        >>>     x['infectious'] *= jnp.exp(p * C @ (x_next['new_latent'] * x_next['latent'] - 1))
        """
        def decorator(contagion_func: Callable) -> Callable:
            self.contagion_processes.append(contagion_func)
            self._rebuild()
            return contagion_func
        return decorator

    def mobility(self):
        """
        Decorator for adding custom mobility functions.
        Mobility functions should have signature: func(x, params) -> None
        where x is a dict mapping state names to arrays of shape (num_categories,)
        and params is a dict of parameter values. The function modifies x in place.

        On the first call, 'imp_<state>' variables are automatically created for all
        original states. These track importation and are reset to ones each step,
        analogous to 'new_<state>' variables.

        Warnings
        --------
        Experimental: the mobility API may change in future versions.

        Returns
        -------
        decorator : callable
            Decorator function that registers the mobility

        Examples
        --------
        >>> @model.mobility()
        >>> def mobility_infectious(x, params):
        >>>     M = params['mobility_matrix']
        >>>     imp = x['imp_infectious']
        >>>     x['infectious'] = M @ (imp * x['infectious']) - diagonal(M) * (imp - 1) * x['infectious']
        """
        def decorator(mobility_func: Callable) -> Callable:
            # On first mobility registration, create imp_<state> for all original states
            if not self.imp_states:
                original_states = self.states - self.new_states
                self.imp_states = {f'imp_{state}' for state in original_states}
                self.states.update(self.imp_states)
            self.mobility_processes.append(mobility_func)
            self._rebuild()
            return mobility_func
        return decorator


    def add_transition(self, source: StateName, target: StateName, transition_prob: ParamName) -> None:
        """
        Add a transition from source to target state.
        Creates a transition function that moves individuals from source to target
        with probability specified by the parameter.

        Notes
        -----
        Transitions are applied in the order they are defined, so define them from the
        first to the last stage of the disease. Otherwise, an individual could go through
        two transitions in the same time step.

        Parameters
        ----------
        source : StateName
            Source state name
        target : StateName
            Target state name
        transition_prob : ParamName
            Name of the parameter controlling transition probability

        Raises
        ------
        ValueError
            If source or target not in states, or transition_prob not in parameters

        Examples
        --------
        >>> model.add_transition('latent', 'infectious', 'progression_prob')
        """
        if source not in self.states:
            raise ValueError(f"Source state '{source}' not in model states")
        if target not in self.states:
            raise ValueError(f"Target state '{target}' not in model states")
        if transition_prob not in self.param_names:
            raise ValueError(f"Parameter '{transition_prob}' not in model parameters")

        @self.transition()
        def transition_func(x, params):
            p = params[transition_prob]
            x[source] = x[source] * (1 - p) + x["new_"+target] * x[target] * p

    def add_contagion(self, source: StateName, target: StateName, transmission_prob: ParamName,
                            contact_matrix: ParamName) -> None:
        """
        Add a contagion-based process where source state generate new target states through contacts.
        Contacts between individuals of different categories are controlled by the contact matrix.
        The transmission probability controls whether a contact generates a new target state.
        Uses a Poisson distribution for the number of contacts.

        Notes
        -----
        We are considering a branching process, depletion of susceptible is not accounted for.

        Parameters
        ----------
        source : StateName
            Source state name (e.g., 'infectious')
        target : StateName
            Target state name (e.g., 'latent')
        transmission_prob : ParamName
            Name of the parameter controlling transmission probability
        contact_matrix : ParamName
            Name of the parameter for the contact matrix between categories of individuals

        Raises
        ------
        ValueError
            If source or target not in states, or transition_prob or contact_matrix not in parameters

        Examples
        --------
        >>> model.add_contagion('infectious', 'latent', 'transmission_prob', 'contact_matrix')
        """
        if source not in self.states:
            raise ValueError(f"Source state '{source}' not in model states")
        if target not in self.states:
            raise ValueError(f"Target state '{target}' not in model states")
        if transmission_prob not in self.param_names:
            raise ValueError(f"Parameter '{transmission_prob}' not in model parameters")
        if contact_matrix not in self.param_names:
            raise ValueError(f"Parameter '{contact_matrix}' not in model parameters")

        @self.contagion()
        def contagion_func(x, x_next, params):
            p = params[transmission_prob]
            C = params[contact_matrix]
            x[source] *= jnp.exp(p * C @ (x_next["new_"+target] * x_next[target] - 1))


    def add_mobility(self, source: StateName, mobility_matrix: ParamName) -> None:
        """
        Add mobility process for individuals of source state.
        Creates a mobility function that redistributes individuals across categories:
            x[source] = M @ (imp * x[source]) - diag(M) * (imp - 1) * x[source]

        Parameters
        ----------
        source : StateName
            Source state name
        mobility_matrix : ParamName
            Name of the parameter for the mobility matrix between categories of individuals

        Raises
        ------
        ValueError
            If source not in states, or mobility_matrix not in parameters

        Warnings
        --------
        Experimental: the mobility API may change in future versions.

        Examples
        --------
        >>> model.add_mobility('latent', 'mobility_matrix')
        """
        if source not in self.states:
            raise ValueError(f"Source state '{source}' not in model states")
        if mobility_matrix not in self.param_names:
            raise ValueError(f"Parameter '{mobility_matrix}' not in model parameters")

        @self.mobility()
        def mobility_func(x, params):
            M = params[mobility_matrix]
            imp = x["imp_"+source]
            x[source] = M @ (imp * x[source]) - diagonal(M) * (imp - 1) * x[source]


    def add_observable(self, state: StateName, t_obs: List[int], categories: Optional[Any] = None,
                      func: Optional[Callable] = None) -> None:
        """
        Add an observable to the model.

        Parameters
        ----------
        state : StateName
            State name
        t_obs : array-like of int
            Time observation points
        categories : array-like, optional
            Category indices to observe. Default is all categories.
        func : callable, optional
            Function with signature func(y, params) -> scalar. Default is identity (returns y).

        Raises
        ------
        ValueError
            If state not in model states

        Examples
        --------
        >>> model.add_observable('new_infectious', [10, 20, 30])
        """
        if state not in self.states:
            raise ValueError(f"State '{state}' not in model states")

        # Apply defaults
        if categories is None:
            categories = jnp.arange(self.num_categories)
        if func is None:
            func = lambda y, params: y

        # Preprocess and store
        self.observables.append({
            'state': state,
            't_obs': jnp.atleast_1d(jnp.array(t_obs)),
            'categories': jnp.array(categories),
            'func': func
        })
        self.T = max(self.T, int(max(t_obs))) # Update maximal time for recursive evaluation
        self._rebuild()

    def clear_observables(self) -> None:
        """
        Remove all observables previously added via add_observable.

        Resets the model's observables list and the implied time horizon
        (`self.T`) to its default. All other model components (parameters,
        transitions, contagions, mobility, initial condition) are preserved.

        Examples
        --------
        >>> model.add_observable('new_infectious', [1, 2, 3])
        >>> model.clear_observables()
        >>> model.add_observable('new_infectious', [10, 20])  # start fresh
        """
        self.observables = []
        self.T = 1
        self._rebuild()

    def _get_observables_function(self) -> Callable:
        """
        Get a JIT-compiled function that computes observables.

        Returns
        -------
        observables_function : callable
            JIT-compiled function with signature observables_function(y, params) -> obs
        """
        observables_info = self.observables.copy()
        num_categories = self.num_categories
        states = sorted(self.states)
        T = self.T

        # Pre-process: group observables by state for batched updates
        state_obs_map = {}
        for i, info in enumerate(observables_info):
            state = info['state']
            if state not in state_obs_map:
                state_obs_map[state] = []
            state_obs_map[state].append({
                'obs_idx': i,
                't_obs': info['t_obs'],
                'categories': info['categories'],
                'func': info['func']
            })

        def observables_function(y, params):
            # Initialize obs as dict of 2D arrays: {state: array(T+1, num_categories)}
            # Index 0 corresponds to t=0 (initial state), index T corresponds to t=T
            obs = {state: jnp.ones((T + 1, num_categories), dtype=y.dtype) for state in states}

            # Process observables grouped by state
            for state, obs_list in state_obs_map.items():
                state_obs = obs[state]

                # Update for each observable of this state
                for obs_info in obs_list:
                    obs_idx = obs_info['obs_idx']
                    func_value = obs_info['func'](y[obs_idx], params)
                    categories = obs_info['categories']
                    t_obs_array = obs_info['t_obs']  # 0-indexed: t=0 is initial state

                    # Create boolean mask for conditional update (avoids advanced indexing)
                    time_indices = jnp.arange(T + 1)[:, None]  # Shape (T+1, 1)
                    cat_indices = jnp.arange(num_categories)[None, :]  # Shape (1, num_categories)

                    # Mask is True where we should multiply by func_value
                    time_mask = jnp.isin(time_indices, t_obs_array)  # Shape (T+1, 1)
                    cat_mask = jnp.isin(cat_indices, categories)  # Shape (1, num_categories)
                    mask = time_mask & cat_mask  # Shape (T+1, num_categories)

                    # Apply conditional update
                    state_obs = jnp.where(mask, state_obs * func_value, state_obs)

                obs[state] = state_obs

            return obs

        return observables_function


    def _get_step_function(self) -> Callable:
        """
        Get a JIT-compiled step function that applies all transition, contagion, and mobility processes.

        Returns
        -------
        step : callable
            JIT-compiled function with signature step(x, params) -> x
        """
        transition_processes = self.transition_processes.copy()
        contagion_processes = self.contagion_processes.copy()
        mobility_processes = self.mobility_processes.copy()

        new_states = self.new_states.copy()
        imp_states = self.imp_states.copy()
        num_categories = self.num_categories

        def step(x, params):
            x_next = x.copy() #since going backward in time, x represents states at next time
            for transition_func in transition_processes:
                transition_func(x, params)
            for contagion_func in contagion_processes:
                contagion_func(x, x_next, params)
            for mobility_func in mobility_processes:
                mobility_func(x, params)

            #new and imp states are reset at the end of a day
            sample_array = x[next(iter(x))]
            reset = jnp.ones(num_categories, dtype=sample_array.dtype)
            for new_state in new_states:
                x[new_state] = reset
            for imp_state in imp_states:
                x[imp_state] = reset
            return x

        return step


    def _get_pgf(self) -> Callable:
        """
        Get a JIT-compiled PGF function that evolves the system over T time steps.

        Returns
        -------
        pgf : callable
            JIT-compiled function with signature
            ``pgf(y, infer_params, runtime_params) -> result``.
        """
        fixed_params = self.fixed_params.copy()
        virtual_params_resolver = self.virtual_params_resolver
        time_slicer = self.time_slicer
        step_function = self.step_function
        initial_condition_func = self.initial_condition_func
        observables_function = self.observables_function
        T = self.T
        states = self.states.copy()
        num_categories = self.num_categories

        infer_defaults = self.infer_params_defaults.copy()
        runtime_defaults = self.runtime_params.copy()

        @jax.jit
        def pgf(y, infer_params=infer_defaults, runtime_params=runtime_defaults):
            x = {state: jnp.ones(num_categories, dtype=y.dtype) for state in states}
            virtual_params = virtual_params_resolver(infer_params, runtime_params)
            params = fixed_params | infer_params | runtime_params | virtual_params

            obs = observables_function(y, params)

            # Split observables: obs_initial for t=0, obs_scan for t=1,...,T
            obs_initial = {state: obs[state][0] for state in obs}
            obs_scan = {state: obs[state][1:] for state in obs}  # Shape (T, num_categories)

            # Reverse obs_scan for backward iteration: t=T, T-1, ..., 1
            obs_scan_reversed = {state: obs_scan[state][::-1] for state in obs_scan}
            # Time indices for parameter slicing: T-1, T-2, ..., 0 (for T dynamics steps)
            time_indices_reversed = jnp.arange(T - 1, -1, -1)

            def body_fn(x, inputs):
                t_idx, obs_t = inputs
                params_t = time_slicer(params, t_idx)
                x = jax.tree.map(lambda a, b: a * b, x, obs_t)
                return step_function(x, params_t), None

            x, _ = jax.lax.scan(body_fn, x, (time_indices_reversed, obs_scan_reversed))

            # Apply observables at t=0 (initial state)
            x = jax.tree.map(lambda a, b: a * b, x, obs_initial)

            return initial_condition_func(x, params)

        return pgf


    def _get_cgf(self) -> Callable:
        """
        Get a JIT-compiled CGF function that evolves the system over T time steps.

        Returns
        -------
        cgf : callable
            JIT-compiled function with signature
            ``cgf(y, infer_params, runtime_params) -> result``.
        """
        pgf = self.pgf
        infer_defaults = self.infer_params_defaults.copy()
        runtime_defaults = self.runtime_params.copy()

        @jax.jit
        def cgf(y, infer_params=infer_defaults, runtime_params=runtime_defaults):
            y_exp = jax.tree.map(jnp.exp, y)

            return jax.tree.map(jnp.log, pgf(y_exp, infer_params, runtime_params))

        return cgf


    def _rebuild(self) -> None:
        """
        Rebuild all compiled functions after model changes.
        """
        super()._rebuild()
        self.observables_function = self._get_observables_function()
        self.step_function = self._get_step_function()
        self.pgf = self._get_pgf()
        self.cgf = self._get_cgf()

        # Define mean, cov and derivative with respect to infer params
        y = jnp.zeros(len(self.observables))
        infer_defaults = self.infer_params_defaults.copy()
        runtime_defaults = self.runtime_params.copy()
        mean_fn = jax.jit(jax.jacrev(self.cgf))
        cov_fn = jax.jit(jax.jacfwd(jax.jacrev(self.cgf)))
        dmean_fn = jax.jit(jax.jacfwd(jax.jacrev(self.cgf), argnums=1))
        dcov_fn = jax.jit(jax.jacfwd(jax.jacfwd(jax.jacrev(self.cgf)), argnums=1))

        self.mean = lambda infer_params=infer_defaults, runtime_params=runtime_defaults: mean_fn(y, infer_params, runtime_params)
        self.cov = lambda infer_params=infer_defaults, runtime_params=runtime_defaults: cov_fn(y, infer_params, runtime_params)
        self.dmean = lambda infer_params=infer_defaults, runtime_params=runtime_defaults: dmean_fn(y, infer_params, runtime_params)
        self.dcov = lambda infer_params=infer_defaults, runtime_params=runtime_defaults: dcov_fn(y, infer_params, runtime_params)


    def initial_condition(self):
        """
        Decorator for setting initial condition function.
        Initial condition function should have signature: func(x, params) -> float
        where x is a dict mapping state names to arrays of shape (num_categories,)
        and params is a dict of parameter values.

        Notes
        -----
        Only one initial condition function can be set.

        Returns
        -------
        decorator : callable
            Decorator function that registers the initial condition
        Examples
        --------
        >>> @model.initial_condition()
        >>> def init(x, params):
        >>>     return jnp.mean(x['infectious'])**10

        """
        def decorator(init_func: Callable) -> Callable:
            self.initial_condition_func = init_func
            self._rebuild()
            return init_func
        return decorator


    def set_initial_condition(self, cluster_size: ParamName, states: List[StateName],
                              categories: Optional[Any] = None, state_weights: Optional[Any] = None,
                              category_weights: Optional[Any] = None, dist: str = 'deterministic') -> None:
        """
        Set initial condition with individuals distributed across states and categories.

        Parameters
        ----------
        cluster_size : ParamName
            Parameter name for total expected number of individuals
        states : list of StateName
            States to seed (must be original states, not new_* states)
        categories : array-like of int, optional
            Category indices to seed. Default is all categories.
        state_weights : array-like, optional
            State weights (shape: len(states),). Normalized internally. Default is uniform.
        category_weights : array-like, optional
            Category weights (shape: len(categories),). Normalized internally. Default is uniform.
        dist : str, optional
            Distribution for cluster size: 'deterministic' (default) or 'poisson'.

        Raises
        ------
        ValueError
            If any state not in original states, cluster_size not defined, or invalid dist

        Examples
        --------
        >>> model.set_initial_condition('initial_cases', ['latent', 'infectious'])
        >>> # With Poisson-distributed initial cases
        >>> model.set_initial_condition('initial_cases', ['latent'], dist='poisson')
        """
        # Validate states (original states only, not new_* or imp_*)
        original_states = self.states - self.new_states - self.imp_states
        for state in states:
            if state not in original_states:
                raise ValueError(f"State '{state}' not in original model states: {original_states}")

        # Validate parameters
        if cluster_size not in self.param_names:
            raise ValueError(f"Parameter '{cluster_size}' not in model parameters")

        # Validate dist
        if dist not in ('deterministic', 'poisson'):
            raise ValueError(f"dist must be 'deterministic' or 'poisson', got '{dist}'")

        # Apply defaults
        if categories is None:
            categories = jnp.arange(self.num_categories)
        else:
            categories = jnp.array(categories)

        num_states = len(states)
        num_cats = len(categories)

        if state_weights is None:
            state_weights = jnp.ones(num_states) / num_states
        else:
            state_weights = jnp.array(state_weights)
            state_weights = state_weights / jnp.sum(state_weights)

        if category_weights is None:
            category_weights = jnp.ones(num_cats) / num_cats
        else:
            category_weights = jnp.array(category_weights)
            category_weights = category_weights / jnp.sum(category_weights)

        # extend weights over both dimensions
        sw = state_weights[:, None]
        cw = category_weights[None, :]

        def weighted_pgf_arg(x):
            xstack = jnp.stack([x[state][categories] for state in states])
            return jnp.sum(sw * cw * xstack)

        if dist == 'poisson':
            @self.initial_condition()
            def init(x, params):
                return jnp.exp(params[cluster_size] * (weighted_pgf_arg(x) - 1))
        else:  # deterministic
            @self.initial_condition()
            def init(x, params):
                return weighted_pgf_arg(x) ** params[cluster_size]
