import jax
import jax.numpy as jnp
from .base import Model, ParamName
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
        'new_<state>' is automatically created (e.g., 'infectious' -> 'new_infectious')
    contact_matrix : array
        Contact matrix for age-structured models
    nb_categories : int
        Number of categories for individuals (e.g., number of age groups)
    T : int
        Number of time steps for model evolution, determined by latest observable
    transition_processes : list
        List of transition process functions that modify state x in place
    contact_processes : list
        List of contact process functions with signature func(x, x_next, params) -> None
    mobility_processes : list
        List of mobility process functions that modify state x in place
    observables : list
        List of observable specifications
    initial_conditions_func : callable or None
        Function to set initial conditions with signature func(x, params) -> x
    """

    def __init__(self, states: List[StateName], nb_categories: int):
        """
        Initialize the EpiModel.

        Parameters
        ----------
        states : list of StateName
            List of compartmental state names. For each state, a corresponding
            'new_<state>' will be automatically created.
        nb_categories : int
            Number of categories for individuals (e.g., number of age groups)

        Examples
        --------
        >>> model = EpiModel(states=['latent', 'infectious', 'recovered'], T=100)
        >>> # model.states will contain: {'latent', 'infectious', 'recovered',
        >>> #                             'new_latent', 'new_infectious', 'new_recovered'}
        """
        super().__init__()
        #contact matrix among categories of individuals
        self.nb_categories = nb_categories

        self.states = set(states)
        # Automatically create new_<state> for each state
        self.new_states = {f'new_{state}' for state in states}
        self.states.update(self.new_states)

        self.T = 1 #default
        self.transition_processes = []
        self.contact_processes = []
        self.mobility_processes = []
        self.observables = []
        self.initial_conditions_func = None

        self._rebuild() #redefine jit compiled functions


    def transition(self):
        """
        Decorator for adding custom transition functions.
        Transition functions should have signature: func(x, params) -> None
        where x is a dict mapping state names to arrays of shape (nb_categories,)
        and params is a dict of parameter values. The function modifies x in place.
        Returns
        -------
        decorator : callable
            Decorator function that registers the transition

        Examples
        --------
        >>> @model.transition()
        >>> def recovery(x, params):
        >>>     p = params['recovery_prob']
        >>>     x['infectious'] = x['infectious'] * (1 - p) + x['recovered'] * p
        """
        def decorator(transition_func: Callable) -> Callable:
            self.transition_processes.append(transition_func)
            self._rebuild()
            return transition_func
        return decorator

    def contact(self):
        """
        Decorator for adding custom contact process functions.
        Generative process functions should have signature: func(x, x_next, params) -> None
        where x, x_next are dict mapping state names to arrays of shape (nb_categories,)
        params is a dict of parameter values.
        The function modifies x in place.
        Returns
        -------
        decorator : callable
            Decorator function that registers the contact process

        Examples
        --------
        >>> @model.contact()
        >>> def infection(x, x_next, params):
        >>>     p = params['transmission_prob']
        >>>     C = params['contact_matrix']
        >>>     x['infectious'] *= jnp.exp(p * C @ (x_next['latent'] - 1))
        """
        def decorator(contact_func: Callable) -> Callable:
            self.contact_processes.append(contact_func)
            self._rebuild()
            return contact_func
        return decorator

    def mobility(self):
        """
        Decorator for adding custom mobility functions.
        Mobility functions should have signature: func(x, params) -> None
        where x is a dict mapping state names to arrays of shape (nb_categories,)
        and params is a dict of parameter values. The function modifies x in place.
        Returns
        -------
        decorator : callable
            Decorator function that registers the mobility

        Examples
        --------
        >>> @model.mobility()
        >>> def mobility_infectious(x, params):
        >>>     M = params['mobility_matrix']
        >>>     x['infectious'] = M @ x['infectious']
        """
        def decorator(mobility_func: Callable) -> Callable:
            self.mobility_processes.append(mobility_func)
            self._rebuild()
            return mobility_func
        return decorator


    def add_transition(self, source: StateName, target: StateName, transition_prob: ParamName) -> None:
        """
        Add a transition from source to target state.
        Creates a transition function that moves individuals from source to target
        with probability specified by the parameter.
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

        def transition_func(x, params):
            p = params[transition_prob]
            x[source] = x[source] * (1 - p) + x["new_"+target] * x[target] * p

        self.transition_processes.append(transition_func)
        self._rebuild()

    def add_contact(self, source: StateName, target: StateName, transmission_prob: ParamName,
                            contact_matrix: ParamName) -> None:
        """
        Add a contact-based process where source state generate new target states through contacts.
        Contacts between individuals of different categories are controlled by the contact matrix.
        The transmission probability controls whether a contact generates a new target state.
        Uses a Poisson distribution for the number of contacts.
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
        >>> model.add_contact('infectious', 'latent', 'transmission_prob')
        """
        if source not in self.states:
            raise ValueError(f"Source state '{source}' not in model states")
        if target not in self.states:
            raise ValueError(f"Target state '{target}' not in model states")
        if transmission_prob not in self.param_names:
            raise ValueError(f"Parameter '{transmission_prob}' not in model parameters")
        if contact_matrix not in self.param_names:
            raise ValueError(f"Parameter '{contact_matrix}' not in model parameters")


        def contact_func(x, x_next, params):
            p = params[transmission_prob]
            C = params[contact_matrix]
            x[source] *= jnp.exp(p * C @ (x_next["new_"+target] * x_next[target] - 1))

        self.contact_processes.append(contact_func)
        self._rebuild()


    def add_mobility(self, source: StateName, mobility_matrix: ParamName) -> None:
        """
        Add mobility process for individuals of source state.
        Creates a mobility function that changes the category of individuals, determined by
        the mobility matrix.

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
        Examples
        --------
        >>> model.add_mobility('latent', 'mobility_matrix')
        """
        if source not in self.states:
            raise ValueError(f"Source state '{source}' not in model states")
        if mobility_matrix not in self.param_names:
            raise ValueError(f"Parameter '{mobility_matrix}' not in model parameters")

        def mobility_func(x, params):
            M = params[mobility_matrix]
            x[source] = M @ x[source]

        self.mobility_processes.append(mobility_func)
        self._rebuild()


    def add_observable(self, state: StateName, tobs: List[int], categories: Optional[Any] = None,
                      func: Optional[Callable] = None) -> None:
        """
        Add an observable to the model.
        Parameters
        ----------
        state : StateName
            State name
        tobs : list of int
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
        >>> model.add_observable('infectious', [10, 20, 30])
        """
        if state not in self.states:
            raise ValueError(f"State '{state}' not in model states")

        # Apply defaults
        if categories is None:
            categories = jnp.arange(self.nb_categories)
        if func is None:
            func = lambda y, params: y

        # Preprocess and store
        self.observables.append({
            'state': state,
            'tobs': jnp.atleast_1d(jnp.array(tobs)),
            'categories': jnp.array(categories),
            'func': func
        })
        self.T = max(self.T, int(jnp.max(tobs))) # Update maximal time for recursive evaluation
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
        nb_categories = self.nb_categories
        states = sorted(self.states)
        T = self.T

        # Pre-process: group observables by state for batched updates
        state_obs_map = {}  # {state: [(obs_idx, tobs, categories, func), ...]}
        for i, info in enumerate(observables_info):
            state = info['state']
            if state not in state_obs_map:
                state_obs_map[state] = []
            state_obs_map[state].append({
                'obs_idx': i,
                'tobs': info['tobs'],
                'categories': info['categories'],
                'func': info['func']
            })

        def observables_function(y, params):
            # Initialize obs as dict of 2D arrays: {state: array(T, nb_categories)}
            obs = {state: jnp.ones((T, nb_categories)) for state in states}

            # Process observables grouped by state
            for state, obs_list in state_obs_map.items():
                state_obs = obs[state]

                # Update for each observable of this state
                for obs_info in obs_list:
                    obs_idx = obs_info['obs_idx']
                    func_value = obs_info['func'](y[obs_idx], params)
                    categories = obs_info['categories']
                    tobs_array = obs_info['tobs'] - 1

                    # Create boolean mask for conditional update (avoids advanced indexing)
                    time_indices = jnp.arange(T)[:, None]  # Shape (T, 1)
                    cat_indices = jnp.arange(nb_categories)[None, :]  # Shape (1, nb_categories)

                    # Mask is True where we should multiply by func_value
                    time_mask = jnp.isin(time_indices, tobs_array)  # Shape (T, 1)
                    cat_mask = jnp.isin(cat_indices, categories)  # Shape (1, nb_categories)
                    mask = time_mask & cat_mask  # Shape (T, nb_categories)

                    # Apply conditional update
                    state_obs = jnp.where(mask, state_obs * func_value, state_obs)

                obs[state] = state_obs

            return obs

        return observables_function


    def _get_step_function(self) -> Callable:
        """
        Get a JIT-compiled step function that applies all transition, contact, and mobility processes.
        Returns
        -------
        step : callable
            JIT-compiled function with signature step(x, params) -> x
        """
        transition_processes = self.transition_processes.copy()
        contact_processes = self.contact_processes.copy()
        mobility_processes = self.mobility_processes.copy()

        new_states = self.new_states.copy()
        reset = jnp.ones(self.nb_categories)

        def step(x, params):
            x_next = x.copy() #since going backward in time, x represents states at next time
            for transition_func in transition_processes:
                transition_func(x, params)
            for contact_func in contact_processes:
                contact_func(x, x_next, params)
            for mobility_func in mobility_processes:
                mobility_func(x, params)

            #new states are reset at the end of a day
            for new_state in new_states:
                x[new_state] = reset.copy()
            return x

        return step

    def _get_cgf(self) -> Callable:
        """
        Get a JIT-compiled CGF function that evolves the system over T time steps.
        Returns
        -------
        cgf : callable
            JIT-compiled function with signature cgf(x, infer_params) -> result
        """
        fixed_params = self.fixed_params.copy()
        virtual_params_resolver = self.virtual_params_resolver
        time_slicer = self.time_slicer
        step_function = self.step_function
        initial_conditions_func = self.initial_conditions_func
        observables_function = self.observables_function
        T = self.T
        #initialize state variables (and marginalize on them)
        x0 = {state: jnp.ones(self.nb_categories) for state in self.states}

        @jax.jit
        def cgf(y, infer_params):
            x = x0.copy()
            virtual_params = virtual_params_resolver(infer_params)
            params = fixed_params | infer_params | virtual_params

            y_exp = jax.tree.map(jnp.exp, y)

            obs = observables_function(y_exp, params)

            # Reverse obs arrays along time dimension for backward iteration
            obs_reversed = {state: obs[state][::-1] for state in obs}
            # Create reversed time indices
            time_indices_reversed = jnp.arange(T-1, -1, -1)

            def body_fn(x, inputs):
                t_idx, obs_t = inputs
                params_t = time_slicer(params, t_idx)
                x = jax.tree.map(lambda a, b: a*b, x, obs_t)
                return step_function(x, params_t), None

            x, _ = jax.lax.scan(body_fn, x, (time_indices_reversed, obs_reversed))
            x = initial_conditions_func(x, params)

            return jax.tree.map(jnp.log, x)

        return cgf



    def _rebuild(self) -> None:
        """
        Rebuild all compiled functions after model changes.
        """
        super()._rebuild()
        self.observables_function = self._get_observables_function()
        self.step_function = self._get_step_function()
        self.cgf = self._get_cgf()

        # Define mean, cov and derivative with respect to infer params
        y = jnp.zeros(len(self.observables))
        self.mean = lambda infer_params: jax.jacfwd(self.cgf)(y,infer_params)
        self.cov =  lambda infer_params: jax.jacfwd(jax.jacfwd(self.cgf))(y,infer_params)
        self.dmean = lambda infer_params: jax.jacfwd(jax.jacfwd(self.cgf), argnums=1)(y,infer_params)
        self.dcov = lambda infer_params: jax.jacfwd(jax.jacfwd(jax.jacfwd(self.cgf)), argnums=1)(y,infer_params)


    def initial_conditions(self):
        """
        Decorator for setting initial conditions function.
        Initial conditions function should have signature: func(x, params) -> float
        where x is a dict mapping state names to arrays of shape (nb_categories,)
        and params is a dict of parameter values.

        NOTE: Only one initial condition function can be set.

        Returns
        -------
        decorator : callable
            Decorator function that registers the initial conditions
        Examples
        --------
        >>> @model.initial_conditions()
        >>> def init(x, params):
        >>>     return jnp.mean(x['infectious'])**10

        """
        def decorator(init_func: Callable) -> Callable:
            self.initial_conditions_func = init_func
            self._rebuild()
            return init_func
        return decorator
