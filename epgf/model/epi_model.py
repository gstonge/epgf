import jax
import jax.numpy as jnp
from .base import Model
from typing import List, Set, Optional, Any, Callable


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
        Number of age/risk categories (last dimension of contact matrix)
    T : int
        Number of time steps for model evolution
    transitions : list
        List of transition functions that modify state x in place
    generative_processes : list
        List of generative process functions with signature func(x, x_prev, params) -> None
    observables : list
        List of observable specifications
    initial_conditions_func : callable or None
        Function to set initial conditions with signature func(x, params) -> x
    surrogate : str
        Surrogate distribution for the loglikelihood calculation
    """

    def __init__(self, states: List[str], T: int, contact_matrix: Optional[Any] = None,
                 time_varying_contact: bool = False, infer_contact: bool = False,
                 surrogate='normal'):
        """
        Initialize the EpiModel.

        Parameters
        ----------
        states : list of str
            List of compartmental state names. For each state, a corresponding
            'new_<state>' will be automatically created.
        T : int
            Number of time steps for model evolution
        contact_matrix : array-like, optional
            Contact matrix for age-structured models. Default is jnp.array([1.])
        time_varying_contact : bool, default=False
            Whether contact matrix varies over time
        infer_contact : bool, default=False
            Whether contact matrix should be inferred
        surrogate : str, default='normal'
            Surrogate distribution for the loglikelihood calculation

        Examples
        --------
        >>> model = EpiModel(states=['latent', 'infectious', 'recovered'], T=100)
        >>> # model.states will contain: {'latent', 'infectious', 'recovered',
        >>> #                             'new_latent', 'new_infectious', 'new_recovered'}
        """
        super().__init__()
        #contact matrix among categories of individuals
        if contact_matrix is None:
            contact_matrix = jnp.array([1.])
        self.nb_categories = contact_matrix.shape[-1]

        self.states = set(states)
        self.surrogate = surrogate
        # Automatically create new_<state> for each state
        self.new_states = {f'new_{state}' for state in states}
        self.states.update(self.new_states)
        # Create state to index mapping
        self.state_to_idx = {state: idx for idx, state in enumerate(sorted(self.states))}
        self.T = T
        self.transitions = []
        self.generative_processes = []
        self.observables = []
        self.initial_conditions_func = None

        param_type = 'infer' if infer_contact else 'fixed'
        self.add_param('contact_matrix', contact_matrix, param_type=param_type,
                       time_varying=time_varying_contact)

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
        >>>     recovery_prob = params['gamma']
        >>>     x['infectious'] = x['infectious'] * (1 - recovery_prob) + x['recovered'] * recovery_prob
        """
        def decorator(transition_func: Callable) -> Callable:
            self.transitions.append(transition_func)
            self._rebuild()
            return transition_func
        return decorator

    def generative(self):
        """
        Decorator for adding custom generative process functions.
        Generative process functions should have signature: func(x, x_prev, params) -> None
        where x, x_prev are dict mapping state names to arrays of shape (nb_categories,)
        params is a dict of parameter values.
        The function modifies x in place.
        Returns
        -------
        decorator : callable
            Decorator function that registers the generative process
        Examples
        --------
        >>> @model.generative()
        >>> def infection(x, x_prev, params):
        >>>     transmission_prob = params['beta']
        >>>     contact_matrix = params['contact_matrix']
        >>>     x['infectious'] *= jnp.exp(transmission_prob * contact_matrix @ (x_prev['latent'] - 1))
        """
        def decorator(generative_func: Callable) -> Callable:
            self.generative_processes.append(generative_func)
            self._rebuild()
            return generative_func
        return decorator

    def add_transition(self, source: str, target: str, param_name: str) -> None:
        """
        Add a transition from source to target state.
        Creates a transition function that moves individuals from source to target
        with prob specified by the parameter.
        Parameters
        ----------
        source : str
            Source state name
        target : str
            Target state name
        param_name : str
            Name of the parameter controlling transition prob
        Raises
        ------
        ValueError
            If source or target not in states, or param_name not in parameters
        Examples
        --------
        >>> model.add_transition('latent', 'infectious', 'progression_prob')
        """
        if source not in self.states:
            raise ValueError(f"Source state '{source}' not in model states")
        if target not in self.states:
            raise ValueError(f"Target state '{target}' not in model states")
        if param_name not in self.param_names:
            raise ValueError(f"Parameter '{param_name}' not in model parameters")

        def transition_func(x, params):
            param = params[param_name]
            x[source] = x[source] * (1 - param) + x["new_"+target] * x[target] * param

        self.transitions.append(transition_func)
        self._rebuild()

    def add_generative_process(self, source: str, target: str, param_name: str) -> None:
        """
        Add a contact-based generative process where source state generate new target states.
        Uses the PGF associated to a Poisson distribution.
        Parameters
        ----------
        source : str
            Source state name (e.g., 'infectious')
        target : str
            Target state name (e.g., 'latent')
        param_name : str
            Name of the parameter controlling transmission prob
        Raises
        ------
        ValueError
            If source or target not in states, or param_name not in parameters
        Examples
        --------
        >>> model.add_generative_process('infectious', 'latent', 'transmission_prob')
        """
        if source not in self.states:
            raise ValueError(f"Source state '{source}' not in model states")
        if target not in self.states:
            raise ValueError(f"Target state '{target}' not in model states")
        if param_name not in self.param_names:
            raise ValueError(f"Parameter '{param_name}' not in model parameters")

        def generative_func(x, x_prev, params):
            param = params[param_name]
            contact_matrix = params['contact_matrix']
            x[source] *= jnp.exp(param * contact_matrix @ (x_prev["new_"+target] * x_prev[target] - 1))

        self.generative_processes.append(generative_func)
        self._rebuild()

    def add_observable(self, state: str, tobs: List[int], categories: Optional[Any] = None,
                      func: Optional[Callable] = None) -> None:
        """
        Add an observable to the model.
        Parameters
        ----------
        state : str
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
        Get a JIT-compiled step function that applies all transitions and generative processes.
        Returns
        -------
        step : callable
            JIT-compiled function with signature step(x, params) -> x
        """
        transitions = self.transitions.copy()
        generative_processes = self.generative_processes.copy()
        new_states = self.new_states.copy()
        reset = jnp.ones(self.nb_categories)

        def step(x, params):
            x_prev = x.copy()
            for transition in transitions:
                transition(x, params)
            for generative in generative_processes:
                generative(x, x_prev, params)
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

    def _get_loglikelihood(self):
        """
        Create log-likelihood function for parameter estimation.

        Returns
        -------
        loglikelihood : callable
            JAX-compiled loglikelihood(infer_params, data) function
        """

        ###NOTE: transfer different surrogate likelihood to another module

        @jax.jit
        def loglikelihood_normal(infer_params, data):
            """
            Compute log-likelihood for given parameters and observed data.

            The likelihood is assumes a multivariate normal distribution
            with mean and covariance given by the first and second cumulants.

            Parameters
            ----------
            infer_params : dict
                Dictionary of inferred parameter values
            data : array
                Observed data vector
            Returns
            -------
            float
                Log-likelihood value
            """
            mean = self.mean(infer_params)
            cov = self.cov(infer_params)

            dim = mean.shape[0]
            s, logdet = jnp.linalg.slogdet(cov)
            v = data - mean
            cov_inv_v = jnp.linalg.solve(cov, v)

            ll = -dim * jnp.log(2 * jnp.pi) / 2 - logdet / 2 - jnp.dot(v, cov_inv_v) / 2
            return ll


        @jax.jit
        def loglikelihood_lognormal(infer_params, data, translation=-0.5):
            """
            Compute log-likelihood for translated multivariate lognormal distribution.

            Parameters are obtained via moment matching to model mean and covariance.

            Parameters
            ----------
            infer_params : dict
                Dictionary of inferred parameter values
            data : array
                Observed count data vector
            translation : float, optional
                Translation parameter defining support [translation, ∞). Default: -0.5

            Returns
            -------
            float
                Log-likelihood value

            Notes
            -----
            If log-space covariance is not positive definite, slogdet will return 
            sign <= 0 and computation may fail or return nan/inf.
            """
            target_mean = self.mean(infer_params)
            target_cov = self.cov(infer_params)
            dim = target_mean.shape[0]

            # Moment matching for marginals
            shifted_mean = target_mean - translation
            target_var = jnp.diag(target_cov)

            log_space_var = jnp.log1p(target_var / shifted_mean**2)
            log_space_std = jnp.sqrt(log_space_var)
            log_space_mean = jnp.log(shifted_mean) - log_space_var / 2

            # Moment matching for covariances
            mean_sum = log_space_mean[:, None] + log_space_mean[None, :]
            var_sum = log_space_var[:, None] + log_space_var[None, :]
            scaling_factor = jnp.exp(mean_sum + var_sum / 2)

            std_product = log_space_std[:, None] * log_space_std[None, :]
            log_space_corr = jnp.log1p(target_cov / scaling_factor) / std_product

            log_space_cov = jnp.diag(log_space_std) @ log_space_corr @ jnp.diag(log_space_std)

            # Compute log determinant and check positive definiteness
            sign, logdet = jnp.linalg.slogdet(log_space_cov)

            # Transform data to log-space
            transformed_data = jnp.log(data - translation)

            # Evaluate MVN log-likelihood in transformed space
            residual = transformed_data - log_space_mean
            solved_res = jnp.linalg.solve(log_space_cov, residual)

            gaussian_ll = (-dim * jnp.log(2 * jnp.pi) / 2 
                           - logdet / 2 
                           - jnp.dot(residual, solved_res) / 2)

            # Jacobian correction for transformation
            jacobian_term = -jnp.sum(jnp.log(data - translation))

            return gaussian_ll + jacobian_term

        if self.surrogate == 'normal':
            loglikelihood = loglikelihood_normal
        elif self.surrogate == 'lognormal':
            loglikelihood = loglikelihood_lognormal

        return loglikelihood

    def _get_grad_loglikelihood(self):
        """
        Create analytical gradient of log-likelihood function.
        Computes the gradient with respect to infer_params using analytical expressions.
        Returns
        -------
        grad_loglikelihood : callable
            JAX-compiled grad_loglikelihood(infer_params, data) function
        """
        @jax.jit
        def grad_loglikelihood_normal(infer_params, data):
            """
            Compute analytical gradient of log-likelihood.
            Parameters
            ----------
            infer_params : dict
                Dictionary of inferred parameter values
            data : array
                Observed data vector
            Returns
            -------
            gradient : dict
                Gradient dict with same structure as infer_params
            """
            mean = self.mean(infer_params)
            dmean = self.dmean(infer_params)
            cov = self.cov(infer_params)
            dcov = self.dcov(infer_params)

            cov_inv = jnp.linalg.inv(cov)
            v = data - mean

            # Precompute common terms
            cov_inv_v = cov_inv @ v
            cov_grad_term = -0.5 * cov_inv + 0.5 * (cov_inv @ jnp.outer(v, v) @ cov_inv)

            # Compute gradients using tree.map
            grad_mean_dict = jax.tree.map(lambda dm: jnp.dot(cov_inv_v, dm), dmean)
            grad_cov_dict = jax.tree.map(lambda dc: jnp.sum(cov_grad_term * dc), dcov)
            gradient = jax.tree.map(lambda gm, gc: gm + gc, grad_mean_dict, grad_cov_dict)

            return gradient


        @jax.jit
        def grad_loglikelihood_lognormal(infer_params, data, translation=-0.5):
            """
            Compute analytical gradient of log-likelihood for lognormal distribution.

            Parameters
            ----------
            infer_params : dict
                Dictionary of inferred parameter values
            data : array
                Observed data vector
            translation : float, optional
                Translation parameter. Default: -0.5

            Returns
            -------
            gradient : dict
                Gradient dict with same structure as infer_params
            """
            target_mean = self.mean(infer_params)
            target_cov = self.cov(infer_params)
            dmean = self.dmean(infer_params)
            dcov = self.dcov(infer_params)
            dim = target_mean.shape[0]

            # Forward pass
            shifted_mean = target_mean - translation
            target_var = jnp.diag(target_cov)

            log_space_var = jnp.log1p(target_var / shifted_mean**2)
            log_space_std = jnp.sqrt(log_space_var)
            log_space_mean = jnp.log(shifted_mean) - log_space_var / 2

            mean_sum = log_space_mean[:, None] + log_space_mean[None, :]
            var_sum = log_space_var[:, None] + log_space_var[None, :]
            scaling_factor = jnp.exp(mean_sum + var_sum / 2)

            std_product = log_space_std[:, None] * log_space_std[None, :]
            log_space_corr = jnp.log1p(target_cov / scaling_factor) / std_product

            log_space_cov = jnp.diag(log_space_std) @ log_space_corr @ jnp.diag(log_space_std)

            # Transform data and compute residuals
            transformed_data = jnp.log(data - translation)
            residual = transformed_data - log_space_mean

            # Gradients in log-space
            log_space_cov_inv = jnp.linalg.inv(log_space_cov)
            solved_res = log_space_cov_inv @ residual
            cov_grad_term = -0.5 * log_space_cov_inv + 0.5 * jnp.outer(solved_res, solved_res)

            # Intermediate derivatives
            denom = shifted_mean**2 + target_var

            dmu_dmean_diag = 1.0 / shifted_mean + target_var / (shifted_mean * denom)
            grad_mean_from_mu = solved_res * dmu_dmean_diag

            dmu_dvar_diag = -0.5 / denom
            dstd_dvar_diag = 0.5 / (log_space_std * denom)
            dstd_dmean_diag = -target_var / (log_space_std * shifted_mean * denom)

            grad_mean_from_std = dstd_dmean_diag * 2.0 * jnp.sum(cov_grad_term * log_space_cov, axis=1) / log_space_std

            corr_factor = 1.0 / (scaling_factor * (1.0 + target_cov / scaling_factor) * std_product)
            D = jnp.diag(log_space_std)
            grad_cov_from_corr = D @ cov_grad_term @ D * corr_factor

            grad_std = 2.0 * jnp.sum(cov_grad_term * log_space_cov, axis=1) / log_space_std

            grad_cov_from_std_diag = grad_std * dstd_dvar_diag
            grad_cov_from_mu_diag = solved_res * dmu_dvar_diag

            # Assemble total gradients
            grad_target_mean = grad_mean_from_mu + grad_mean_from_std

            grad_target_cov = grad_cov_from_corr
            diag_contrib = grad_cov_from_std_diag + grad_cov_from_mu_diag
            grad_target_cov = grad_target_cov.at[jnp.diag_indices(dim)].add(diag_contrib)

            # Chain with parameter Jacobians
            grad_mean_dict = jax.tree.map(lambda dm: jnp.dot(grad_target_mean, dm), dmean)
            grad_cov_dict = jax.tree.map(lambda dc: jnp.sum(grad_target_cov * dc), dcov)
            gradient = jax.tree.map(lambda gm, gc: gm + gc, grad_mean_dict, grad_cov_dict)

            return gradient

        if self.surrogate == 'normal':
            grad_loglikelihood = grad_loglikelihood_normal
        elif self.surrogate == 'lognormal':
             grad_loglikelihood = grad_loglikelihood_lognormal

        return grad_loglikelihood

    def _rebuild(self) -> None:
        """
        Rebuild all compiled functions after model changes.
        """
        super()._rebuild()
        self.step_function = self._get_step_function()
        self.observables_function = self._get_observables_function()
        self.cgf = self._get_cgf()

        # Define mean, cov and derivative with respect to infer params
        y = jnp.zeros(len(self.observables))
        self.mean = lambda infer_params: jax.jacfwd(self.cgf)(y,infer_params)
        self.cov =  lambda infer_params: jax.jacfwd(jax.jacfwd(self.cgf))(y,infer_params)
        self.dmean = lambda infer_params: jax.jacfwd(jax.jacfwd(self.cgf), argnums=1)(y,infer_params)
        self.dcov = lambda infer_params: jax.jacfwd(jax.jacfwd(jax.jacfwd(self.cgf)), argnums=1)(y,infer_params)

        # Define loglikelihood based on a multivariate normal
        self.loglikelihood = self._get_loglikelihood()
        self.grad_loglikelihood = self._get_grad_loglikelihood() #faster implementation



    def set_initial_conditions(self, init_func: Callable) -> None:
        """
        Set the initial conditions function for the model.
        Parameters
        ----------
        init_func : callable
            Function with signature func(x, params) -> x that sets initial conditions
        Examples
        --------
        >>> def init(x, params):
        >>>     x['infectious'] = jnp.ones(model.nb_categories) * 10
        >>>     return x
        >>> model.set_initial_conditions(init)
        """
        self.initial_conditions_func = init_func
        self._rebuild()

    def initial_conditions(self):
        """
        Decorator for setting initial conditions function.
        Initial conditions function should have signature: func(x, params) -> x
        where x is a dict mapping state names to arrays of shape (nb_categories,)
        and params is a dict of parameter values. The function returns modified x.
        Returns
        -------
        decorator : callable
            Decorator function that registers the initial conditions
        Examples
        --------
        >>> @model.initial_conditions()
        >>> def init(x, params):
        >>>     return x['infectious']**10

        """
        def decorator(init_func: Callable) -> Callable:
            self.initial_conditions_func = init_func
            self._rebuild()
            return init_func
        return decorator


if __name__ == "__main__":
    # Create a simple SLIR model
    model = EpiModel(states=['latent', 'infectious', 'recovered'], T=90)

    # Add fixed parameters
    model.add_param('progress_prob', 0.2, param_type='fixed')
    model.add_param('recovery_prob', 0.3, param_type='fixed')
    model.add_param('transmission_prob', 0.5, param_type='infer')

    # Add transitions
    model.add_transition('latent', 'infectious', 'progress_prob')
    model.add_transition('infectious', 'recovered', 'recovery_prob')

    # Add generative process
    model.add_generative_process('infectious', 'latent', 'transmission_prob')

    @model.initial_conditions()
    def init(x, params):
        return jnp.mean(x['infectious'])**10

    # Add observables
    print("\nTesting observables:")
    for w in range(10):
        model.add_observable('new_latent', jnp.arange(w*7+1,(w+1)*7+1)) #weekly


    # Inferred params for testing
    infer_params = {'transmission_prob': 0.4}

    #try model cgf
    print("Testing CGF:")
    mean = model.mean(infer_params)
    cov = model.cov(infer_params)

    print("Mean vector",mean)
    print("Covariance matrix",cov)

    # Speed test
    #===============================
    print("\nSpeed test (10 runs):")
    import time

    # Test mean calculation
    start = time.time()
    for _ in range(10):
        _ = model.mean(infer_params)
    mean_time = (time.time() - start) / 10
    print(f"Mean: {mean_time*1000:.2f} ms")

    # Test covariance calculation
    start = time.time()
    for _ in range(10):
        _ = model.cov(infer_params)
    cov_time = (time.time() - start) / 10
    print(f"Covariance: {cov_time*1000:.2f} ms")

    # Test likelihood
    data = mean.copy()
    ll = model.loglikelihood(infer_params,data)
    grad_ll = model.grad_loglikelihood(infer_params,data)

    print("log-likelihood",ll)
    print("Gradient log-likelihood",grad_ll)

    # Test log-likelhood speed
    start = time.time()
    for _ in range(10):
        _ = model.loglikelihood(infer_params,data)
    ll_time = (time.time() - start) / 10
    print(f"Log-likelihood: {ll_time*1000:.2f} ms")

    # Test covariance calculation
    start = time.time()
    for _ in range(10):
        _ = model.grad_loglikelihood(infer_params,data)
    grad_ll_time = (time.time() - start) / 10
    print(f"Gradient log-loglikelihood: {grad_ll_time*1000:.2f} ms")


