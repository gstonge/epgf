import jax
import jax.numpy as jnp
from typing import Dict, Any, Callable, Set, Optional, TypeAlias

# Type aliases for clarity
ParamName: TypeAlias = str

# Supported transforms: maps transform name to (forward_fn, inverse_fn, validator, inverse_label)
_TRANSFORMS = {
    'log': {
        'forward': jnp.log,
        'inverse': jnp.exp,
        'validate': lambda v: jnp.any(v <= 0),
        'validate_msg': "Cannot apply log transform to non-positive value",
        'inverse_label': 'exp',
    },
    'logit': {
        'forward': lambda v: jnp.log(v / (1 - v)),
        'inverse': jax.nn.sigmoid,
        'validate': lambda v: jnp.any((v <= 0) | (v >= 1)),
        'validate_msg': "Cannot apply logit transform to value outside (0, 1)",
        'inverse_label': 'sigmoid',
    },
}


class Model:
    """
    A model class for managing fixed, inferable, and virtual parameters.

    Fixed parameters are constant throughout inference.
    Inferable parameters are those to be estimated.
    Virtual parameters are computed from fixed and inferable parameters.

    Attributes
    ----------
    fixed_params : Dict[ParamName, Any]
        Dictionary of fixed parameter values
    infer_params_defaults : Dict[ParamName, Any]
        Dictionary of default values for inferable parameters
    runtime_params : Dict[ParamName, Any]
        Dictionary of runtime parameter values (overridable per call,
        not subject to inference)
    time_varying : Set[ParamName]
        Set of parameter names that vary over time (have temporal dimension)
    """

    def __init__(self):
        """
        Initialize the Model.
        """
        self.fixed_params = {}
        self.infer_params_defaults = {}
        self.runtime_params = {}
        self._virtual_param_funcs = {}
        self.time_varying = set()
        self.param_names = set()
        self._transformed_params = {}
        self.virtual_params_resolver = self._get_virtual_params_resolver()
        self.time_slicer = self._get_time_slicer()

    def add_param(self, name: ParamName, value: Any, param_type: str = 'fixed', time_varying: bool = False, transform: Optional[str] = None):
        """
        Add a parameter to the model by name.

        Parameters
        ----------
        name : str
            Name of the parameter
        value : Any
            Default/fixed value of the parameter. If time_varying=True, value should be an array
            where the first dimension represents time.
        param_type : str, {'fixed', 'infer', 'runtime'}
            Whether this is a fixed, inferable, or runtime parameter.
            - 'fixed': Parameter value is constant, baked into XLA at compile time
            - 'infer': Parameter is inferable (value used as default)
            - 'runtime': Parameter is a user-overridable runtime knob, threaded as
              a JIT argument; default value is used unless explicitly overridden
              at call time. Not subject to inference.
        time_varying : bool, default=False
            Whether this parameter varies over time (first dimension is time)
        transform : str, optional, {'log', 'logit'}
            Transformation to apply for inference in unconstrained space.
            - 'log': for positive parameters; stores log(value), recovers via exp
            - 'logit': for probability parameters in (0,1); stores logit(value), recovers via sigmoid

        Raises
        ------
        ValueError
            If param_type is not 'fixed' or 'infer'
            If transform is not None, 'log', or 'logit'
            If name already exists in param_names
            If transform='log' and value contains non-positive values
            If transform='logit' and value is not in (0, 1)

        Examples
        --------
        >>> model.add_param('R0', 1.5, param_type='fixed')
        >>> model.add_param('k', 0.1, param_type='infer')
        >>> model.add_param('beta', 0.5, param_type='infer', transform='log')
        >>> model.add_param('p', 0.3, param_type='infer', transform='logit')
        >>> model.add_param('contact_rates', jnp.array([1.0, 1.2, 1.5]), param_type='fixed', time_varying=True)
        """
        # Check if name already exists
        if name in self.param_names:
            raise ValueError(f"Parameter name '{name}' already exists in model")

        # Validate transform
        if transform is not None and transform not in _TRANSFORMS:
            raise ValueError(f"transform must be None or one of {list(_TRANSFORMS.keys())}, got '{transform}'")

        # Handle transformed inferable parameters
        if param_type == 'infer' and transform is not None:
            spec = _TRANSFORMS[transform]

            # Validate values
            value_array = jnp.asarray(value)
            if spec['validate'](value_array):
                raise ValueError(f"{spec['validate_msg']} for parameter '{name}'")

            # Store transformed version in infer_params_defaults
            transformed_name = f'{transform}_{name}'
            if transformed_name in self.param_names:
                raise ValueError(f"Cannot create transformed parameter '{transformed_name}' "
                               f"because this name already exists")

            transformed_value = spec['forward'](value)
            self.infer_params_defaults[transformed_name] = transformed_value
            self._transformed_params[transformed_name] = (name, transform)

            # Add original name to param_names (this is what users see)
            self.param_names.add(name)

            # Auto-create virtual param for inverse transform
            _transformed_name = transformed_name
            _inverse_fn = spec['inverse']
            def inverse_transform(params, _tn=_transformed_name, _inv=_inverse_fn):
                return _inv(params[_tn])

            self._virtual_param_funcs[name] = inverse_transform

            if time_varying:
                self.time_varying.add(name)

        elif param_type == 'fixed':
            if transform is not None:
                raise ValueError("transform can only be used with param_type='infer'")
            self.fixed_params[name] = value
            self.param_names.add(name)
            if time_varying:
                self.time_varying.add(name)

        elif param_type == 'infer':
            # Regular inferable parameter (no transform)
            self.infer_params_defaults[name] = value
            self.param_names.add(name)
            if time_varying:
                self.time_varying.add(name)

        elif param_type == 'runtime':
            if transform is not None:
                raise ValueError("transform can only be used with param_type='infer'")
            self.runtime_params[name] = value
            self.param_names.add(name)
            if time_varying:
                self.time_varying.add(name)

        else:
            raise ValueError(f"param_type must be 'fixed', 'infer', or 'runtime', got '{param_type}'")

        self._rebuild()

    def virtual_param(self, time_varying: bool = False):
        """
        Decorator for defining virtual parameters computed from fixed and inferable params.

        Virtual parameters are functions of both fixed and inferable parameters.
        They are computed on-the-fly during inference/simulation.

        Virtual parameters are resolved in the order they are defined. Each virtual
        parameter can access all previously defined parameters (fixed, inferable, and
        previously resolved virtual parameters). Users must ensure virtual parameters
        are defined in logical order with all dependencies defined first.

        Parameters
        ----------
        time_varying : bool, default=False
            Whether this parameter varies over time (has a temporal dimension).
            If True, the parameter is expected to return an array where the first
            dimension represents time.

        Returns
        -------
        decorator : callable
            Decorator function that registers the virtual parameter

        Examples
        --------
        >>> model.add_param('R_baseline', 1.2, param_type='infer')
        >>> model.add_param('seasonality_amplitude', 0.3, param_type='fixed')


        >>> @model.virtual_param(time_varying=True)
        >>> def reproduction_number(params):
        >>>     nb_steps = 10
        >>>     return params['R_baseline'] * (1 + jnp.linspace(0,1,nb_steps)*params['seasonality_amplitude'])
        >>>
        """
        def decorator(param_func: Callable[[Dict], Any]) -> Callable:
            name = param_func.__name__

            # Check if name already exists
            if name in self.param_names:
                raise ValueError(f"Parameter name '{name}' already exists in model")

            self._virtual_param_funcs[name] = param_func
            self.param_names.add(name)
            if time_varying:
                self.time_varying.add(name)
            self._rebuild()
            return param_func
        return decorator

    def _get_virtual_params_resolver(self) -> Callable[[Dict[ParamName, Any]], Dict[ParamName, Any]]:
        """
        Get a JIT-compiled function that resolves all virtual parameters.

        The returned function takes inferable parameters as input and returns
        a dictionary containing all computed virtual parameters.

        Returns
        -------
        resolve : callable
            JIT-compiled function with signature:
            resolve(infer_params: dict) -> dict

        Notes
        -----
        This function captures the current state of fixed_params and
        _virtual_param_funcs at the time of calling. Any subsequent changes
        to the model will not affect already-created resolvers.

        The returned function is JIT-compiled, so the first call will
        involve compilation overhead, but subsequent calls will be fast.
        """
        # Capture current state
        fixed_params = self.fixed_params.copy()
        virtual_funcs = self._virtual_param_funcs.copy()
        runtime_defaults = self.runtime_params.copy()

        def resolve_virtual_params(infer_params: Dict[ParamName, Any],
                                   runtime_params: Dict[ParamName, Any] = runtime_defaults) -> Dict[ParamName, Any]:
            """
            Resolve all virtual parameters given inferable parameter values.

            Parameters
            ----------
            infer_params : Dict[ParamName, Any]
                Dictionary of inferable parameter values
            runtime_params : Dict[ParamName, Any], optional
                Dictionary of runtime parameter values. Defaults to a snapshot
                of ``self.runtime_params`` taken at resolver build time.

            Returns
            -------
            resolved : Dict[ParamName, Any]
                Dictionary containing all computed virtual parameters
            """
            params = fixed_params | infer_params | runtime_params
            resolved = {}
            for name, func in virtual_funcs.items():
                resolved[name] = func(params)
                params[name] = resolved[name]
            return resolved

        return resolve_virtual_params

    def _get_time_slicer(self) -> Callable[[Dict[ParamName, Any], int], Dict[ParamName, Any]]:
        """
        Get a JIT-compiled function that extracts parameters at a specific time index.

        For time-varying parameters, this extracts the value at index t_idx.
        For non-time-varying parameters, this returns the value unchanged.

        Returns
        -------
        time_slice : callable
            JIT-compiled function with signature:
            time_slice(params: dict, t_idx: int) -> dict

        Notes
        -----
        This is useful for simulation/forecasting where you need to step through
        time and extract the relevant parameter values at each timestep.

        Examples
        --------
        >>> virtual_params_resolver = model.virtual_params_resolver
        >>> time_slicer = model.time_slicer
        >>> infer_params = {'k': 0.5}
        >>> virtual_params = virtual_params_resolver(infer_params)
        >>> params_at_t0 = time_slicer(virtual_params, 0)
        >>> params_at_t1 = time_slicer(virtual_params, 1)
        """
        # Capture current state
        time_varying = self.time_varying.copy()

        def time_slice(params: Dict[ParamName, Any], t_idx: int) -> Dict[ParamName, Any]:
            """
            Extract parameter values at a specific time index.

            Parameters
            ----------
            params : Dict[ParamName, Any]
                Dictionary of all parameters (from resolver output)
            t_idx : int
                Time index to extract

            Returns
            -------
            sliced_params : Dict[ParamName, Any]
                Dictionary with time-varying params sliced at t_idx,
                non-time-varying params unchanged
            """
            # If no time-varying params, just return the original dict
            if not time_varying:
                return params
            out = {}
            for name in params:
                if name in time_varying:
                    out[name] = params[name][t_idx]
                else:
                    out[name] = params[name]
            return out

        return time_slice

    def _rebuild(self) -> None:
        """
        Rebuild all compiled functions after model changes.
        """
        self.virtual_params_resolver = self._get_virtual_params_resolver()
        self.time_slicer = self._get_time_slicer()

    def get_param_names(self) -> Set[ParamName]:
        """
        Get a copy of all parameter names.

        Returns
        -------
        param_names : Set[ParamName]
            Set of all parameter names (fixed, inferable, and virtual)
        """
        return self.param_names.copy()

    def get_infer_params_defaults(self) -> Dict[ParamName, Any]:
        """
        Get a copy of the default inferable parameter values.

        Returns
        -------
        defaults : Dict[ParamName, Any]
            Dictionary of default values for inferable parameters
        """
        return self.infer_params_defaults.copy()

    def get_fixed_params(self) -> Dict[ParamName, Any]:
        """
        Get a copy of the fixed parameter values.

        Returns
        -------
        defaults : Dict[ParamName, Any]
            Dictionary of the fixed parameter values
        """
        return self.fixed_params.copy()

    def get_runtime_params(self) -> Dict[ParamName, Any]:
        """
        Get a copy of the runtime parameter values.

        Returns
        -------
        defaults : Dict[ParamName, Any]
            Dictionary of the runtime parameter values
        """
        return self.runtime_params.copy()

    def untransform(self, samples: Dict[ParamName, Any]) -> Dict[ParamName, Any]:
        """
        Convert inferable parameters from unconstrained space to original space.

        For each transformed parameter (e.g., log_beta, logit_p), applies the
        inverse transform (exp, sigmoid) and replaces the key with the original
        name. Untransformed parameters pass through unchanged.

        Parameters
        ----------
        samples : Dict[ParamName, Any]
            Dictionary of parameter values in unconstrained space, as returned
            by sampling or optimization (e.g., hmc_sampling, map_estimate).
            Values can be scalars, 1D arrays (num_samples,), or higher-dimensional.

        Returns
        -------
        original_samples : Dict[ParamName, Any]
            Dictionary with transformed keys replaced by original names and
            inverse transforms applied. Untransformed keys are unchanged.

        Examples
        --------
        >>> model.add_param('beta', 0.5, param_type='infer', transform='log')
        >>> model.add_param('p', 0.3, param_type='infer', transform='logit')
        >>> model.add_param('R0', 1.2, param_type='infer')
        >>> samples = {'log_beta': jnp.array([-0.7, -0.5]), 'logit_p': jnp.array([-0.8, -0.5]), 'R0': jnp.array([1.1, 1.3])}
        >>> result = model.untransform(samples)
        >>> # result = {'beta': exp([-0.7, -0.5]), 'p': sigmoid([-0.8, -0.5]), 'R0': [1.1, 1.3]}
        """
        out = {}
        for key, value in samples.items():
            if key in self._transformed_params:
                original_name, transform_type = self._transformed_params[key]
                inverse_fn = _TRANSFORMS[transform_type]['inverse']
                out[original_name] = inverse_fn(value)
            else:
                out[key] = value
        return out

    def resolve_virtual_params(self, samples: Dict[ParamName, Any],
                               runtime_params: Optional[Dict[ParamName, Any]] = None) -> Dict[ParamName, Any]:
        """
        Resolve all virtual parameter values from a samples dict.

        Returns auto-virtuals (the inverse-transform of every transformed
        inferable parameter — same values produced by ``untransform``) plus
        any user-defined virtuals registered via ``@model.virtual_param()``.

        Handles batched samples (a leading sample axis on each leaf, as
        produced by ``hmc_sampling``) by auto-detecting which leaves carry
        an extra leading dim relative to ``infer_params_defaults`` and
        ``jax.vmap``-ing the resolver over that axis. This makes virtuals
        that use non-broadcast-friendly ops (e.g. ``jnp.concatenate``) work
        out of the box on samples.

        Parameters
        ----------
        samples : Dict[ParamName, Any]
            Dictionary of inferable parameter values, in unconstrained
            (transformed) space, as returned by sampling or optimization.
            Each value may be a single sample (matching the per-sample
            shape in ``infer_params_defaults``) or a batch with one extra
            leading axis of shape ``(num_samples,)``.

        Returns
        -------
        virtual : Dict[ParamName, Any]
            Dictionary of virtual parameter values keyed by their original
            (untransformed) names. Includes both auto-virtuals from
            parameter transforms and user-defined virtual parameters.

        Examples
        --------
        >>> model.add_param('beta', 0.5, param_type='infer', transform='log')
        >>> model.add_param('gamma', 0.1, param_type='fixed')
        >>> @model.virtual_param()
        ... def R0(params):
        ...     return params['beta'] / params['gamma']
        >>> samples = {'log_beta': jnp.array([-0.7, -0.5])}
        >>> virtuals = model.resolve_virtual_params(samples)
        >>> # virtuals = {'beta': exp([-0.7, -0.5]), 'R0': beta / 0.1}
        """
        # Identify which leaves are batched (one extra leading dim vs the default).
        defaults = self.infer_params_defaults
        in_axes = {}
        n_batched = 0
        for key, value in samples.items():
            if key not in defaults:
                in_axes[key] = None
                continue
            expected_ndim = jnp.asarray(defaults[key]).ndim
            actual_ndim = jnp.asarray(value).ndim
            if actual_ndim == expected_ndim + 1:
                in_axes[key] = 0
                n_batched += 1
            else:
                in_axes[key] = None

        if runtime_params is None:
            runtime_params = self.runtime_params

        if n_batched == 0:
            return self.virtual_params_resolver(samples, runtime_params)
        return jax.vmap(self.virtual_params_resolver, in_axes=(in_axes, None))(samples, runtime_params)

    def summary(self) -> str:
        """
        Get a summary of the model's parameters.

        Returns
        -------
        summary : str
            Human-readable summary of all parameters
        """
        lines = ["Model Parameter Summary", "=" * 40]

        lines.append(f"\nFixed Parameters ({len(self.fixed_params)}):")
        for name, value in self.fixed_params.items():
            tv_marker = " [TIME-VARYING]" if name in self.time_varying else ""
            lines.append(f"  {name}: {value}{tv_marker}")

        lines.append(f"\nInferable Parameters ({len(self.infer_params_defaults)}):")
        for name, value in self.infer_params_defaults.items():
            tv_marker = " [TIME-VARYING]" if name in self.time_varying else ""
            if name in self._transformed_params:
                original_name, transform_type = self._transformed_params[name]
                lines.append(f"  {name}: {value} (default) [transform: {transform_type} \u2192 {original_name}]{tv_marker}")
            else:
                lines.append(f"  {name}: {value} (default){tv_marker}")

        lines.append(f"\nRuntime Parameters ({len(self.runtime_params)}):")
        for name, value in self.runtime_params.items():
            tv_marker = " [TIME-VARYING]" if name in self.time_varying else ""
            lines.append(f"  {name}: {value} (default){tv_marker}")

        # Separate auto-generated virtual params from user-defined ones
        auto_virtual = {original for original, _ in self._transformed_params.values()}
        user_virtual = set(self._virtual_param_funcs.keys()) - auto_virtual

        if auto_virtual:
            lines.append(f"\nAuto-Generated Virtual Parameters ({len(auto_virtual)}):")
            for name in sorted(auto_virtual):
                tv_marker = " [TIME-VARYING]" if name in self.time_varying else ""
                # Find the transformed param that generates this
                transformed_name, transform_type = next(
                    (k, t) for k, (n, t) in self._transformed_params.items() if n == name
                )
                inverse_label = _TRANSFORMS[transform_type]['inverse_label']
                lines.append(f"  {name} (from {inverse_label}({transformed_name})){tv_marker}")

        if user_virtual:
            lines.append(f"\nUser-Defined Virtual Parameters ({len(user_virtual)}):")
            for name in sorted(user_virtual):
                tv_marker = " [TIME-VARYING]" if name in self.time_varying else ""
                lines.append(f"  {name}{tv_marker}")

        return "\n".join(lines)
