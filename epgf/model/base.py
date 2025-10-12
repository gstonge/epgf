import jax
import jax.numpy as jnp
from typing import Dict, Any, Callable, Set, Optional, TypeAlias

# Type aliases for clarity
ParamName: TypeAlias = str


class Model:
    """
    A model class for managing fixed, inferred, and virtual parameters.

    Fixed parameters are constant throughout inference.
    Inferred parameters are those to be estimated.
    Virtual parameters are computed from fixed and inferred parameters.

    Attributes
    ----------
    fixed_params : Dict[ParamName, Any]
        Dictionary of fixed parameter values
    infer_params_defaults : Dict[ParamName, Any]
        Dictionary of default values for inferred parameters
    time_varying : Set[ParamName]
        Set of parameter names that vary over time (have temporal dimension)
    """

    def __init__(self):
        """
        Initialize the Model.
        """
        self.fixed_params = {}
        self.infer_params_defaults = {}
        self._virtual_param_funcs = {}
        self.time_varying = set()
        self.param_names = set()
        self._log_transformed_params = {}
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
        param_type : str, {'fixed', 'infer'}
            Whether this is a fixed parameter or an inferred parameter.
            - 'fixed': Parameter value is constant
            - 'infer': Parameter will be inferred (value used as default)
        time_varying : bool, default=False
            Whether this parameter varies over time (first dimension is time)
        transform : str, optional, {'log'}
            Transformation to apply. If 'log', the parameter will be stored in log-space
            for inference (e.g., HMC), but automatically exponentiated when used in the model.
        Raises
        ------
        ValueError
            If param_type is not 'fixed' or 'infer'
            If transform is not None or 'log'
            If name already exists in param_names
            If transform='log' and value contains non-positive values
        Examples
        --------
        >>> model.add_param('R0', 1.5, param_type='fixed')
        >>> model.add_param('k', 0.1, param_type='infer')
        >>> model.add_param('beta', 0.5, param_type='infer', transform='log')
        >>> model.add_param('contact_rates', jnp.array([1.0, 1.2, 1.5]), param_type='fixed', time_varying=True)
        """
        # Check if name already exists
        if name in self.param_names:
            raise ValueError(f"Parameter name '{name}' already exists in model")

        # Validate transform
        if transform is not None and transform != 'log':
            raise ValueError(f"transform must be None or 'log', got '{transform}'")

        # Handle log-transformed inferred parameters
        if param_type == 'infer' and transform == 'log':
            # Validate positive values
            value_array = jnp.asarray(value)
            if jnp.any(value_array <= 0):
                raise ValueError(f"Cannot apply log transform to non-positive value for parameter '{name}'")

            # Store log-transformed version in infer_params_defaults
            log_name = f'log_{name}'
            if log_name in self.param_names:
                raise ValueError(f"Cannot create log-transformed parameter '{log_name}' "
                               f"because this name already exists")

            log_value = jnp.log(value)
            self.infer_params_defaults[log_name] = log_value
            self._log_transformed_params[log_name] = name

            # Add native name to param_names (this is what users see)
            self.param_names.add(name)

            # Auto-create virtual param for inverse transform
            _log_name = log_name
            def inverse_transform(params):
                return jnp.exp(params[_log_name])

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
            # Regular inferred parameter (no transform)
            self.infer_params_defaults[name] = value
            self.param_names.add(name)
            if time_varying:
                self.time_varying.add(name)

        else:
            raise ValueError(f"param_type must be 'fixed' or 'infer', got '{param_type}'")

        self._rebuild()

    def virtual_param(self, time_varying: bool = False):
        """
        Decorator for defining virtual parameters computed from fixed and inferred params.

        Virtual parameters are functions of both fixed and inferred parameters.
        They are computed on-the-fly during inference/simulation.

        Virtual parameters are resolved in the order they are defined. Each virtual
        parameter can access all previously defined parameters (fixed, inferred, and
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

        The returned function takes inferred parameters as input and returns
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

        def resolve_virtual_params(infer_params: Dict[ParamName, Any]) -> Dict[ParamName, Any]:
            """
            Resolve all virtual parameters given inferred parameter values.

            Parameters
            ----------
            infer_params : Dict[ParamName, Any]
                Dictionary of inferred parameter values

            Returns
            -------
            resolved : Dict[ParamName, Any]
                Dictionary containing all computed virtual parameters
            """
            params = fixed_params | infer_params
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
            Set of all parameter names (fixed, inferred, and virtual)
        """
        return self.param_names.copy()

    def get_infer_params_defaults(self) -> Dict[ParamName, Any]:
        """
        Get a copy of the default inferred parameter values.

        Returns
        -------
        defaults : Dict[ParamName, Any]
            Dictionary of default values for inferred parameters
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

        lines.append(f"\nInferred Parameters ({len(self.infer_params_defaults)}):")
        for name, value in self.infer_params_defaults.items():
            tv_marker = " [TIME-VARYING]" if name in self.time_varying else ""
            # Check if this is a log-transformed parameter
            if name in self._log_transformed_params:
                native_name = self._log_transformed_params[name]
                lines.append(f"  {name}: {value} (default) [transform: log → {native_name}]{tv_marker}")
            else:
                lines.append(f"  {name}: {value} (default){tv_marker}")

        # Separate auto-generated virtual params from user-defined ones
        auto_virtual = set(self._log_transformed_params.values())
        user_virtual = set(self._virtual_param_funcs.keys()) - auto_virtual

        if auto_virtual:
            lines.append(f"\nAuto-Generated Virtual Parameters ({len(auto_virtual)}):")
            for name in sorted(auto_virtual):
                tv_marker = " [TIME-VARYING]" if name in self.time_varying else ""
                # Find the log param that generates this
                log_name = [k for k, v in self._log_transformed_params.items() if v == name][0]
                lines.append(f"  {name} (from exp({log_name})){tv_marker}")

        if user_virtual:
            lines.append(f"\nUser-Defined Virtual Parameters ({len(user_virtual)}):")
            for name in sorted(user_virtual):
                tv_marker = " [TIME-VARYING]" if name in self.time_varying else ""
                lines.append(f"  {name}{tv_marker}")

        return "\n".join(lines)


# Example usage
if __name__ == "__main__":
    # Create model and add parameters
    model = Model()
    model.add_param('R_baseline', 1.2, param_type='infer')
    model.add_param('seasonality_amplitude', 0.3, param_type='fixed')
    model.add_param('transmission_prob', 0.5, param_type='infer', transform='log')


    # Define virtual parameters
    @model.virtual_param(time_varying=True)
    def reproduction_number(params):
        # Example: time-varying reproduction number due to seasonality
        nb_steps = 10
        return params['R_baseline'] * (1 + jnp.linspace(0,1,nb_steps)*params['seasonality_amplitude'])


    # Get compiled functions
    virtual_params_resolver = model.virtual_params_resolver
    time_slicer = model.time_slicer

    # Use them
    infer_params = {'R_baseline': 1., 'log_transmission_prob': jnp.log(0.4)}
    virtual_params = virtual_params_resolver(infer_params)
    all_params = model.get_fixed_params() | infer_params | virtual_params
    params_at_t5 = time_slicer(all_params, 5)

    print(model.summary())
    print("\nInput for inferred parameters:")
    print(infer_params)
    print("\nResolved virtual parameters:")
    print(virtual_params)
    print("\nAll parameters at t=5:")
    print(params_at_t5)
