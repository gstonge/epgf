# TODO

## High priority

## Checks to add

- [ ] add checks for contact matrix / mobility matrix to make sure it fits categories
- [ ] add checks for time-varying parameters , making sure it is consistent with observables and vice-versa

## Future features

- [x] Create a simpler API for users to generate initial conditions, ideas:
    - one parameter for category distribution (weigh proportion to each category) as a list/array
    - one parameter for dictionary of states and relative proportion, e.g., {'I':0.5, 'L':0.5}
    - one parameter for mean total number to distribute
- [ ] Allow users to create a bunch of fixed parameters all at once
    - when creating model
    - helper method
- [ ] Other inference methods
    - Standard random walk MCMC (with adaptive steps?)
    - VI?
- [x] Conditional distribution parameters for surrogate models
    - For multivariate normal
    - For multivariate lognormal, transform data to logspace & apply MVN conditioning to get new
      parametrization
- [x] Gaussian process prior
- [x] Hierarchical Bayes. Prior parameters (e.g., scale / shape) could also be ParamName; in this case, they are
  inferred and must be defined as a model parameter; a prior (hyperprior) should be defined for the
  parameter
- [x] Generalize Gaussian Process to vector parameters (not just time) to simplify definitions
- [ ] More flexible observable definition API, to include contributions from multiple states
- [ ] Non-stationary Gaussian Process: magnitude/length scale allowed to vary in time

## Future improvements

- [ ] Advanced modeling tutorial: cover the mobility and observables decorators
- [ ] Time-varying parameters tutorial: add weekly changes in transmission (one value per week,
  expanded to days with a virtual parameter)
- [ ] Time-varying parameters tutorial: add inference on the residual

- [ ] The model summary
    - output for array parameters should be improved
    - observables should be included in the model summary
    - Model summary should be outputed when just returning the object (overload __repr__)

- [ ] LogLikelihood API: to align with other packages, the data should be passed at creation
    - The LogPosterior API should be adapted accordingly

- [X] Prior module: priors renamed to LogDensity? These are generic PDF. Now prior module
  deprecated.
