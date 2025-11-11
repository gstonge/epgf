# TODO

## High priority

## Checks to add

- [ ] add checks for contact matrix / mobility matrix to make sure it fits categories
- [ ] add checks for time-varying parameters , making sure it is consistent with observables and vice-versa

## Future features

- [ ] Create a simpler API for users to generate initial conditions, ideas:
    - one parameter for category distribution (weigh proportion to each category) as a list/array
    - one parameter for dictionary of states and relative proportion, e.g., {'I':0.5, 'L':0.5}
    - one parameter for mean total number to distribute
- [ ] Allow users to create a bunch of fixed parameters all at once
    - when creating model
    - helper method
- [ ] Other inference methods
    - Standard random walk MCMC (with adaptive steps?)
    - VI?
- [ ] Conditional distribution parameters for surrogate models
    - For multivariate normal
    - For multivariate lognormal, transform data to logspace & apply MVN conditioning to get new
      parametrization

## Future improvements

- [ ] The model summary
    - output for array parameters should be improved
    - observables should be included in the model summary
    - Model summary should be outputed when just returning the object (overload __repr__)

- [ ] LogLikelihood API: to align with other packages, the data should be passed at creation
    - The LogPosterior API should be adapted accordingly
