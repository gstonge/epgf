<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/epgf_logo_dark_background.svg">
    <img alt="ePGF" src="./assets/epgf_logo.svg" width="300">
  </picture>
</h1>

**[Paper](https://arxiv.org/abs/2610.17138)** | **[Tutorials](./tutorials)**

**ePGF** is a Python package for epidemic modeling and Bayesian inference based on probability generating functions (PGFs). It computes the exact mean and covariance of epidemic time series under a branching process, without simulations, and uses them for fast inference and short-term forecasts. It is built on [JAX](https://github.com/jax-ml/jax).

## Installation

We recommend using a virtual environment.

```bash
pip install git+https://github.com/gstonge/epgf.git
```

## Quick Start

```python
import jax.numpy as jnp
import epgf

# Define a simple SIR model
model = epgf.EpiModel(states=['infectious', 'recovered'], num_categories=1)
model.add_param('transmission_prob', 0.03)
model.add_param('recovery_prob', 0.3)
model.add_param('contact_matrix', jnp.array([[15.]]))  # contacts per day
model.add_param('initial_cluster_size', 10.)

model.add_contagion('infectious', 'infectious', 'transmission_prob', 'contact_matrix')
model.add_transition('infectious', 'recovered', 'recovery_prob')
model.set_initial_condition('initial_cluster_size', ['infectious'])

# Observe daily new infections for two weeks
for t in range(1, 15):
    model.add_observable('new_infectious', [t])

# Median and 90% prediction interval
quantiles = epgf.Predict(model, surrogate='lognormal').quantile(q=[0.05, 0.5, 0.95])
```

## Tutorials

- [Tutorial 1](./tutorials/01_model_definition.ipynb): Defining epidemic models
- [Tutorial 2](./tutorials/02_predictions.ipynb): Predictions
- [Tutorial 3](./tutorials/03_inference.ipynb): Inference
- [Tutorial 4](./tutorials/04_time-varying_parameters.ipynb): Time-varying parameters
- [Tutorial 5](./tutorials/05_virtual_parameters.ipynb): Virtual parameters
- [Tutorial 6](./tutorials/06_age_structure.ipynb): Age structure
- [Tutorial 7](./tutorials/07_mobility.ipynb): Mobility between populations
- [Tutorial 8](./tutorials/08_advanced_modeling.ipynb): Advanced modeling using the decorator API
- [Tutorial 9](./tutorials/09_mathematics.ipynb): The mathematics of ePGF

## Experimental features

- **Mobility** (`EpiModel.mobility()`, `EpiModel.add_mobility()` and the `imp_<state>` variables): the mobility API may change in future versions.

## Citation

If you use ePGF in your work, please cite [our paper](https://arxiv.org/abs/2610.17138):

```bibtex
@misc{boudreau2026probability,
  title={Probability generating functions for epidemiological time series},
  author={Mariah C. Boudreau and Guillaume St-Onge},
  year={2026},
  eprint={2610.17138},
  archivePrefix={arXiv},
  primaryClass={q-bio.PE},
  url={https://arxiv.org/abs/2610.17138}
}
```

## License

This project is licensed under the GPL-3.0 License. See the [LICENSE](./LICENSE) file for more details.

## Contact

For questions or issues, please open an [issue on GitHub](https://github.com/gstonge/epgf/issues).
