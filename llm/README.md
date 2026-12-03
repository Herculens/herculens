# Herculens: notes for agents and contributors

Herculens is a JAX library for strong gravitational lens modelling: forward models of
lensed images (mass, light, point sources, instrument), and their inference by
gradient-based optimisation and sampling. Installation and scientific scope are in the
top-level [README](../README.md); contributors and lenstronomy credits are in [AUTHORS](../AUTHORS.md).

Files in this directory:
- [contributing.md](contributing.md): rules for writing code, tests and documentation.

## Package map
| Subpackage | Content |
|---|---|
| `Coordinates` | `PixelGrid`: pixel ↔ angular coordinate transforms |
| `Instrument` | `PSF`, `Noise` |
| `MassModel` | `MassModel` (single plane), `MPMassModel` (multi-plane); profiles in `Profiles/` |
| `LightModel` | `LightModel`, `MPLightModel`; profiles in `Profiles/` |
| `PointSourceModel` | `PointSourceModel`, `MPPointSourceModel`; lens equation solving uses `helens` (optional) |
| `LensImage` | `LensImage`, `MPLensImage`: assembles the above into a model image; `Numerics/` handles supersampling and convolution |
| `Inference` | `Loss`; `ProbModel/` (numpyro), `Optimization/` (optax, jaxopt), `Sampling/`; `legacy/` is deprecated |
| `RegulModel` | Regularisation terms (sparsity, positivity) |
| `GenericModel` | `CorrelatedField` (requires `nifty`) |
| `Analysis` | `Plotter` (matplotlib) |
| `Standard` | Export to the COOLEST standard |
| `Util` | Helpers: parameter conversions, plotting, kernels, GRFs, I/O for GLEE/MOLET, etc. |

Optional dependencies are imported lazily in [`herculens/__init__.py`](../herculens/__init__.py):
a missing package only fails when the corresponding class is used.

Example notebooks live in the separate [`herculens_workspace`](https://github.com/Herculens/herculens_workspace) repository.
