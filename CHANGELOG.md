# Changelog

## Unreleased

### New features

* `Plotter.model_summary`: option `show_reduced_chi2_arc_mask` to also indicate the reduced chi2 over the source arc mask.

### Fixes

* `PixelGrid.plt_extent` was shrunk by half a pixel instead of widened along inverted axes (e.g. RA increasing to the left).
* `PixelGrid.create_model_grid` placed the new grid off-center by one pixel when the x-axis is inverted or the grid is rotated. Pixelated source grids and plots of such data are shifted accordingly.
* `PixelGrid.pixel_coordinates` were scrambled for non-square grids. `Util.util.array2image(array, nx, ny)` now returns an array of shape `(ny, nx)` (previously `(nx, ny)`). Note that `LensImage` does not support non-square images yet.
* `Sersic.derivatives` (hence `LightModel.spatial_derivatives`) passed the profile parameters in the wrong order since 0.4.0, giving wrong derivatives (or a division by zero for `e1 = 0`).
* Pixelated light profile: interpolated derivatives (`derivative_type='interpol'`, the default) had the wrong sign along inverted axes and were incorrect for rotated grids.
* `MPLightModel.spatial_derivatives` raised a `TypeError` and did not skip planes without a light model. It now returns an array of shape (number of planes with light, 2, ...).
* Pixelated light profile: `num_amplitudes` returned the number of pixels along x instead of the total number of pixels.
* `Noise.C_D_model` ignored changes made after its first call (boost map, or noise map from `compute_noise_map_from_model`). It is no longer jitted itself: functions jitted by the user keep the noise settings they were compiled with.
* `Noise`: the variance boost map was applied twice after `compute_noise_map_from_model` and not at all in `C_D`. It is now applied exactly once in `C_D` and `C_D_model`; the computed noise map does not include it.
* `Noise.C_D_model`: a `background_rms` passed as argument was ignored if a value had been given to the constructor.
* `Noise`: the exposure map given by the user was modified in place, and JAX arrays or NumPy scalars raised a `TypeError`.
* `Noise.compute_noise_map_from_model` did not emit its warning when replacing an existing noise map.
* `PSF` of type 'PIXEL': a supersampled kernel given by the user was not normalized, so point source fluxes were multiplied by its sum with `supersampling_convolution=True`.
* `PSF` of type 'GAUSSIAN': the supersampled kernel was truncated at `truncation` arcsec instead of `truncation * fwhm` as for the native kernel (too small for `fwhm` > 1 arcsec, too large otherwise).
* `PSF.set_pixel_size` did not update the cached supersampled kernel and blurring matrix.
* `PSF` of type 'PIXEL': a scalar (or default) variance boost map had the wrong shape and was truncated to an integer.
* `PSF` of type 'NONE': `kernel_supersampling_factor` raised an `AttributeError`.
* `NIE`, `SIE` (default backend) and `SIS` returned NaN in single precision (JAX default) for round profiles (`e1 = e2 = 0`, always the case for `SIS`). The NIE deflection now uses a series expansion close to `q = 1`, and `SIS` uses its own analytical expressions.
* `NIE` (hence `SIE` and `SIS`) hessian was computed by finite differences: zero in single precision, ~1e-6 relative error in double precision. It is now computed by automatic differentiation. This affects `kappa`, `gamma` and `magnification` of models using these profiles. The `diff` argument of `NIEMajorAxis` is removed.
* `SIS.theta2rho` and `SIS.mass_3d` returned `None`, and `SIS.density` raised a `TypeError`.
* `PointMass.function` and `ShearGammaPsi.function` (lensing potential) failed under `jax.jit` and `jax.grad`.
* `PIEMD` and `DPIE` lost their `scale_flag` when passed as arguments to a jitted function.
* Gaussian mass profile: the default upper bound of `sigma_y` was 0.
* Pixelated potential with `derivative_type='interpol'`: deflection angles had the wrong sign along inverted axes and were incorrect for rotated grids, and the `f_xy` hessian component was off by a factor `1 / pixel_size**2`.
* `MassModel(['PIXELATED'])` (profile given as a string) raised a `ValueError`, and the `pixel_interpol` and `pixel_derivative_type` settings were ignored.
* `PixelatedPotentialDirac.function` failed on 2D coordinate arrays. Its `derivatives` (which raised an `AttributeError`) now raise `NotImplementedError`, so the 'PIXELATED_DIRAC' option of `SensitivityMapping` remains unavailable.
* `MassModel(None)` raised a `TypeError`; it now creates a model without profiles.
* `ZeroMassModel.magnification` returned 0 instead of 1.
* `MPMassModel.mp_profile_type_list` contained the profile list of a dummy model instead of `None` for planes without mass, when built from `MassModel` instances.

## 0.4.0 (2026-11-19)

### Compatibility

* Support for JAX 0.10.x, 0.11.x and 0.12.x (tested with JAX >= 0.7 and < 0.13): `jnp.clip` calls now use the `min`/`max` keywords instead of the removed `a_min`/`a_max` ([#95](https://github.com/Herculens/herculens/issues/95)).
* Require Python >= 3.11 (as required by JAX >= 0.7).
* Continuous integration now tests the oldest (Python 3.11, JAX 0.7.0) and newest (Python 3.12, latest allowed JAX) supported versions, plus a weekly check against the newest JAX release.
* Require `utax>=0.0.3` (which has the same `jnp.clip` fix).
* Optional `numpyro` dependency now requires `numpyro>=0.21.0` (needed for JAX >= 0.10).
* Remove the `objax` dependency (it was used only for image down-sampling in `Util.image_util.re_size`).
* `matplotlib` is now a required dependency (it was optional, but `import herculens` needs it), and `jax` is restricted to `<0.13`.
* `jax_cosmo` is no longer a required dependency; it is only needed to pass a `jax_cosmo` cosmology to `MPMassModel` (astropy cosmologies work without it).

### New features

* Time-delay computation for multi-plane lensing (`MPMassModel`).
* Multi-plane point source option, and multi-plane plotting.
* New `CONVERGENCE` mass profile.
* Point sources are now rendered on the supersampled grid.

### Fixes

* Adaptive pixelated grid with bilinear interpolation.
* `MPMassModel` failing when `jax_cosmo` is not installed.
* Small fixes in the plotting routines.
* Replace deprecated `scipy.ndimage.morphology` imports.

## 0.1.0 (2024-07-30)

* First release on PyPI.
