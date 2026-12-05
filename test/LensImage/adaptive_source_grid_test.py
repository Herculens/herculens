# Unit tests for the extent of the adaptive (pixelated) source grid, in particular
# the `source_grid_scale` and `source_grid_clip_sigma` options.

import pytest
import numpy as np
import numpy.testing as npt

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import herculens as hcl
from herculens.Util import util
from herculens.MassModel.mass_model_multiplane import MPMassModel
from herculens.LightModel.light_model_multiplane import MPLightModel
from herculens.LensImage.lens_image_multiplane import MPLensImage


NPIX = 40
PIX_SCL = 0.08
NPIX_SRC = 20
CLIP_SIGMA = 2.5
KWARGS_LENS = [{'theta_E': 1., 'e1': 0.1, 'e2': -0.05, 'center_x': 0.02, 'center_y': -0.03}]


# ---------------------------------------------------------------------------
# util.clipped_min_max
# ---------------------------------------------------------------------------

def _values_with_outlier(outlier):
    return jnp.concatenate([jnp.linspace(-1., 1., 201), jnp.atleast_1d(outlier)])


def test_clipped_min_max_default():
    values = np.random.default_rng(0).normal(size=1000)
    npt.assert_allclose(util.clipped_min_max(values), (values.min(), values.max()), rtol=1e-14)


def test_clipped_min_max_outlier():
    values = _values_with_outlier(30.)
    v_min, v_max = util.clipped_min_max(values, clip_sigma=3.)
    # the lower bound is not affected, the upper bound is not set by the outlier anymore
    npt.assert_allclose(v_min, -1., rtol=1e-14)
    npt.assert_allclose(v_max, np.mean(values) + 3. * np.std(values), rtol=1e-12)
    assert v_max < 10.


def test_clipped_min_max_uniform_values_not_affected():
    values = np.linspace(-2., 5., 500)
    npt.assert_allclose(util.clipped_min_max(values, clip_sigma=2.), (-2., 5.), rtol=1e-14)


def test_clipped_min_max_is_continuous():
    # the upper bound does not jump when the outlier moves, including when it starts being clipped
    outliers = np.linspace(1., 6., 5001)
    v_max = np.array([util.clipped_min_max(_values_with_outlier(o), clip_sigma=3.)[1] for o in outliers])
    assert v_max[0] == 1. and v_max[-1] < 6.  # not clipped at first, clipped at the end
    assert np.max(np.abs(np.diff(v_max))) <= 1.001 * (outliers[1] - outliers[0])


def test_clipped_min_max_gradient():
    grad = jax.grad(lambda v: util.clipped_min_max(v, clip_sigma=3.)[1])(_values_with_outlier(30.))
    assert np.all(np.isfinite(grad))
    assert np.count_nonzero(grad) == grad.size  # all values contribute, through the mean and standard deviation


# ---------------------------------------------------------------------------
# LensImage
# ---------------------------------------------------------------------------

def _pixel_grid():
    half = NPIX * PIX_SCL / 2.
    return hcl.PixelGrid(
        nx=NPIX, ny=NPIX,
        ra_at_xy_0=-half + PIX_SCL / 2.,
        dec_at_xy_0=-half + PIX_SCL / 2.,
        transform_pix2angle=PIX_SCL * np.eye(2),
    )


def _arc_mask(with_outliers):
    x, y = _pixel_grid().pixel_coordinates
    r = np.hypot(x, y)
    mask = ((r > 0.7) & (r < 1.4)).astype(float)
    if with_outliers:
        # a few pixels close to the center of the lens, which are traced far from the others
        mask[r < 0.1] = 1.
    return mask


def _source_model():
    return hcl.LightModel(
        [hcl.PixelatedLight(interpolation_type='bilinear', adaptive_grid=True)],
        kwargs_pixelated={'num_pixels': NPIX_SRC},
    )


def _lens_image(with_outliers=True, **kwargs):
    return hcl.LensImage(
        _pixel_grid(), hcl.PSF(psf_type='GAUSSIAN', fwhm=0.2, pixel_size=PIX_SCL),
        lens_mass_model_class=hcl.MassModel([hcl.SIE()]),
        source_model_class=_source_model(),
        source_arc_mask=_arc_mask(with_outliers),
        **kwargs,
    )


def _traced_arc_mask(with_outliers=True):
    """Coordinates of the arc mask traced back to the source plane."""
    x, y = _pixel_grid().pixel_coordinates
    x_src, y_src = hcl.MassModel([hcl.SIE()]).ray_shooting(x, y, KWARGS_LENS)
    mask = _arc_mask(with_outliers).astype(bool)
    return np.asarray(x_src)[mask], np.asarray(y_src)[mask]


def _extent_ref(x_src, y_src, scale=1., clip_sigma=None):
    def bounds(v):
        v_min, v_max = v.min(), v.max()
        if clip_sigma is not None:
            v_min = max(v_min, v.mean() - clip_sigma * v.std())
            v_max = min(v_max, v.mean() + clip_sigma * v.std())
        return v_min, v_max
    (x_min, x_max), (y_min, y_max) = bounds(x_src), bounds(y_src)
    cx, cy = (x_min + x_max) / 2., (y_min + y_max) / 2.
    half_size = scale * max(x_max - x_min, y_max - y_min) / 2.
    return [cx - half_size, cx + half_size, cy - half_size, cy + half_size]


def test_default_extent_encloses_traced_arc_mask():
    x_adapt, y_adapt, extent = _lens_image().adapt_source_coordinates(KWARGS_LENS)
    assert x_adapt.shape == (NPIX_SRC,) and y_adapt.shape == (NPIX_SRC,)
    npt.assert_allclose(extent, _extent_ref(*_traced_arc_mask()), rtol=1e-10, atol=1e-12)


def test_source_grid_scale():
    extent = _lens_image(source_grid_scale=0.5).adapt_source_coordinates(KWARGS_LENS)[2]
    extent_default = _lens_image().adapt_source_coordinates(KWARGS_LENS)[2]
    npt.assert_allclose(extent, _extent_ref(*_traced_arc_mask(), scale=0.5), rtol=1e-10, atol=1e-12)
    # same center, half the size
    npt.assert_allclose(extent[0] + extent[1], extent_default[0] + extent_default[1], atol=1e-12)
    npt.assert_allclose(extent[1] - extent[0], 0.5 * (extent_default[1] - extent_default[0]), rtol=1e-12)


def test_source_grid_clip_sigma():
    extent = _lens_image(source_grid_clip_sigma=CLIP_SIGMA).adapt_source_coordinates(KWARGS_LENS)[2]
    npt.assert_allclose(extent, _extent_ref(*_traced_arc_mask(), clip_sigma=CLIP_SIGMA), rtol=1e-10, atol=1e-12)
    # the grid is not set by the few outliers anymore...
    size = extent[1] - extent[0]
    extent_default = _lens_image().adapt_source_coordinates(KWARGS_LENS)[2]
    assert size < 0.8 * (extent_default[1] - extent_default[0])
    # ...and it is closer to the grid obtained without the outliers in the arc mask
    extent_no_outliers = _lens_image(with_outliers=False).adapt_source_coordinates(KWARGS_LENS)[2]
    assert size < 1.3 * (extent_no_outliers[1] - extent_no_outliers[0])


def test_large_source_grid_clip_sigma_has_no_effect():
    extent = _lens_image(source_grid_clip_sigma=1e3).adapt_source_coordinates(KWARGS_LENS)[2]
    extent_default = _lens_image().adapt_source_coordinates(KWARGS_LENS)[2]
    npt.assert_allclose(extent, extent_default, rtol=1e-12, atol=1e-12)


def test_plt_extent():
    lens_image = _lens_image(source_grid_scale=0.7, source_grid_clip_sigma=CLIP_SIGMA)
    x_adapt, _, extent = lens_image.adapt_source_coordinates(KWARGS_LENS)
    extent_plt = lens_image.adapt_source_coordinates(KWARGS_LENS, return_plt_extent=True)[2]
    half_pix = (x_adapt[1] - x_adapt[0]) / 2.
    npt.assert_allclose(extent_plt, np.array(extent) + half_pix * np.array([-1., 1., -1., 1.]), rtol=1e-10)


@pytest.mark.parametrize("kwargs", [{'source_grid_scale': 0.}, {'source_grid_scale': -1.},
                                    {'source_grid_clip_sigma': 0.}, {'source_grid_clip_sigma': -2.}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        _lens_image(**kwargs)


def test_model_and_gradient():
    lens_image = _lens_image(source_grid_scale=0.8, source_grid_clip_sigma=CLIP_SIGMA)
    pixels = np.random.default_rng(1).uniform(0.5, 1.5, size=(NPIX_SRC, NPIX_SRC))

    def flux(theta_E):
        kwargs_lens = [dict(KWARGS_LENS[0], theta_E=theta_E)]
        return jnp.sum(lens_image.model(kwargs_lens=kwargs_lens, kwargs_source=[{'pixels': pixels}]))

    value, grad = jax.value_and_grad(flux)(1.)
    assert np.isfinite(value) and value > 0.
    assert np.isfinite(grad)


# ---------------------------------------------------------------------------
# MPLensImage
# ---------------------------------------------------------------------------

def _mp_lens_image(**kwargs):
    mass_model = MPMassModel([[hcl.SIE()]])
    light_model = MPLightModel([hcl.LightModel(['GAUSSIAN']), _source_model()])
    return MPLensImage(
        _pixel_grid(), hcl.PSF(psf_type='GAUSSIAN', fwhm=0.2, pixel_size=PIX_SCL),
        hcl.Noise(NPIX, NPIX, background_rms=0.01, exposure_time=1000.),
        mass_model, light_model,
        source_arc_masks=[None, _arc_mask(True)],
        **kwargs,
    )


def _mp_extent(lens_image):
    extents = lens_image.get_source_coordinates(jnp.array([]), [KWARGS_LENS])[2]
    assert extents[0] is None  # the first light plane has no adaptive grid
    return extents[1]


def test_multiplane_default_extent():
    npt.assert_allclose(_mp_extent(_mp_lens_image()), _extent_ref(*_traced_arc_mask()), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("source_grid_scale", [0.5, [1., 0.5]])
def test_multiplane_source_grid_scale(source_grid_scale):
    # a single value is used for all planes
    extent = _mp_extent(_mp_lens_image(source_grid_scale=source_grid_scale))
    npt.assert_allclose(extent, _extent_ref(*_traced_arc_mask(), scale=0.5), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("source_grid_clip_sigma", [CLIP_SIGMA, [None, CLIP_SIGMA]])
def test_multiplane_source_grid_clip_sigma(source_grid_clip_sigma):
    extent = _mp_extent(_mp_lens_image(source_grid_clip_sigma=source_grid_clip_sigma))
    extent_ref = _extent_ref(*_traced_arc_mask(), clip_sigma=CLIP_SIGMA)
    npt.assert_allclose(extent, extent_ref, rtol=1e-8, atol=1e-10)
    # same grid as with the single-plane class
    extent_single = _lens_image(source_grid_clip_sigma=CLIP_SIGMA).adapt_source_coordinates(KWARGS_LENS)[2]
    npt.assert_allclose(extent, extent_single, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("source_grid_clip_sigma", [-1., [None, 0.], [CLIP_SIGMA]])
def test_multiplane_invalid_source_grid_clip_sigma(source_grid_clip_sigma):
    with pytest.raises(ValueError):
        _mp_lens_image(source_grid_clip_sigma=source_grid_clip_sigma)
