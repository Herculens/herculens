# Unit tests for the `kwargs_psf` argument, which optionally overrides the PSF kernel.

import pytest
import numpy as np
import numpy.testing as npt

import jax
jax.config.update("jax_enable_x64", True)

import herculens as hcl


NPIX = 20
PIX_SCL = 0.1


def _gaussian_kernel(sigma, size=7):
    x = np.arange(size) - size // 2
    kernel = np.exp(-(x[:, None]**2 + x[None, :]**2) / (2. * sigma**2))
    return kernel / kernel.sum()


@pytest.fixture(scope='module')
def lens_image():
    half = NPIX * PIX_SCL / 2.
    pixel_grid = hcl.PixelGrid(
        nx=NPIX, ny=NPIX,
        ra_at_xy_0=-half + PIX_SCL / 2.,
        dec_at_xy_0=-half + PIX_SCL / 2.,
        transform_pix2angle=PIX_SCL * np.eye(2),
    )
    psf = hcl.PSF(psf_type='PIXEL', kernel_point_source=_gaussian_kernel(1.))
    return hcl.LensImage(
        pixel_grid, psf,
        lens_mass_model_class=hcl.MassModel([hcl.SIE()]),
        source_model_class=hcl.LightModel([hcl.Sersic()]),
    )


@pytest.fixture(scope='module')
def kwargs_model():
    return dict(
        kwargs_lens=[{'theta_E': 0.6, 'e1': 0.1, 'e2': -0.05, 'center_x': 0., 'center_y': 0.}],
        kwargs_source=[{'amp': 1., 'R_sersic': 0.2, 'n_sersic': 1.5, 'e1': 0., 'e2': 0.1,
                        'center_x': 0.05, 'center_y': -0.02}],
    )


def test_model_kwargs_psf_without_pixels(lens_image, kwargs_model):
    # a dictionary that does not contain 'pixels' is the same as no dictionary at all
    model_ref = lens_image.model(**kwargs_model)
    model = lens_image.model(**kwargs_model, kwargs_psf={})
    npt.assert_allclose(model, model_ref, rtol=1e-12)


def test_model_kwargs_psf_with_pixels(lens_image, kwargs_model):
    model_ref = lens_image.model(**kwargs_model)
    # same kernel as the one of the PSF class
    model = lens_image.model(**kwargs_model, kwargs_psf={'pixels': _gaussian_kernel(1.)})
    npt.assert_allclose(model, model_ref, rtol=1e-10, atol=1e-12)
    # a different kernel
    model = lens_image.model(**kwargs_model, kwargs_psf={'pixels': _gaussian_kernel(1.5)})
    assert np.max(np.abs(model - model_ref)) > 1e-3 * np.max(model_ref)


def test_render_point_sources_kwargs_psf_without_pixels(lens_image):
    numerics = lens_image.ImageNumerics
    theta_x, theta_y, amp = np.array([0.31, -0.22]), np.array([-0.14, 0.4]), np.array([2., 3.])
    image_ref = numerics.render_point_sources(theta_x, theta_y, amp)
    image = numerics.render_point_sources(theta_x, theta_y, amp, kwargs_psf={})
    npt.assert_allclose(image, image_ref, rtol=1e-12)
    npt.assert_allclose(np.sum(image), np.sum(amp), rtol=1e-3)
