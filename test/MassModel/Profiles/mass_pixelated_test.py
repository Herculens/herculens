# Tests of the pixelated lensing potential profiles
#
# Copyright (c) 2026, herculens developers and contributors

import sys
import pytest
import numpy as np
import numpy.testing as npt
import jax.numpy as jnp

import herculens as hcl
from herculens.MassModel.Profiles.pixelated import (
    PixelatedPotential, PixelatedPotentialDirac, PixelatedFixed,
)


# quadratic potential psi = A x^2 + B y^2 + C x y, reproduced exactly by bicubic interpolation
A, B, C = 0.3, 0.2, 0.1
NPIX, PIX_SCL = 30, 0.1
# evaluation points well inside the grid
X_EVAL = jnp.array([0.31, -0.42, 0.05])
Y_EVAL = jnp.array([0.17, 0.25, -0.33])


def _grid(orientation='normal', npix=NPIX):
    # square grid centered on (0, 0); 'inverted' flips the x axis (RA increasing to the left)
    angle = 0.3 if orientation == 'rotated' else 0.
    x_sign = -1 if orientation == 'inverted' else 1
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    transform_pix2angle = PIX_SCL * rotation @ np.diag([x_sign, 1])
    # angular position of pixel (0, 0) such that the central pixel index maps to (0, 0)
    ra_at_xy_0, dec_at_xy_0 = - transform_pix2angle @ np.full(2, (npix - 1) / 2.)
    return hcl.PixelGrid(npix, npix, transform_pix2angle, ra_at_xy_0, dec_at_xy_0)


def _quadratic(x, y):
    return A * x**2 + B * y**2 + C * x * y


def _profile(orientation='normal', **kwargs):
    grid = _grid(orientation)
    profile = PixelatedPotential(**kwargs)
    profile.set_pixel_grid(grid)
    x, y = grid.pixel_coordinates
    return profile, _quadratic(x, y)


@pytest.mark.parametrize("orientation", ['normal', 'inverted', 'rotated'])
@pytest.mark.parametrize("derivative_type", ['interpol', 'autodiff'])
def test_bicubic_quadratic_potential(orientation, derivative_type):
    # potential, deflection and hessian of the analytic potential
    profile, pixels = _profile(orientation, interpolation_type='bicubic', derivative_type=derivative_type)
    x, y = X_EVAL, Y_EVAL
    npt.assert_allclose(profile.function(x, y, pixels), _quadratic(x, y), rtol=1e-4)
    npt.assert_allclose(profile.derivatives(x, y, pixels), (2 * A * x + C * y, 2 * B * y + C * x),
                        rtol=1e-3, atol=1e-5)
    npt.assert_allclose(profile.hessian(x, y, pixels), np.broadcast_arrays(x, 2 * A, 2 * B, C)[1:],
                        rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("orientation", ['normal', 'inverted', 'rotated'])
@pytest.mark.parametrize("derivative_type", ['interpol', 'autodiff'])
def test_bilinear_linear_potential(orientation, derivative_type):
    # bilinear interpolation reproduces a linear potential psi = A x + B y exactly
    grid = _grid(orientation)
    profile = PixelatedPotential(interpolation_type='fast_bilinear', derivative_type=derivative_type)
    profile.set_pixel_grid(grid)
    x, y = grid.pixel_coordinates
    pixels = A * x + B * y
    npt.assert_allclose(profile.function(X_EVAL, Y_EVAL, pixels), A * X_EVAL + B * Y_EVAL, rtol=1e-4)
    npt.assert_allclose(profile.derivatives(X_EVAL, Y_EVAL, pixels),
                        np.broadcast_arrays(X_EVAL, A, B)[1:], rtol=1e-4)


def test_function_on_2d_coordinates():
    profile, pixels = _profile(interpolation_type='bicubic')
    x, y = _grid().pixel_coordinates
    npt.assert_allclose(profile.function(x, y, pixels), pixels, rtol=1e-4, atol=1e-6)
    assert profile.pixel_grid is not None


def test_invalid_settings():
    with pytest.raises(ValueError):
        PixelatedPotential(interpolation_type='bilinear')
    with pytest.raises(ValueError):
        PixelatedPotential(derivative_type='finite_difference')


def test_fallback_without_jaxinterp2d(monkeypatch):
    # without jaxinterp2d, 'fast_bilinear' falls back on 'bicubic'
    monkeypatch.setitem(sys.modules, 'jaxinterp2d', None)
    with pytest.warns(UserWarning):
        profile = PixelatedPotential(interpolation_type='fast_bilinear')
    assert profile._interp_type == 'bicubic'
    with pytest.raises(NotImplementedError):
        PixelatedFixed()


def test_dirac():
    # the potential is psi on the single pixel (center_x, center_y) (in pixel units), zero elsewhere
    profile = PixelatedPotentialDirac()
    grid = _grid(npix=10)
    profile.set_pixel_grid(grid)
    assert profile.pixel_grid is grid
    x, y = grid.pixel_coordinates
    potential = profile.function(x, y, psi=2., center_x=4., center_y=6.)
    expected = np.zeros((10, 10))
    expected[6, 4] = 2.
    npt.assert_allclose(potential, expected)
    with pytest.raises(NotImplementedError):
        profile.derivatives(x, y, psi=2., center_x=4., center_y=6.)
    with pytest.raises(NotImplementedError):
        profile.hessian(x, y, psi=2., center_x=4., center_y=6.)


def test_fixed():
    # each quantity is interpolated from its own pixelated map (here linear maps)
    grid = _grid()
    x, y = grid.pixel_coordinates
    profile = PixelatedFixed(func_pixel_grid=grid, deriv_pixel_grid=grid, hess_pixel_grid=grid)
    for component in ('func_pixels', 'deriv_pixels', 'hess_pixels'):
        assert profile.get_pixel_grid(component) is grid
    with pytest.raises(ValueError):
        profile.get_pixel_grid('pixels')
    maps = dict(func_pixels=x + y, deriv_pixels=(2. * x, 3. * y), hess_pixels=(x, y, x - y))
    xe, ye = X_EVAL, Y_EVAL
    npt.assert_allclose(profile.function(xe, ye, **maps), xe + ye, rtol=1e-4)
    npt.assert_allclose(profile.derivatives(xe, ye, **maps), (2. * xe, 3. * ye), rtol=1e-4)
    npt.assert_allclose(profile.hessian(xe, ye, **maps), (xe, ye, xe - ye), rtol=1e-4)
