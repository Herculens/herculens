# Tests of the pixelated light profile
#
# Copyright (c) 2026, herculens developers and contributors

import sys
import pytest
import numpy as np
import numpy.testing as npt

import herculens as hcl
from herculens.LightModel.Profiles.pixelated import Pixelated


# linear surface brightness f = A x + B y + C, reproduced exactly by bilinear interpolation
A, B, C = 2., -1., 3.
NPIX, PIX_SCL = 20, 0.1
# evaluation points well inside the grid
X_EVAL = np.array([0.05, -0.23, 0.41])
Y_EVAL = np.array([0.12, 0.31, -0.37])


def _grid(orientation='normal'):
    # square grid centered on (0, 0); 'inverted' flips the x axis (RA increasing to the left)
    angle = 0.3 if orientation == 'rotated' else 0.
    x_sign = -1 if orientation == 'inverted' else 1
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    transform_pix2angle = PIX_SCL * rotation @ np.diag([x_sign, 1])
    # angular position of pixel (0, 0) such that the central pixel index maps to (0, 0)
    ra_at_xy_0, dec_at_xy_0 = - transform_pix2angle @ np.full(2, (NPIX - 1) / 2.)
    return hcl.PixelGrid(NPIX, NPIX, transform_pix2angle, ra_at_xy_0, dec_at_xy_0)


def _profile(grid, data_pixel_area=1., **kwargs):
    profile = Pixelated(**kwargs)
    profile.set_pixel_grid(grid, data_pixel_area)
    x, y = grid.pixel_coordinates
    return profile, A * x + B * y + C


@pytest.mark.parametrize("interpolation_type", ['fast_bilinear', 'bilinear', 'bicubic'])
def test_function_at_pixel_centers(interpolation_type):
    # at pixel centers, the profile equals the pixel values divided by the data pixel area
    grid = _grid()
    profile, pixels = _profile(grid, data_pixel_area=0.01, interpolation_type=interpolation_type)
    x, y = grid.pixel_coordinates
    # rtol limited by the single-precision conversion of angular to pixel coordinates
    npt.assert_allclose(profile.function(x, y, pixels=pixels), pixels / 0.01, rtol=1e-4)


@pytest.mark.parametrize("interpolation_type", ['fast_bilinear', 'bilinear', 'bicubic'])
def test_function_linear_field(interpolation_type):
    profile, pixels = _profile(_grid(), interpolation_type=interpolation_type)
    npt.assert_allclose(profile.function(X_EVAL, Y_EVAL, pixels=pixels),
                        A * X_EVAL + B * Y_EVAL + C, rtol=1e-5)


@pytest.mark.parametrize("interpolation_type", ['fast_bilinear', 'bilinear'])
def test_function_adaptive_grid(interpolation_type):
    # an adaptive grid given the coordinates of the fixed grid gives the same result
    grid = _grid()
    profile_fixed, pixels = _profile(grid, interpolation_type=interpolation_type)
    profile_adapt, _ = _profile(grid, interpolation_type=interpolation_type, adaptive_grid=True)
    assert profile_adapt.is_adaptive
    x_axis, y_axis = grid.pixel_axes
    npt.assert_allclose(
        profile_adapt.function(X_EVAL, Y_EVAL, pixels_x_coord=x_axis, pixels_y_coord=y_axis, pixels=pixels),
        profile_fixed.function(X_EVAL, Y_EVAL, pixels=pixels), rtol=1e-5)


@pytest.mark.parametrize("orientation", ['normal', 'inverted', 'rotated'])
@pytest.mark.parametrize("interpolation_type", ['bilinear', 'bicubic'])
def test_derivatives_interpol(interpolation_type, orientation):
    profile, pixels = _profile(_grid(orientation), interpolation_type=interpolation_type,
                               derivative_type='interpol')
    f_x, f_y = profile.derivatives(X_EVAL, Y_EVAL, pixels=pixels)
    npt.assert_allclose(f_x, A, rtol=1e-4)
    npt.assert_allclose(f_y, B, rtol=1e-4)


@pytest.mark.parametrize("orientation", ['normal', 'inverted', 'rotated'])
@pytest.mark.parametrize("interpolation_type", ['fast_bilinear', 'bilinear', 'bicubic'])
def test_derivatives_autodiff(interpolation_type, orientation):
    profile, pixels = _profile(_grid(orientation), interpolation_type=interpolation_type,
                               derivative_type='autodiff')
    f_x, f_y = profile.derivatives(X_EVAL, Y_EVAL, pixels=pixels)
    npt.assert_allclose(f_x, A, rtol=1e-4)
    npt.assert_allclose(f_y, B, rtol=1e-4)


def test_derivatives_adaptive_grid():
    grid = _grid()
    profile, pixels = _profile(grid, interpolation_type='bilinear', derivative_type='interpol',
                               adaptive_grid=True)
    x_axis, y_axis = grid.pixel_axes
    f_x, f_y = profile.derivatives(X_EVAL, Y_EVAL, pixels_x_coord=x_axis, pixels_y_coord=y_axis,
                                   pixels=pixels)
    npt.assert_allclose(f_x, A, rtol=1e-4)
    npt.assert_allclose(f_y, B, rtol=1e-4)


def test_invalid_settings():
    with pytest.raises(ValueError):
        Pixelated(interpolation_type='nearest')
    with pytest.raises(ValueError):
        Pixelated(derivative_type='finite_difference')
    # interpolated derivatives are not available with 'fast_bilinear'
    profile, pixels = _profile(_grid(), interpolation_type='fast_bilinear', derivative_type='interpol')
    with pytest.raises(ValueError):
        profile.derivatives(X_EVAL, Y_EVAL, pixels=pixels)


def test_num_amplitudes_without_grid():
    with pytest.raises(ValueError):
        Pixelated().num_amplitudes


def test_num_amplitudes():
    profile = Pixelated()
    profile.set_pixel_grid(_grid(), 1.)
    assert profile.num_amplitudes == NPIX**2


def test_fallback_without_jaxinterp2d(monkeypatch):
    # without jaxinterp2d, 'fast_bilinear' falls back on 'bilinear'
    monkeypatch.setitem(sys.modules, 'jaxinterp2d', None)
    with pytest.warns(UserWarning):
        profile, pixels = _profile(_grid(), interpolation_type='fast_bilinear')
    npt.assert_allclose(profile.function(X_EVAL, Y_EVAL, pixels=pixels),
                        A * X_EVAL + B * Y_EVAL + C, rtol=1e-5)
