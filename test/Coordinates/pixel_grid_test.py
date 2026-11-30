# Testing modeling workflows
# 
# Copyright (c) 2023, herculens developers and contributors

import pytest
import numpy as np
import numpy.testing as npt

from herculens.Coordinates.pixel_grid import PixelGrid


def _create_pixel_grid(nx, ny, pix_scl, rot_angle, centered=True):
    transform_pix2angle = pix_scl * np.array(
        [
            [np.cos(rot_angle), -np.sin(rot_angle)], 
            [np.sin(rot_angle),  np.cos(rot_angle)]
        ]
    )
    if centered:
        ra_at_xy_0  = - (nx * pix_scl / 2.) + pix_scl / 2.
        dec_at_xy_0 = - (ny * pix_scl / 2.) + pix_scl / 2.
    else:
        # origin at the "lower-left" pixel
        ra_at_xy_0  = 0.
        dec_at_xy_0 = 0.
    return PixelGrid(nx, ny, transform_pix2angle, ra_at_xy_0, dec_at_xy_0)


@pytest.mark.parametrize("nx", [10, 11])
@pytest.mark.parametrize("ny", [10, 11])
@pytest.mark.parametrize("pix_scl", [0.1, 1.0])
@pytest.mark.parametrize("rot_angle", [0., 0.5, -0.5])
class TestPixelGrid(object):

    def test_num_pixel(self, nx, ny, pix_scl, rot_angle):
        pixel_grid = _create_pixel_grid(nx, ny, pix_scl, rot_angle)
        assert pixel_grid.num_pixel == nx*ny

    def test_num_pixel_axes(self, nx, ny, pix_scl, rot_angle):
        pixel_grid = _create_pixel_grid(nx, ny, pix_scl, rot_angle)
        assert pixel_grid.num_pixel_axes == (nx, ny)

    def test_width(self, nx, ny, pix_scl, rot_angle):
        pixel_grid = _create_pixel_grid(nx, ny, pix_scl, rot_angle)
        npt.assert_allclose(pixel_grid.width, (nx*pix_scl, ny*pix_scl))

    def test_center(self, nx, ny, pix_scl, rot_angle):
        pixel_grid = _create_pixel_grid(nx, ny, pix_scl, rot_angle, centered=True)
        if rot_angle == 0.:
            expected_cx = 0.
            expected_cy = 0.
            npt.assert_allclose(pixel_grid.center, (expected_cx, expected_cy), atol=1e-10)
        else:
            x_grid, y_grid = pixel_grid.pixel_coordinates
            npt.assert_allclose(pixel_grid.center, (np.mean(x_grid), np.mean(y_grid)))
        pixel_grid = _create_pixel_grid(nx, ny, pix_scl, rot_angle, centered=False)
        if rot_angle == 0.:
            expected_cx = nx/2.*pix_scl - pix_scl/2.
            expected_cy = ny/2.*pix_scl - pix_scl/2.
            npt.assert_allclose(pixel_grid.center, (expected_cx, expected_cy), atol=1e-10)
        else:
            x_grid, y_grid = pixel_grid.pixel_coordinates
            npt.assert_allclose(pixel_grid.center, (np.mean(x_grid), np.mean(y_grid)))

    def test_pixel_width(self, nx, ny, pix_scl, rot_angle):
        pixel_grid = _create_pixel_grid(nx, ny, pix_scl, rot_angle)
        npt.assert_allclose(pixel_grid.pixel_width, pix_scl)

    def test_pixel_area(self, nx, ny, pix_scl, rot_angle):
        pixel_grid = _create_pixel_grid(nx, ny, pix_scl, rot_angle)
        npt.assert_allclose(pixel_grid.pixel_area, pix_scl**2)


@pytest.mark.parametrize(
    "nx, ny, pix_scl_fac, num_pix, grid_shape", 
    [
        (10, 10, None, 14, (0.8, 0.8)), 
        (11, 11, None, 14, (0.8, 0.8)), 
        (10, 10, 0.4, 15, (0.8, 0.8)), 
        (11, 11, 0.4, 15, (0.8, 0.8)), 
        (10, 10, 0.4, None, (0.5, 0.4)),
        (10, 11, 0.4, None, (0.5, 0.4)),
        (68, 68, 1/2., None, (2.1, 2.1)),
        (68, 68, 1/3., None, (2.1, 2.1)),
        (69, 69, 1/2., None, (2.1, 2.1)),
        (69, 69, 1/3., None, (2.1, 2.1)),
    ]
)
def test_create_model_grid(nx, ny, pix_scl_fac, num_pix, grid_shape):
    pix_scl = 0.1
    rot_angle = 0.
    pixel_grid = _create_pixel_grid(nx, ny, pix_scl, rot_angle)
    pixel_grid_new = pixel_grid.create_model_grid(num_pixels=num_pix,
                                                  pixel_scale_factor=pix_scl_fac,
                                                  grid_center=(0, 0),
                                                  grid_shape=grid_shape)
    nx_new, ny_new = pixel_grid_new.num_pixel_axes
    npt.assert_almost_equal(pixel_grid_new.center, pixel_grid.center)
    if num_pix is not None:
        assert nx_new == num_pix and ny_new == num_pix
    elif pix_scl_fac is not None:
        npt.assert_almost_equal(pixel_grid_new.pixel_width, pix_scl_fac*pixel_grid.pixel_width)


def _create_unrotated_grid(nx, ny, pix_scl, x_sign=1, y_sign=1):
    # centered grid whose x and/or y axis may be inverted (negative pixel-to-angle diagonal)
    transform_pix2angle = np.diag([x_sign * pix_scl, y_sign * pix_scl])
    ra_at_xy_0 = - x_sign * (nx * pix_scl / 2. - pix_scl / 2.)
    dec_at_xy_0 = - y_sign * (ny * pix_scl / 2. - pix_scl / 2.)
    return PixelGrid(nx, ny, transform_pix2angle, ra_at_xy_0, dec_at_xy_0)


def test_default_grid():
    # without transform nor origin, pixels have unit width and the grid is centered on (0, 0)
    pixel_grid = PixelGrid(10, 10)
    npt.assert_allclose(pixel_grid.pixel_width, 1.)
    npt.assert_allclose(pixel_grid.center, (0., 0.), atol=1e-10)


def test_non_square_grid_layout():
    # x varies along columns and y along rows, as for an image of shape (ny, nx)
    nx, ny, pix_scl = 10, 11, 0.1
    x_grid, y_grid = _create_pixel_grid(nx, ny, pix_scl, 0.).pixel_coordinates
    assert x_grid.shape == (ny, nx)
    npt.assert_allclose(np.diff(x_grid, axis=1), pix_scl)
    npt.assert_allclose(np.diff(y_grid, axis=0), pix_scl)


@pytest.mark.parametrize("pixel_unit", [False, True])
def test_shift_coordinate_system(pixel_unit):
    pix_scl = 0.1
    pixel_grid = _create_pixel_grid(10, 10, pix_scl, 0.)
    x_grid, y_grid = pixel_grid.pixel_coordinates
    if pixel_unit:
        pixel_grid.shift_coordinate_system(2, -3, pixel_unit=True)
    else:
        pixel_grid.shift_coordinate_system(2 * pix_scl, -3 * pix_scl, pixel_unit=False)
    x_grid_new, y_grid_new = pixel_grid.pixel_coordinates
    # the pixel-unit shift goes through single-precision arithmetic, hence atol
    npt.assert_allclose(x_grid_new, x_grid + 2 * pix_scl, atol=1e-6)
    npt.assert_allclose(y_grid_new, y_grid - 3 * pix_scl, atol=1e-6)


def test_pixel_axes_and_extent():
    pixel_grid = _create_pixel_grid(10, 10, 0.1, 0.)
    x_grid, y_grid = pixel_grid.pixel_coordinates
    x_axis, y_axis = pixel_grid.pixel_axes
    npt.assert_allclose(x_axis, x_grid[0, :])
    npt.assert_allclose(y_axis, y_grid[:, 0])
    npt.assert_allclose(pixel_grid.extent, [x_axis[0], x_axis[-1], y_axis[0], y_axis[-1]])


@pytest.mark.parametrize("x_sign", [1, -1])
@pytest.mark.parametrize("y_sign", [1, -1])
def test_plt_extent(x_sign, y_sign):
    # plt_extent extends the extent by half a pixel outwards, so it spans the full image width
    nx, ny, pix_scl = 10, 10, 0.1
    pixel_grid = _create_unrotated_grid(nx, ny, pix_scl, x_sign=x_sign, y_sign=y_sign)
    left, right, bottom, top = pixel_grid.plt_extent
    x_left, x_right, y_bottom, y_top = pixel_grid.extent
    npt.assert_allclose(left, x_left - x_sign * pix_scl / 2.)
    npt.assert_allclose(right, x_right + x_sign * pix_scl / 2.)
    npt.assert_allclose(bottom, y_bottom - y_sign * pix_scl / 2.)
    npt.assert_allclose(top, y_top + y_sign * pix_scl / 2.)
    npt.assert_allclose(abs(right - left), nx * pix_scl)
    npt.assert_allclose(abs(top - bottom), ny * pix_scl)


def test_create_model_grid_unchanged():
    # without any change requested, the grid is copied
    pixel_grid = _create_pixel_grid(10, 10, 0.1, 0.)
    pixel_grid_new = pixel_grid.create_model_grid()
    assert pixel_grid_new is not pixel_grid
    npt.assert_allclose(pixel_grid_new.pixel_coordinates, pixel_grid.pixel_coordinates)


def test_create_model_grid_non_square_raises():
    pixel_grid = _create_pixel_grid(10, 10, 0.1, 0.)
    with pytest.raises(ValueError):
        pixel_grid.create_model_grid(num_pixels=14, grid_shape=(0.8, 0.5))


@pytest.mark.parametrize("x_sign", [1, -1])
def test_create_model_grid_center(x_sign):
    pixel_grid = _create_unrotated_grid(10, 10, 0.1, x_sign=x_sign)
    grid_center = (0.2, -0.1)
    pixel_grid_new = pixel_grid.create_model_grid(pixel_scale_factor=0.5, grid_center=grid_center)
    npt.assert_allclose(pixel_grid_new.center, grid_center, atol=1e-10)
