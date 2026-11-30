# Testing modeling workflows
# 
# Copyright (c) 2023, herculens developers and contributors

import pytest
import numpy as np

from herculens.Coordinates.coord_transforms import Coordinates, Coordinates1D


@pytest.mark.parametrize(
    "pix_scl",
    [0.05, 1.0]
)
def test_shift_coordinate_system(pix_scl):
    transform_pix2angle = np.array([[pix_scl, 0], [0, pix_scl]])
    ra_0, dec_0 = 1., 1.
    coords = Coordinates(
        transform_pix2angle=transform_pix2angle,
        ra_at_xy_0=ra_0, dec_at_xy_0=dec_0
    )
    x0, y0 = coords.xy_at_radec_0
    coords.shift_coordinate_system(x_shift=pix_scl, y_shift=0, pixel_unit=False)
    x0_new, y0_new = coords.xy_at_radec_0
    assert x0_new == x0 - 1.
    coords.shift_coordinate_system(x_shift=0, y_shift=pix_scl, pixel_unit=False)
    x0_new, y0_new = coords.xy_at_radec_0
    assert y0_new == y0 - 1. and x0_new == x0 - 1.

    coords = Coordinates(
        transform_pix2angle=transform_pix2angle,
        ra_at_xy_0=ra_0, dec_at_xy_0=dec_0
    )
    x0, y0 = coords.xy_at_radec_0
    coords.shift_coordinate_system(x_shift=1, y_shift=0, pixel_unit=True)
    x0_new, y0_new = coords.xy_at_radec_0
    assert x0_new == x0 - 1.
    coords.shift_coordinate_system(x_shift=0, y_shift=1, pixel_unit=True)
    x0_new, y0_new = coords.xy_at_radec_0
    assert y0_new == y0 - 1. and x0_new == x0 - 1.


def test_transform_angle2pix_is_inverse():
    transform_pix2angle = np.array([[-0.05, 0.01], [0.02, 0.05]])
    coords = Coordinates(transform_pix2angle, ra_at_xy_0=0.3, dec_at_xy_0=-0.2)
    np.testing.assert_allclose(
        coords.transform_angle2pix @ coords.transform_pix2angle, np.eye(2), atol=1e-12
    )


def test_pix2coord_coord2pix_roundtrip():
    transform_pix2angle = np.array([[-0.05, 0.01], [0.02, 0.05]])
    coords = Coordinates(transform_pix2angle, ra_at_xy_0=0.3, dec_at_xy_0=-0.2)
    # pixel (0, 0) maps to the reference angular position
    np.testing.assert_allclose(coords.map_pix2coord(0, 0), coords.radec_at_xy_0, atol=1e-6)
    x, y = np.array([0., 3., 7.5]), np.array([1., -2., 4.])
    ra, dec = coords.map_pix2coord(x, y)
    np.testing.assert_allclose(coords.map_coord2pix(ra, dec), (x, y), atol=1e-5)


def test_coordinates1d_grid():
    # the 1D grid is the flattened version of the 2D grid
    transform_pix2angle = 0.1 * np.eye(2)
    coords_2d = Coordinates(transform_pix2angle, ra_at_xy_0=-0.45, dec_at_xy_0=-0.45)
    coords_1d = Coordinates1D(transform_pix2angle, ra_at_xy_0=-0.45, dec_at_xy_0=-0.45)
    x_2d, y_2d = coords_2d.coordinate_grid(10, 10)
    x_1d, y_1d = coords_1d.coordinate_grid(10, 10)
    np.testing.assert_allclose(x_1d, x_2d.ravel())
    np.testing.assert_allclose(y_1d, y_2d.ravel())
