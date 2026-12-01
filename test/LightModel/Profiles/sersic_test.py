# Unit tests for the Sersic light profile: values of the elliptical radius
# and gradients at the round limit and at the center of the profile.

import pytest
import numpy as np
import numpy.testing as npt

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from herculens.LightModel.Profiles.sersic import Sersic, CoreSersic
from herculens.Util import param_util


X, Y = np.meshgrid(np.linspace(-2., 2., 9), np.linspace(-1.5, 1.7, 8))
CENTER_X, CENTER_Y = 0.13, -0.21


def _radius_ref(x, y, e1, e2, center_x, center_y, radius_major_axis):
    """Textbook expression: rotation by the position angle and rescaling by the axis ratio."""
    phi, q = param_util.ellipticity2phi_q(e1, e2)
    x_shift, y_shift = x - center_x, y - center_y
    xt1 = np.cos(phi) * x_shift + np.sin(phi) * y_shift
    xt2 = -np.sin(phi) * x_shift + np.cos(phi) * y_shift
    if radius_major_axis:
        return np.sqrt(xt1**2 + xt2**2 / q**2)
    return np.sqrt(q * xt1**2 + xt2**2 / q)


@pytest.mark.parametrize("radius_major_axis", [True, False])
@pytest.mark.parametrize(
    "e1, e2",
    [(0.2, -0.1), (-0.35, 0.3), (0., 0.4), (1e-7, -1e-7), (0.8, 0.9)],  # the last one is capped at |e| = 0.9999
)
def test_radial_distance(radius_major_axis, e1, e2):
    profile = Sersic(radius_major_axis=radius_major_axis)
    r = profile.radial_distance(X, Y, e1, e2, CENTER_X, CENTER_Y)
    r_ref = _radius_ref(X, Y, e1, e2, CENTER_X, CENTER_Y, radius_major_axis)
    npt.assert_allclose(r, r_ref, rtol=1e-10)


@pytest.mark.parametrize("radius_major_axis", [True, False])
def test_radial_distance_round(radius_major_axis):
    profile = Sersic(radius_major_axis=radius_major_axis)
    r = profile.radial_distance(X, Y, 0., 0., CENTER_X, CENTER_Y)
    npt.assert_allclose(r, np.hypot(X - CENTER_X, Y - CENTER_Y), rtol=1e-14)


def test_radial_distance_is_floored_at_smoothing_scale():
    smoothing = 1e-5
    profile = Sersic(smoothing=smoothing)
    r = profile.radial_distance(np.array([CENTER_X]), np.array([CENTER_Y]), 0.1, 0.2, CENTER_X, CENTER_Y)
    npt.assert_allclose(r, smoothing, rtol=1e-14)


def _flux(profile, e1, e2, center_x=CENTER_X, center_y=CENTER_Y, x=X, y=Y):
    return jnp.sum(profile.function(x, y, 1.3, 0.9, 2.5, e1, e2, center_x, center_y))


@pytest.mark.parametrize("radius_major_axis", [True, False])
def test_gradient_ellipticity_matches_textbook_expression(radius_major_axis):
    # away from the round limit, the gradient is the one of the textbook expression
    profile = Sersic(radius_major_axis=radius_major_axis)
    e1, e2 = 0.2, -0.1

    def flux_ref(e1, e2):
        phi = jnp.arctan2(e2, e1) / 2.
        c = jnp.sqrt(e1**2 + e2**2)
        q = (1. - c) / (1. + c)
        xt1 = jnp.cos(phi) * (X - CENTER_X) + jnp.sin(phi) * (Y - CENTER_Y)
        xt2 = -jnp.sin(phi) * (X - CENTER_X) + jnp.cos(phi) * (Y - CENTER_Y)
        if radius_major_axis:
            r = jnp.sqrt(xt1**2 + xt2**2 / q**2)
        else:
            r = jnp.sqrt(q * xt1**2 + xt2**2 / q)
        return jnp.sum(1.3 * profile._r_sersic(r, 0.9, 2.5))

    grad = jax.grad(lambda p: _flux(profile, p[0], p[1]))(jnp.array([e1, e2]))
    grad_ref = jax.grad(lambda p: flux_ref(p[0], p[1]))(jnp.array([e1, e2]))
    npt.assert_allclose(grad, grad_ref, rtol=1e-9)


@pytest.mark.parametrize("radius_major_axis", [True, False])
@pytest.mark.parametrize("profile_class", [Sersic, CoreSersic])
def test_gradient_is_finite_for_round_profile(radius_major_axis, profile_class):
    profile = profile_class(radius_major_axis=radius_major_axis)
    if profile_class is Sersic:
        func = lambda p: _flux(profile, p[0], p[1])
    else:
        func = lambda p: jnp.sum(profile.function(X, Y, 1.3, 0.9, 2.5, p[0], p[1], 0.3, 0.2,
                                                  center_x=CENTER_X, center_y=CENTER_Y))
    grad = jax.grad(func)(jnp.zeros(2))
    assert np.all(np.isfinite(grad))


def test_gradient_for_round_profile_product_average():
    # in the product average convention, the profile is a smooth function of (e1, e2),
    # so the gradient at e1 = e2 = 0 must agree with finite differences
    profile = Sersic(radius_major_axis=False)
    grad = jax.grad(lambda p: _flux(profile, p[0], p[1]))(jnp.zeros(2))
    eps = 1e-6
    grad_fd = [
        (_flux(profile, eps, 0.) - _flux(profile, -eps, 0.)) / (2. * eps),
        (_flux(profile, 0., eps) - _flux(profile, 0., -eps)) / (2. * eps),
    ]
    assert np.all(np.abs(grad_fd) > 1e-3)
    npt.assert_allclose(grad, grad_fd, rtol=1e-6)


@pytest.mark.parametrize("radius_major_axis", [True, False])
@pytest.mark.parametrize("e1, e2", [(0., 0.), (0.2, -0.1)])
def test_gradient_is_finite_for_coordinates_at_center(radius_major_axis, e1, e2):
    # one of the coordinates is exactly at the center of the profile
    profile = Sersic(radius_major_axis=radius_major_axis)
    x = jnp.array([CENTER_X, 0.5, -0.4])
    y = jnp.array([CENTER_Y, 0.2, 0.7])

    def func(p):
        return jnp.sum(profile.function(x, y, p[0], p[1], p[2], p[3], p[4], p[5], p[6]))

    params = jnp.array([1.3, 0.9, 2.5, e1, e2, CENTER_X, CENTER_Y])
    grad = jax.grad(func)(params)
    assert np.all(np.isfinite(grad))
