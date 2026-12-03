# Tests of the analytical light profiles (Gaussian, Sersic, Shapelets, Multipole, Uniform)
#
# Copyright (c) 2026, herculens developers and contributors

import pytest
import numpy as np
import numpy.testing as npt
import jax
from scipy.integrate import quad

import herculens as hcl
from herculens.LightModel.Profiles.gaussian import Gaussian, GaussianEllipse
from herculens.LightModel.Profiles.multipole import Multipole
from herculens.LightModel.Profiles.uniform import Uniform
from herculens.Util import param_util


@pytest.mark.parametrize("profile", [Gaussian(), GaussianEllipse()])
def test_gaussian_total_flux(profile):
    # amp is defined as the total flux
    npt.assert_allclose(profile.total_flux(amp=3.2, sigma=0.4), 3.2)


@pytest.mark.parametrize("profile", [Gaussian(), GaussianEllipse()])
def test_gaussian_num_amplitudes(profile):
    assert profile.num_amplitudes == 1


@pytest.mark.parametrize("profile", [Gaussian(), GaussianEllipse()])
def test_gaussian_light_3d_projection(profile):
    # integrating the 3D profile along the line of sight gives the 2D profile
    amp, sigma, R = 2., 0.3, 0.25
    projected, _ = quad(lambda z: float(profile.light_3d(np.sqrt(R**2 + z**2), amp, sigma)),
                        -10 * sigma, 10 * sigma)
    npt.assert_allclose(projected, Gaussian().function(R, 0., amp, sigma), rtol=1e-5)


@pytest.mark.parametrize("radius_major_axis", [True, False])
def test_sersic_superellipse_isophote(radius_major_axis):
    # for a round superellipse, (r, 0) and (r, r) / 2^(1/exponent) lie on the same isophote
    exponent, r = 3., 0.6
    profile = hcl.Sersic(exponent=exponent, radius_major_axis=radius_major_axis)
    kwargs = dict(amp=1., R_sersic=0.5, n_sersic=2., e1=0., e2=0.)
    r_diag = r / 2**(1. / exponent)
    npt.assert_allclose(profile.function(r_diag, r_diag, **kwargs),
                        profile.function(r, 0., **kwargs), rtol=1e-5)


@pytest.mark.parametrize("radius_major_axis", [True, False])
def test_sersic_total_flux(radius_major_axis):
    # analytical total flux matches the numerical integral of the profile (exponential disk)
    profile = hcl.Sersic(radius_major_axis=radius_major_axis)
    kwargs = dict(amp=1., R_sersic=0.5, n_sersic=1., e1=0.2, e2=-0.1)
    x_axis = np.linspace(-8., 8., 2001)
    dx = x_axis[1] - x_axis[0]
    x, y = np.meshgrid(x_axis, x_axis)
    flux_num = np.sum(np.asarray(profile.function(x, y, **kwargs), dtype=np.float64)) * dx**2
    npt.assert_allclose(profile.total_flux(**kwargs), flux_num, rtol=1e-3)


def test_sersic_radius_conventions():
    # a major-axis radius R corresponds to a product-average radius R * sqrt(q)
    e1, e2, R = 0.2, -0.1, 0.5
    _, q = param_util.ellipticity2phi_q(e1, e2)
    kwargs = dict(amp=1., n_sersic=3., e1=e1, e2=e2)
    x, y = np.array([0.1, -0.4, 0.7]), np.array([0.3, 0.2, -0.5])
    npt.assert_allclose(hcl.Sersic(radius_major_axis=True).function(x, y, R_sersic=R, **kwargs),
                        hcl.Sersic(radius_major_axis=False).function(x, y, R_sersic=R * np.sqrt(q), **kwargs),
                        rtol=1e-5)


def test_sersic_derivatives():
    # derivatives are the gradient of the profile
    profile = hcl.Sersic()
    kwargs = dict(amp=2., R_sersic=0.4, n_sersic=2., e1=0.1, e2=-0.05, center_x=0.1, center_y=-0.2)
    x, y = 0.4, 0.3
    grad_x, grad_y = jax.grad(lambda x, y: profile.function(x, y, **kwargs), argnums=(0, 1))(x, y)
    npt.assert_allclose(profile.derivatives(x, y, **kwargs), (grad_x, grad_y), rtol=1e-5)


def test_shapelets_exact_vs_interpolated():
    n_max = 4
    exact = hcl.Shapelets(n_max, interpolate=False)
    interpolated = hcl.Shapelets(n_max, interpolate=True)
    amps = np.random.default_rng(0).normal(size=exact.num_amplitudes)
    x, y = np.meshgrid(np.linspace(-1., 1., 11), np.linspace(-1., 1., 11))
    kwargs = dict(beta=0.3, center_x=0.05, center_y=-0.1, amps=amps)
    npt.assert_allclose(interpolated.function(x, y, **kwargs), exact.function(x, y, **kwargs),
                        atol=1e-4 * np.abs(amps).max())


def test_shapelets_orders():
    n_max = 4
    shapelets = hcl.Shapelets(n_max)
    assert shapelets.maximum_order == n_max
    assert shapelets.num_amplitudes == (n_max + 1) * (n_max + 2) // 2


def test_shapelets_unknown_basis():
    with pytest.raises(NotImplementedError):
        hcl.Shapelets(4, function_type='polar')


@pytest.mark.parametrize("m", [3, 4])
def test_multipole_symmetry(m):
    # the profile is invariant under a rotation by 2 pi / m about its center
    profile = Multipole()
    kwargs = dict(m=m, amp_m=0.5, phi_m=0.3, center_x=0.1, center_y=-0.2)
    r, theta = 0.7, np.linspace(0., 2 * np.pi, 7)
    x, y = 0.1 + r * np.cos(theta), -0.2 + r * np.sin(theta)
    x_rot, y_rot = 0.1 + r * np.cos(theta + 2 * np.pi / m), -0.2 + r * np.sin(theta + 2 * np.pi / m)
    npt.assert_allclose(profile.function(x_rot, y_rot, **kwargs), profile.function(x, y, **kwargs),
                        atol=1e-6)


def test_multipole_derivatives():
    # derivatives are the gradient of the profile
    profile = Multipole()
    kwargs = dict(m=4, amp_m=0.5, phi_m=0.3, center_x=0.1, center_y=-0.2)
    x, y = 0.4, 0.3
    grad_x, grad_y = jax.grad(lambda x, y: profile.function(x, y, **kwargs), argnums=(0, 1))(x, y)
    npt.assert_allclose(profile.derivatives(x, y, **kwargs), (grad_x, grad_y), rtol=1e-5)


def test_uniform():
    x = np.zeros((3, 4))
    flux = Uniform().function(x, x, amp=2.5)
    assert flux.shape == x.shape
    npt.assert_allclose(flux, 2.5)
