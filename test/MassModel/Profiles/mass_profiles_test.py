# Tests of the analytical mass profiles, in default (single) precision
#
# Copyright (c) 2026, herculens developers and contributors

import pytest
import numpy as np
import numpy.testing as npt
import jax
import jax.numpy as jnp
try:
    from jax import enable_x64  # recent jax
except ImportError:  # older jax (e.g. 0.7.0, the oldest supported version)
    from jax.experimental import enable_x64

import herculens as hcl
from herculens.MassModel.Profiles.gaussian_potential import Gaussian
from herculens.MassModel.Profiles.multipole import Multipole
from herculens.MassModel.Profiles.nie import NIEMajorAxis
from herculens.MassModel.Profiles.zero_mass import ZeroMass
from herculens.MassModel.profile_mapping import STRING_MAPPING
from herculens.Util import param_util


# (profile, keyword arguments); round profiles are included as q = 1 is a special case
CASES = {
    'EPL': (hcl.EPL(), dict(theta_E=1.1, gamma=2.2, e1=0.1, e2=-0.05, center_x=0.1, center_y=-0.1)),
    'EPL real': (hcl.EPL(no_complex_numbers=True),
                    dict(theta_E=1.1, gamma=2.2, e1=0.1, e2=-0.05, center_x=0.1, center_y=-0.1)),
    'EPL round': (hcl.EPL(), dict(theta_E=1.1, gamma=1.8, e1=0., e2=0., center_x=0.1, center_y=-0.1)),
    'NIE': (hcl.NIE(), dict(theta_E=1.1, e1=0.1, e2=-0.05, r_core=0.1, center_x=0.1, center_y=-0.1)),
    'NIE round': (hcl.NIE(), dict(theta_E=1.1, e1=0., e2=0., r_core=0.1, center_x=0.1, center_y=-0.1)),
    'SIE': (hcl.SIE(), dict(theta_E=1.1, e1=0.1, e2=-0.05, center_x=0.1, center_y=-0.1)),
    'SIE round': (hcl.SIE(), dict(theta_E=1.1, e1=0., e2=0., center_x=0.1, center_y=-0.1)),
    'SIE (EPL)': (hcl.SIE(backend_profile='EPL'), dict(theta_E=1.1, e1=0.1, e2=-0.05, center_x=0.1, center_y=-0.1)),
    'SIS': (hcl.SIS(), dict(theta_E=1.1, center_x=0.1, center_y=-0.1)),
    'PIEMD': (hcl.PIEMD(), dict(theta_E=1.1, r_core=0.2, q=0.8, phi=0.3, center_x=0.1, center_y=-0.1)),
    'PIEMD round': (hcl.PIEMD(), dict(theta_E=1.1, r_core=0.2, q=1., phi=0.3, center_x=0.1, center_y=-0.1)),
    'DPIE': (hcl.DPIE(), dict(theta_E=1.1, r_core=0.2, r_trunc=5., q=0.8, phi=0.3, center_x=0.1, center_y=-0.1)),
    'GAUSSIAN': (Gaussian(), dict(amp=1., sigma_x=0.5, sigma_y=0.7, center_x=0.1, center_y=-0.1)),
    'CONVERGENCE': (hcl.Convergence(), dict(kappa=0.1, ra_0=0.1, dec_0=-0.1)),
    'POINT_MASS': (hcl.PointMass(), dict(theta_E=1.1, center_x=0.1, center_y=-0.1)),
    'SHEAR': (hcl.Shear(), dict(gamma1=0.03, gamma2=-0.02, ra_0=0.1, dec_0=-0.1)),
    'SHEAR_GAMMA_PSI': (hcl.ShearGammaPsi(), dict(gamma_ext=0.03, psi_ext=0.4, ra_0=0.1, dec_0=-0.1)),
    'MULTIPOLE': (Multipole(), dict(m=4, a_m=0.05, phi_m=0.2, center_x=0.1, center_y=-0.1)),
}

X = np.array([0.63, -0.8, 1.7, 0.1], dtype=np.float32)
Y = np.array([0.41, 0.3, -1.2, -0.6], dtype=np.float32)


@pytest.fixture(autouse=True)
def single_precision():
    """Run every test of this module in single precision (float32, JAX's default).

    Some numerical issues only appear in float32 (e.g. the circular limit of the NIE, or
    finite-difference steps below float32 resolution), so these tests must not run in float64.
    Several other test modules enable float64 globally at import (``jax_enable_x64``), which
    would otherwise make the precision used here depend on the order in which modules are
    collected. The previous setting is restored after each test.
    """
    with enable_x64(False):
        yield


def test_single_precision():
    assert hcl.SIS().derivatives(X, Y, theta_E=1.)[0].dtype == np.float32


def _gradient(func, x, y):
    # element-wise gradient of a function evaluated element-wise
    return jax.grad(lambda x, y: jnp.sum(func(x, y)), argnums=(0, 1))(x, y)


@pytest.mark.parametrize("name", list(CASES.keys()))
def test_derivatives_are_gradient_of_potential(name):
    profile, kwargs = CASES[name]
    grad_x, grad_y = _gradient(lambda x, y: profile.function(x, y, **kwargs), X, Y)
    f_x, f_y = profile.derivatives(X, Y, **kwargs)
    assert np.all(np.isfinite([f_x, f_y, grad_x, grad_y]))
    npt.assert_allclose(f_x, grad_x, rtol=1e-4, atol=1e-6)
    npt.assert_allclose(f_y, grad_y, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("name", list(CASES.keys()))
def test_hessian_is_jacobian_of_derivatives(name):
    profile, kwargs = CASES[name]
    f_xx, f_xy = _gradient(lambda x, y: profile.derivatives(x, y, **kwargs)[0], X, Y)
    f_yx, f_yy = _gradient(lambda x, y: profile.derivatives(x, y, **kwargs)[1], X, Y)
    hessian = np.broadcast_arrays(X, *profile.hessian(X, Y, **kwargs))[1:]
    assert np.all(np.isfinite(hessian))
    npt.assert_allclose(hessian, (f_xx, f_yy, f_xy), rtol=1e-4, atol=1e-6)
    npt.assert_allclose(f_yx, f_xy, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("name", list(CASES.keys()))
def test_jit(name):
    profile, kwargs = CASES[name]
    for method in ('function', 'derivatives', 'hessian'):
        func = getattr(profile, method)
        npt.assert_allclose(jax.jit(lambda x, y: func(x, y, **kwargs))(X, Y), func(X, Y, **kwargs),
                            rtol=1e-5, atol=1e-6)


def test_sis():
    # deflection of amplitude theta_E, pointing away from the center
    theta_E = 1.1
    f_x, f_y = hcl.SIS().derivatives(X, Y, theta_E=theta_E, center_x=0.1, center_y=-0.1)
    npt.assert_allclose(np.hypot(f_x, f_y), theta_E, rtol=1e-6)
    npt.assert_allclose(f_x / f_y, (X - 0.1) / (Y + 0.1), rtol=1e-5)
    # finite deflection at the center
    assert np.all(np.isfinite(hcl.SIS().derivatives(0., 0., theta_E=theta_E)))


@pytest.mark.parametrize("profile", [hcl.SIS(), hcl.SIE()])
def test_isothermal_mass_and_density(profile):
    # mean convergence within the Einstein radius is 1
    theta_E, r = 1.3, 0.8
    kwargs = dict(e1=0., e2=0.) if isinstance(profile, hcl.SIE) else {}
    npt.assert_allclose(profile.mass_2d_lens(theta_E, theta_E, **kwargs), np.pi * theta_E**2)
    # projected density = convergence = theta_E / (2 r)
    rho0 = profile.theta2rho(theta_E)
    npt.assert_allclose(profile.density_2d(r, 0., rho0, **kwargs), theta_E / (2 * r))
    npt.assert_allclose(profile.mass_2d(r, rho0, **kwargs), profile.mass_2d_lens(r, theta_E, **kwargs))
    # d M_3d / dr = 4 pi r^2 rho(r)
    npt.assert_allclose(profile.mass_3d_lens(r, theta_E, **kwargs) / r,
                        4 * np.pi * r**2 * profile.density_lens(r, theta_E, **kwargs))
    npt.assert_allclose(profile.mass_3d(r, rho0, **kwargs), profile.mass_3d_lens(r, theta_E, **kwargs))
    npt.assert_allclose(profile.density(r, rho0, **kwargs), profile.density_lens(r, theta_E, **kwargs))
    npt.assert_allclose(profile.grav_pot(r, 0., rho0, **kwargs), profile.mass_3d(r, rho0, **kwargs) / r)


def test_sie_backends():
    kwargs = dict(theta_E=1.1, e1=0.1, e2=-0.05, center_x=0.1, center_y=-0.1)
    for method in ('function', 'derivatives', 'hessian'):
        npt.assert_allclose(getattr(hcl.SIE(backend_profile='NIE'), method)(X, Y, **kwargs),
                            getattr(hcl.SIE(backend_profile='EPL'), method)(X, Y, **kwargs),
                            rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError):
        hcl.SIE(backend_profile='SIS')


def test_round_profiles_match_sis():
    # all isothermal profiles reduce to the SIS when round and without core
    kwargs = dict(theta_E=1.1, center_x=0.1, center_y=-0.1)
    for profile, extra in [(hcl.SIE(), dict(e1=0., e2=0.)), (hcl.NIE(), dict(e1=0., e2=0., r_core=0.)),
                           (hcl.EPL(), dict(e1=0., e2=0., gamma=2.))]:
        npt.assert_allclose(profile.derivatives(X, Y, **kwargs, **extra),
                            hcl.SIS().derivatives(X, Y, **kwargs), rtol=1e-5)


def test_nie_major_axis_convergence():
    # kappa is half the trace of the hessian
    nie = NIEMajorAxis()
    f_xx, f_yy, _ = nie.hessian(X, Y, b=1.1, s=0.1, q=0.7)
    npt.assert_allclose(nie.kappa(X, Y, b=1.1, s=0.1, q=0.7), (f_xx + f_yy) / 2., rtol=1e-4)


def test_zero_mass():
    profile = ZeroMass()
    npt.assert_allclose(profile.function(X, Y), 0.)
    npt.assert_allclose(profile.derivatives(X, Y), 0.)
    npt.assert_allclose(profile.hessian(X, Y), 0.)
    # can be passed to a jitted function
    npt.assert_allclose(jax.jit(lambda p: p.function(X, Y))(profile), 0.)


def test_point_mass():
    # deflection theta_E^2 / r
    f_x, f_y = hcl.PointMass().derivatives(X, Y, theta_E=1.1)
    npt.assert_allclose(np.hypot(f_x, f_y), 1.1**2 / np.hypot(X, Y), rtol=1e-6)


def test_convergence():
    f_x, f_y = hcl.Convergence().derivatives(X, Y, kappa=0.2)
    npt.assert_allclose((f_x, f_y), (0.2 * X, 0.2 * Y), rtol=1e-6)
    npt.assert_allclose(hcl.Convergence().hessian(X, Y, kappa=0.2), (0.2, 0.2, 0.))


def test_shear_parametrizations():
    gamma_ext, psi_ext = 0.05, 0.4
    gamma1, gamma2 = param_util.shear_polar2cartesian(psi_ext, gamma_ext)
    for method in ('function', 'derivatives', 'hessian'):
        npt.assert_allclose(getattr(hcl.ShearGammaPsi(), method)(X, Y, gamma_ext, psi_ext),
                            getattr(hcl.Shear(), method)(X, Y, gamma1, gamma2), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("profile", [hcl.PIEMD(scale_flag=False), hcl.DPIE(scale_flag=False)])
def test_pytree_roundtrip(profile):
    # the profile can be passed as an argument to a jitted function
    kwargs = dict(theta_E=1.1, r_core=0.2, q=0.8, phi=0.3)
    if isinstance(profile, hcl.DPIE):
        kwargs['r_trunc'] = 5.
    leaves, treedef = jax.tree_util.tree_flatten(profile)
    copy = jax.tree_util.tree_unflatten(treedef, leaves)
    npt.assert_allclose(copy.derivatives(X, Y, **kwargs), profile.derivatives(X, Y, **kwargs))
    npt.assert_allclose(jax.jit(lambda p: p.derivatives(X, Y, **kwargs))(profile),
                        profile.derivatives(X, Y, **kwargs), rtol=1e-6)


@pytest.mark.parametrize("name", [n for n in STRING_MAPPING if not n.startswith('PIXELATED')])
def test_default_parameter_bounds(name):
    profile = STRING_MAPPING[name]
    assert set(profile.lower_limit_default) == set(profile.param_names)
    assert set(profile.upper_limit_default) == set(profile.param_names)
    for key in profile.param_names:
        assert profile.lower_limit_default[key] < profile.upper_limit_default[key], key
