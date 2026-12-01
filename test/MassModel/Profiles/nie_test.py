# Unit tests for the NIE mass profile, in particular in the circular limit (q -> 1)
# where the textbook expressions of the deflection angles are 0/0.

import pytest
import numpy as np
import numpy.testing as npt

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from herculens.MassModel.Profiles.nie import NIE, NIEMajorAxis
from herculens.MassModel.Profiles.sis import SIS


X, Y = np.meshgrid(np.linspace(-2., 2., 9), np.linspace(-1.5, 1.7, 8))
B, S = 1.2, 0.05


def _derivatives_ref(x, y, b, s, q):
    """Textbook expressions, see Keeton & Kochanek 1998."""
    psi = np.sqrt(q**2 * (s**2 + x**2) + y**2)
    sqrt_1_q2 = np.sqrt(1. - q**2)
    f_x = b / sqrt_1_q2 * np.arctan(sqrt_1_q2 * x / (psi + s))
    f_y = b / sqrt_1_q2 * np.arctanh(sqrt_1_q2 * y / (psi + q**2 * s))
    return f_x, f_y


def _derivatives_circular(x, y, b, s):
    r = np.sqrt(s**2 + x**2 + y**2)
    return b * x / (r + s), b * y / (r + s)


@pytest.mark.parametrize("q", [0.3, 0.7, 0.99, 0.9999, 0.99999])
def test_derivatives(q):
    # NOTE: q = 0.9999 is on both sides of the switch between the series expansion and the exact expression
    f_x, f_y = NIEMajorAxis().derivatives(X, Y, B, S, q)
    f_x_ref, f_y_ref = _derivatives_ref(X, Y, B, S, q)
    npt.assert_allclose(f_x, f_x_ref, rtol=1e-9, atol=1e-14)
    npt.assert_allclose(f_y, f_y_ref, rtol=1e-9, atol=1e-14)


def test_derivatives_circular():
    f_x, f_y = NIEMajorAxis().derivatives(X, Y, B, S, 1.)
    f_x_ref, f_y_ref = _derivatives_circular(X, Y, B, S)
    npt.assert_allclose(f_x, f_x_ref, rtol=1e-7)
    npt.assert_allclose(f_y, f_y_ref, rtol=1e-7)


def test_derivatives_circular_single_precision():
    # in single precision, the axis ratio is exactly 1 for small ellipticities
    x, y = jnp.asarray(X, dtype=jnp.float32), jnp.asarray(Y, dtype=jnp.float32)
    b, s, q = jnp.float32(B), jnp.float32(S), jnp.float32(1.)
    f_x, f_y = NIEMajorAxis().derivatives(x, y, b, s, q)
    assert f_x.dtype == jnp.float32
    f_x_ref, f_y_ref = _derivatives_circular(X, Y, B, S)
    npt.assert_allclose(f_x, f_x_ref, rtol=1e-5, atol=1e-6)
    npt.assert_allclose(f_y, f_y_ref, rtol=1e-5, atol=1e-6)
    f_xx, f_yy, f_xy = NIEMajorAxis().hessian(x, y, b, s, q)
    kappa = NIEMajorAxis.kappa(X, Y, B, S, 1.)
    npt.assert_allclose((f_xx + f_yy) / 2., kappa, rtol=1e-4)


@pytest.mark.parametrize("q", [0.3, 0.7, 0.99999, 1.])
def test_gradient_wrt_axis_ratio_is_finite(q):
    grad = jax.grad(lambda q_: jnp.sum(NIEMajorAxis().derivatives(X, Y, B, S, q_)[0]))(q)
    assert np.isfinite(grad)


@pytest.mark.parametrize("q", [0.3, 0.7, 0.99999])
def test_hessian(q):
    profile = NIEMajorAxis()
    f_xx, f_yy, f_xy = profile.hessian(X, Y, B, S, q)
    # the trace of the Hessian is twice the convergence
    npt.assert_allclose((f_xx + f_yy) / 2., profile.kappa(X, Y, B, S, q), rtol=1e-6)
    # comparison with central finite differences of the textbook expressions
    eps = 1e-5
    f_x_p, f_y_p = _derivatives_ref(X + eps, Y, B, S, q)
    f_x_m, f_y_m = _derivatives_ref(X - eps, Y, B, S, q)
    npt.assert_allclose(f_xx, (f_x_p - f_x_m) / (2. * eps), rtol=1e-6, atol=1e-8)
    npt.assert_allclose(f_xy, (f_y_p - f_y_m) / (2. * eps), rtol=1e-6, atol=1e-8)
    f_x_p, f_y_p = _derivatives_ref(X, Y + eps, B, S, q)
    f_x_m, f_y_m = _derivatives_ref(X, Y - eps, B, S, q)
    npt.assert_allclose(f_yy, (f_y_p - f_y_m) / (2. * eps), rtol=1e-6, atol=1e-8)
    npt.assert_allclose(f_xy, (f_x_p - f_x_m) / (2. * eps), rtol=1e-6, atol=1e-8)


def test_hessian_scalar_inputs():
    f_xx, f_yy, f_xy = NIE().hessian(0.4, -0.3, 1.2, 0.1, -0.2, 0.05)
    assert np.isfinite(f_xx) and np.isfinite(f_yy) and np.isfinite(f_xy)


def test_sis():
    theta_E = 1.2
    f_x, f_y = SIS().derivatives(X, Y, theta_E)
    r = np.hypot(X, Y)
    npt.assert_allclose(f_x, theta_E * X / r, rtol=1e-6, atol=1e-6)
    npt.assert_allclose(f_y, theta_E * Y / r, rtol=1e-6, atol=1e-6)
    f_xx, f_yy, f_xy = SIS().hessian(X, Y, theta_E)
    npt.assert_allclose(f_xx, theta_E * Y**2 / r**3, rtol=1e-6, atol=1e-6)
    npt.assert_allclose(f_yy, theta_E * X**2 / r**3, rtol=1e-6, atol=1e-6)
    npt.assert_allclose(f_xy, -theta_E * X * Y / r**3, rtol=1e-6, atol=1e-6)
