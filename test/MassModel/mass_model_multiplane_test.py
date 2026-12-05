# Tests of the multi-plane mass model (time delays are tested in mass_model_multiplane_timedelay_test.py)
#
# Copyright (c) 2026, herculens developers and contributors

import pytest
import numpy as np
import numpy.testing as npt
import jax.numpy as jnp
from astropy.cosmology import FlatLambdaCDM

import herculens as hcl
from herculens.MassModel import mass_model_multiplane
from herculens.MassModel.mass_model import MassModel, ZeroMassModel
from herculens.MassModel.mass_model_multiplane import MPMassModel


COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
# redshifts of 3 mass planes and the source
REDSHIFTS = [0.3, 0.6, 1.2, 2.]
KWARGS_SIE = dict(theta_E=1., e1=0.1, e2=0.05, center_x=0., center_y=0.)
KWARGS_SHEAR = dict(gamma1=0.03, gamma2=-0.02)
KWARGS_SIS = dict(theta_E=0.3, center_x=0.2, center_y=0.1)
X = jnp.array([0.7, -0.4, 0.2])
Y = jnp.array([0.5, 0.9, -1.1])


def _three_planes():
    # middle plane without mass
    mp_mass_model = MPMassModel([['SIE', 'SHEAR'], None, ['SIS']])
    kwargs = [[KWARGS_SIE, KWARGS_SHEAR], [{}], [KWARGS_SIS]]
    return mp_mass_model, kwargs


def _single_plane():
    return MPMassModel([['SIE', 'SHEAR']]), MassModel(['SIE', 'SHEAR']), [[KWARGS_SIE, KWARGS_SHEAR]]


def test_init_from_strings():
    mp_mass_model, _ = _three_planes()
    assert mp_mass_model.number_mass_planes == 3
    assert mp_mass_model.mp_profile_type_list == [['SIE', 'SHEAR'], None, ['SIS']]
    assert isinstance(mp_mass_model.mass_models[1], ZeroMassModel)
    assert mp_mass_model.has_mass == [True, False, True]
    assert mp_mass_model.indices_planes_with_mass == [0, 2]
    assert mp_mass_model.has_pixels == [False, False, False]


def test_init_from_instances():
    mass_model = MassModel([hcl.SIS()])
    mp_mass_model = MPMassModel([mass_model, None])
    assert mp_mass_model.mass_models[0] is mass_model
    assert mp_mass_model.mp_profile_type_list == [mass_model.func_list, None]


def test_init_invalid():
    with pytest.raises(ValueError):
        MPMassModel([['SIS']], deflection_scaling_convention='lenstronomy')
    with pytest.raises(ValueError):
        MPMassModel([['SIS'], MassModel(['SIS'])])


def _distances(z1, z2):
    return COSMO.angular_diameter_distance_z1z2(z1, z2).value


def test_eta_matrix_standard():
    # eta_ij = D_ij D_(i+1) / (D_j D_(i,i+1)) for j > i + 1; the other elements are 0 or 1
    mp_mass_model, _ = _three_planes()
    eta_flat, eta_full, labels = mp_mass_model.build_eta_matrix(
        COSMO, REDSHIFTS, return_matrix=True, return_labels=True)
    z = REDSHIFTS
    expected = [_distances(z[i], z[j]) * _distances(0, z[i + 1]) / (_distances(0, z[j]) * _distances(z[i], z[i + 1]))
                for i, j in [(0, 2), (0, 3), (1, 3)]]
    npt.assert_allclose(eta_flat, expected, rtol=1e-6)
    assert len(labels) == 3
    full = np.eye(4, k=1)
    full[0, 2], full[0, 3], full[1, 3] = expected
    npt.assert_allclose(eta_full, full, rtol=1e-6)
    npt.assert_allclose(mp_mass_model.eta_flat_to_matrix(eta_flat), full, rtol=1e-6)
    npt.assert_allclose(mp_mass_model.build_eta_matrix(COSMO, REDSHIFTS), eta_flat)
    npt.assert_allclose(mp_mass_model.build_eta_matrix(COSMO, REDSHIFTS, return_matrix=True)[1], full,
                        rtol=1e-6)
    eta_flat_2, labels_2 = mp_mass_model.build_eta_matrix(COSMO, REDSHIFTS, return_labels=True)
    npt.assert_allclose(eta_flat_2, eta_flat)
    assert labels_2 == labels


def test_eta_matrix_glee():
    # GLEE convention: eta_ij = D_ij / D_j for all j > i
    mp_mass_model = MPMassModel([['SIS'], ['SIS'], ['SIS']], deflection_scaling_convention='GLEE')
    eta_flat, eta_full = mp_mass_model.build_eta_matrix(COSMO, REDSHIFTS, return_matrix=True)
    z = REDSHIFTS
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    expected = [_distances(z[i], z[j]) / _distances(0, z[j]) for i, j in pairs]
    npt.assert_allclose(eta_flat, expected, rtol=1e-6)
    npt.assert_allclose(eta_full[np.triu_indices(4, k=1)], expected, rtol=1e-6)
    # labels are not implemented for this convention
    assert len(mp_mass_model.build_eta_matrix(COSMO, REDSHIFTS, return_labels=True)) == 2
    assert len(mp_mass_model.build_eta_matrix(COSMO, REDSHIFTS, return_matrix=True, return_labels=True)) == 3
    npt.assert_allclose(mp_mass_model.build_eta_matrix(COSMO, REDSHIFTS), eta_flat)


def test_eta_matrix_unsorted_redshifts():
    mp_mass_model, _ = _three_planes()
    with pytest.raises(AssertionError):
        mp_mass_model.build_eta_matrix(COSMO, [0.3, 1.2, 0.6, 2.])


def test_jax_cosmo_like_object_without_jax_cosmo(monkeypatch):
    # an object looking like a jax_cosmo cosmology raises an error when jax_cosmo is missing
    monkeypatch.setattr(mass_model_multiplane, 'jc', None)
    cosmo = type('FakeCosmology', (), {'_Omega_c': 0.25, '_workspace': None})()
    with pytest.raises(ImportError):
        mass_model_multiplane._is_jax_cosmo(cosmo)
    assert not mass_model_multiplane._is_jax_cosmo(COSMO)


def test_ray_shooting_recursion():
    # lens equation: x_j = x - sum_{i<j} eta_ij alpha_i(x_i), with eta_(i,i+1) = 1
    mp_mass_model, kwargs = _three_planes()
    eta_flat = jnp.array([0.9, 0.8, 0.95])  # eta_02, eta_03, eta_13
    xs, ys = mp_mass_model.ray_shooting(X, Y, eta_flat, kwargs)
    assert xs.shape == (4, 3)
    alpha_0 = MassModel(['SIE', 'SHEAR']).alpha(X, Y, kwargs[0])
    npt.assert_allclose((xs[1], ys[1]), (X - alpha_0[0], Y - alpha_0[1]), rtol=1e-6)
    # no mass in plane 1
    npt.assert_allclose((xs[2], ys[2]), (X - 0.9 * alpha_0[0], Y - 0.9 * alpha_0[1]), rtol=1e-6)
    alpha_2 = MassModel(['SIS']).alpha(xs[2], ys[2], kwargs[2])
    npt.assert_allclose((xs[3], ys[3]), (X - 0.8 * alpha_0[0] - alpha_2[0], Y - 0.8 * alpha_0[1] - alpha_2[1]),
                        rtol=1e-6)


def test_ray_shooting_subsets():
    mp_mass_model, kwargs = _three_planes()
    eta_flat = jnp.array([0.9, 0.8, 0.95])
    # only the first N planes
    xs, _ = mp_mass_model.ray_shooting(X, Y, eta_flat, kwargs, N=1)
    assert xs.shape == (2, 3)
    # only the k-th profile of a plane
    xs, ys = mp_mass_model.ray_shooting(X, Y, eta_flat, kwargs, k=(0, None, None))
    alpha_sie = hcl.SIE().derivatives(X, Y, **KWARGS_SIE)
    npt.assert_allclose((xs[1], ys[1]), (X - alpha_sie[0], Y - alpha_sie[1]), rtol=1e-6)


def test_single_plane_matches_mass_model():
    mp_mass_model, mass_model, kwargs = _single_plane()
    eta_flat = jnp.array([])
    xs, ys = mp_mass_model.ray_shooting(X, Y, eta_flat, kwargs)
    npt.assert_allclose((xs[1], ys[1]), mass_model.ray_shooting(X, Y, kwargs[0]), rtol=1e-6)
    # index 1 is the source plane
    npt.assert_allclose(mp_mass_model.kappa(X, Y, eta_flat, kwargs)[1], mass_model.kappa(X, Y, kwargs[0]),
                        rtol=1e-5)
    gamma1, gamma2 = mp_mass_model.gamma(X, Y, eta_flat, kwargs)
    npt.assert_allclose((gamma1[1], gamma2[1]), mass_model.gamma(X, Y, kwargs[0]), rtol=1e-5, atol=1e-7)
    npt.assert_allclose(mp_mass_model.magnification(X, Y, eta_flat, kwargs)[1],
                        mass_model.magnification(X, Y, kwargs[0]), rtol=1e-4)
    npt.assert_allclose(mp_mass_model.fermat_potential(X, Y, kwargs, eta_flat),
                        mass_model.fermat_potential(X, Y, kwargs[0]), rtol=1e-5)
    # the image plane is not lensed
    npt.assert_allclose(mp_mass_model.inverse_magnification(X, Y, eta_flat, kwargs)[0], 1.)


def test_distortion_matrix_auto_vs_direct():
    # Jacobian from automatic differentiation of the lens equation, or from the hessians of each plane
    mp_mass_model, kwargs = _three_planes()
    eta_flat = jnp.array([0.9, 0.8, 0.95])
    A_auto = mp_mass_model.A(X, Y, eta_flat, kwargs, kind='auto')
    A_direct = mp_mass_model.A(X, Y, eta_flat, kwargs, kind='direct')
    assert A_auto.shape == (4, 3, 2, 2)
    npt.assert_allclose(A_direct, A_auto, rtol=1e-5, atol=1e-6)
