# Tests of the multi-plane light model
#
# Copyright (c) 2026, herculens developers and contributors

import pytest
import numpy as np
import numpy.testing as npt

import herculens as hcl
from herculens.LightModel.light_model import LightModel
from herculens.LightModel.light_model_multiplane import MPLightModel


KWARGS_SERSIC_1 = dict(amp=1., R_sersic=0.3, n_sersic=1., e1=0.1, e2=0., center_x=0.1, center_y=0.)
KWARGS_SERSIC_2 = dict(amp=2., R_sersic=0.4, n_sersic=2., e1=0.05, e2=0.1, center_x=0., center_y=-0.1)
# coordinates for two planes (first index is the plane)
X = np.array([[0.1, -0.3, 0.5], [0.2, 0.4, -0.6]])
Y = np.array([[0.3, 0.1, -0.2], [-0.1, 0.5, 0.2]])


def _two_planes():
    light_models = [LightModel([hcl.Sersic()]), LightModel([hcl.Sersic()])]
    kwargs_list = [[KWARGS_SERSIC_1], [KWARGS_SERSIC_2]]
    return light_models, kwargs_list


def test_init_from_profile_lists():
    mp_light_model = MPLightModel([[hcl.GaussianEllipseLight()], None])
    assert mp_light_model.number_light_planes == 2
    assert isinstance(mp_light_model.light_models[0], LightModel)
    assert mp_light_model.light_models[1] is None


def test_init_from_light_models():
    light_models, _ = _two_planes()
    mp_light_model = MPLightModel(light_models)
    assert mp_light_model.light_models == light_models
    assert mp_light_model.mp_profile_type_list == [lm.func_list for lm in light_models]


def test_init_invalid():
    with pytest.raises(ValueError):
        MPLightModel([hcl.Sersic()])


def test_properties_with_empty_plane():
    # a plane without light model gives None (or False) for each per-plane property
    light_model = LightModel([hcl.GaussianEllipseLight()])
    mp_light_model = MPLightModel([None, light_model])
    assert mp_light_model.has_light == [False, True]
    assert mp_light_model.has_pixels == [False, light_model.has_pixels]
    assert mp_light_model.pixel_is_adaptive == [False, light_model.pixel_is_adaptive]
    assert mp_light_model.pixelated_shape == [None, light_model.pixelated_shape]
    assert mp_light_model.pixelated_coordinates == [None, light_model.pixelated_coordinates]
    assert mp_light_model.pixelated_index == [None, light_model.pixelated_index]
    assert mp_light_model.pixel_grid == [None, light_model.pixel_grid]
    assert mp_light_model.pixel_grid_settings == [None, light_model.pixel_grid_settings]
    assert mp_light_model.param_name_list == [None, light_model.param_name_list]


def test_surface_brightness():
    # each plane gives the surface brightness of its own light model
    light_models, kwargs_list = _two_planes()
    mp_light_model = MPLightModel(light_models)
    flux = mp_light_model.surface_brightness(X, Y, kwargs_list, [None, None], [None, None])
    for j in range(2):
        npt.assert_allclose(flux[j], light_models[j].surface_brightness(X[j], Y[j], kwargs_list[j]),
                            rtol=1e-6)


def test_surface_brightness_with_empty_plane():
    # planes without light model are skipped
    light_models, kwargs_list = _two_planes()
    mp_light_model = MPLightModel([None, light_models[1]])
    flux = mp_light_model.surface_brightness(X, Y, [None, kwargs_list[1]], [None, None], [None, None])
    assert flux.shape == (1, X.shape[1])
    npt.assert_allclose(flux[0], light_models[1].surface_brightness(X[1], Y[1], kwargs_list[1]),
                        rtol=1e-6)


def test_spatial_derivatives():
    light_models, kwargs_list = _two_planes()
    mp_light_model = MPLightModel(light_models)
    derivs = mp_light_model.spatial_derivatives(X, Y, kwargs_list)
    for j in range(2):
        npt.assert_allclose(derivs[j], light_models[j].spatial_derivatives(X[j], Y[j], kwargs_list[j]),
                            rtol=1e-6)


def test_spatial_derivatives_with_empty_plane():
    light_models, kwargs_list = _two_planes()
    mp_light_model = MPLightModel([None, light_models[1]])
    derivs = mp_light_model.spatial_derivatives(X, Y, [None, kwargs_list[1]])
    npt.assert_allclose(derivs[0], light_models[1].spatial_derivatives(X[1], Y[1], kwargs_list[1]),
                        rtol=1e-6)


def test_k_expand():
    mp_light_model = MPLightModel(_two_planes()[0])
    assert mp_light_model.k_expand(None) == [None, None]
    assert mp_light_model.k_expand([0, None]) == [0, None]


def test_partial_helpers():
    # static helpers evaluating a single light model
    light_model, kwargs = LightModel([hcl.Sersic()]), [KWARGS_SERSIC_2]
    npt.assert_allclose(MPLightModel.partial_flux(light_model, X[0], Y[0], kwargs, None),
                        light_model.surface_brightness(X[0], Y[0], kwargs))
    npt.assert_allclose(MPLightModel.partial_spatial_derivative(light_model, X[0], Y[0], kwargs, None),
                        light_model.spatial_derivatives(X[0], Y[0], kwargs))
