# Unit tests for the CorrelatedField class, with and without the exponential non-linearity.

import pytest
import numpy as np
import numpy.testing as npt

import jax
jax.config.update("jax_enable_x64", True)

pytest.importorskip("herculens.Util.jifty_util")  # requires nifty.re (or nifty8.re)

import herculens as hcl
from herculens.Util import jifty_util
from herculens.GenericModel.correlated_field import CorrelatedField


NUM_PIX = 16


def _correlated_field(exponentiate, cropped_border_size=0):
    light_model = hcl.LightModel(
        [hcl.PixelatedLight(interpolation_type='fast_bilinear')],
        kwargs_pixelated={'num_pixels': NUM_PIX},
    )
    return CorrelatedField(
        "source",
        light_model,
        cropped_border_size=cropped_border_size,
        exponentiate=exponentiate,
    )


def _random_params(field, seed=0):
    return jifty_util.jft.random_like(jax.random.PRNGKey(seed), field.nifty_model.domain)


@pytest.mark.parametrize("exponentiate", [True, False])
@pytest.mark.parametrize("cropped_border_size", [0, 2])
def test_model_shape(exponentiate, cropped_border_size):
    field = _correlated_field(exponentiate, cropped_border_size)
    model = field.model(_random_params(field))
    assert model.shape == (NUM_PIX, NUM_PIX)
    assert np.all(np.isfinite(model))


@pytest.mark.parametrize("exponentiate", [True, False])
def test_nifty_model_returns_dict(exponentiate):
    field = _correlated_field(exponentiate)
    output = field.nifty_model(_random_params(field))
    assert list(output.keys()) == ["source"]


@pytest.mark.parametrize("cropped_border_size", [0, 2])
def test_exponentiate_is_exp_of_linear_field(cropped_border_size):
    field_exp = _correlated_field(True, cropped_border_size)
    field_lin = _correlated_field(False, cropped_border_size)
    params = _random_params(field_exp)
    model_exp = field_exp.model(params)
    model_lin = field_lin.model(params)
    assert np.all(model_exp > 0.)
    assert np.any(model_lin < 0.)  # a linear field is not restricted to positive values
    npt.assert_allclose(model_exp, np.exp(model_lin), rtol=1e-10)
