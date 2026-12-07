import unittest
import pytest
import numpy as np
import numpy.testing as npt
import jax
import jax.numpy as jnp
from jax import random

from herculens.Instrument.noise import Noise

class TestNoise(unittest.TestCase):

    def setUp(self):
        self.nx, self.ny = 10, 10
        self.exposure_time = 100.0
        self.background_rms = 0.1
        self.noise_map = np.ones((self.nx, self.ny)) * 0.2
        self.variance_boost_map = np.ones((self.nx, self.ny)) * 1.5
        self.prng_key = random.PRNGKey(0)

    def test_constructor_with_noise_map(self):
        noise = Noise(self.nx, self.ny, noise_map=self.noise_map)
        self.assertTrue(np.array_equal(noise._noise_map, self.noise_map))

    def test_constructor_with_exposure_time(self):
        noise = Noise(self.nx, self.ny, exposure_time=self.exposure_time)
        self.assertEqual(noise._exp_map, self.exposure_time)

    def test_set_data(self):
        noise = Noise(self.nx, self.ny, exposure_time=self.exposure_time)
        data = np.random.rand(self.nx, self.ny)
        noise.set_data(data)
        self.assertTrue(np.array_equal(noise._data, data))

    def test_compute_noise_map_from_model(self):
        noise = Noise(self.nx, self.ny, background_rms=self.background_rms,
                       exposure_time=self.exposure_time)
        model = jnp.ones((self.nx, self.ny))
        noise.compute_noise_map_from_model(model)
        self.assertIsNotNone(noise._noise_map)
        model = jnp.ones((self.nx, self.ny))
        noise.compute_noise_map_from_model(model)  # calling it a second time to reset cached C_D matrix
        self.assertIsNotNone(noise._noise_map)

    def test_realisation(self):
        noise = Noise(self.nx, self.ny, exposure_time=self.exposure_time, background_rms=self.background_rms)
        model = jnp.ones((self.nx, self.ny))
        realisation = noise.realisation(model, self.prng_key)
        self.assertEqual(realisation.shape, (self.nx, self.ny))

    def test_variance_boost_map_property(self):
        noise = Noise(self.nx, self.ny, exposure_time=self.exposure_time)
        noise.variance_boost_map = self.variance_boost_map
        self.assertTrue(np.array_equal(noise.variance_boost_map, self.variance_boost_map))

    def test_background_rms_property(self):
        noise = Noise(self.nx, self.ny, exposure_time=self.exposure_time, background_rms=self.background_rms)
        self.assertEqual(noise.background_rms, self.background_rms)

    def test_exposure_map_property(self):
        noise = Noise(self.nx, self.ny, exposure_time=self.exposure_time)
        self.assertEqual(noise.exposure_map, self.exposure_time)

    def test_C_D_property(self):
        noise = Noise(self.nx, self.ny, noise_map=self.noise_map)
        self.assertTrue(np.array_equal(noise.C_D, self.noise_map**2))

    def test_C_D_model(self):
        noise = Noise(self.nx, self.ny, exposure_time=self.exposure_time, background_rms=self.background_rms)
        model = jnp.ones((self.nx, self.ny))
        c_d_model = noise.C_D_model(model)
        self.assertEqual(c_d_model.shape, (self.nx, self.ny))
        noise.set_data(model)
        c_d_model = noise.C_D_model(model)
        self.assertEqual(c_d_model.shape, (self.nx, self.ny))

    def test_total_variance(self):
        flux = jnp.ones((self.nx, self.ny))
        variance = Noise.total_variance(flux, self.background_rms, self.exposure_time)
        self.assertEqual(variance.shape, (self.nx, self.ny))
        variance = Noise.total_variance(flux, self.background_rms, None)
        self.assertTrue(np.allclose(variance, np.full_like(flux, self.background_rms**2)))

    def test_constructor_raising_errors(self):
        with self.assertRaises(ValueError):
            noise = Noise(self.nx, self.ny, exposure_time=None, noise_map=None)

    def test_constructor_negative_exp_time(self):
        noise = Noise(self.nx, self.ny, exposure_time=-1, noise_map=None)
        noise = Noise(self.nx, self.ny, exposure_time=-1*np.ones((self.nx, self.ny)), noise_map=None)

    def test_realisation_with_missing_exposure_map(self):
        model = np.ones((10, 10))
        add_background = True
        add_object = True
        noise = Noise(self.nx, self.ny, exposure_time=None, background_rms=self.background_rms, noise_map=self.noise_map)
        with self.assertRaises(ValueError):
            noise.realisation(model, self.prng_key, add_background, add_object)

    def test_realisation_with_missing_background_rms(self):
        model = np.ones((10, 10))
        add_background = True
        add_object = True
        noise = Noise(self.nx, self.ny, background_rms=None, exposure_time=self.exposure_time, noise_map=None)
        with self.assertRaises(ValueError):
            noise.realisation(model, self.prng_key, add_background, add_object)

    def test_C_D_with_missing_data(self):
        model = np.ones((10, 10))
        noise = Noise(self.nx, self.ny, exposure_time=self.exposure_time, background_rms=self.background_rms, noise_map=None)
        with self.assertRaises(ValueError):
            noise.C_D


# settings used in the tests below: variance = BKG_RMS**2 + max(0, flux) / EXP_TIME
N, BKG_RMS, EXP_TIME = 5, 0.1, 100.


def _flux():
    # includes negative values, which do not contribute shot noise
    return np.linspace(-1., 5., N**2).reshape(N, N)


def _variance(flux, background_rms=BKG_RMS, exposure=EXP_TIME):
    return background_rms**2 + np.maximum(0., flux) / exposure


@pytest.mark.parametrize("exposure", [100, 100., np.float32(100.), np.full((N, N), 100),
                                      np.linspace(50., 150., N**2).reshape(N, N),
                                      jnp.full((N, N), 100.)])
def test_variance_from_model(exposure):
    noise = Noise(N, N, exposure_time=exposure, background_rms=BKG_RMS)
    expected = _variance(_flux(), exposure=np.asarray(exposure))
    npt.assert_allclose(noise.C_D_model(_flux()), expected, rtol=1e-5)
    noise.set_data(_flux())
    npt.assert_allclose(noise.C_D, expected, rtol=1e-5)


def test_exposure_map_not_modified():
    # non-positive exposure times are replaced internally, not in the user's array
    exposure = np.array([[0., 100.], [-1., 50.]])
    noise = Noise(2, 2, exposure_time=exposure, background_rms=BKG_RMS)
    npt.assert_allclose(noise.exposure_map, [[1e-10, 100.], [1e-10, 50.]])
    npt.assert_allclose(exposure, [[0., 100.], [-1., 50.]])


def test_variance_from_noise_map():
    # a fixed noise map is used whatever the model, unless the variance is recomputed
    noise = Noise(N, N, noise_map=np.full((N, N), 0.2), exposure_time=EXP_TIME, background_rms=BKG_RMS)
    npt.assert_allclose(noise.C_D_model(_flux()), 0.2**2, rtol=1e-5)
    npt.assert_allclose(noise.C_D_model(_flux(), force_recompute=True), _variance(_flux()), rtol=1e-5)


def test_variance_with_background_rms_parameter():
    noise = Noise(N, N, exposure_time=EXP_TIME, verbose=True)
    npt.assert_allclose(noise.C_D_model(_flux(), background_rms=0.3),
                        _variance(_flux(), background_rms=0.3), rtol=1e-5)
    # a value passed as argument replaces the value given to the constructor
    noise = Noise(N, N, exposure_time=EXP_TIME, background_rms=BKG_RMS)
    npt.assert_allclose(noise.C_D_model(_flux(), background_rms=0.3),
                        _variance(_flux(), background_rms=0.3), rtol=1e-5)


def test_variance_derivative():
    # d(variance) / d(background_rms) = 2 * background_rms, through a jitted function
    noise = Noise(N, N, exposure_time=EXP_TIME, verbose=False)
    total = jax.jit(lambda rms: jnp.sum(noise.C_D_model(_flux(), background_rms=rms)))
    npt.assert_allclose(jax.grad(total)(0.3), 2 * 0.3 * N**2, rtol=1e-5)


def test_variance_boost_map():
    # boost maps multiply the variance exactly once
    boost = np.full((N, N), 2.)
    noise = Noise(N, N, exposure_time=EXP_TIME, background_rms=BKG_RMS, variance_boost_map=boost)
    expected = 2. * _variance(_flux())
    npt.assert_allclose(noise.C_D_model(_flux()), expected, rtol=1e-5)
    npt.assert_allclose(noise.C_D_model(_flux(), boost_map=3.), 3. * expected, rtol=1e-5)
    noise.set_data(_flux())
    npt.assert_allclose(noise.C_D, expected, rtol=1e-5)
    noise.compute_noise_map_from_model(_flux())
    npt.assert_allclose(noise.C_D_model(_flux()), expected, rtol=1e-5)
    npt.assert_allclose(noise.C_D, expected, rtol=1e-5)


def test_variance_boost_map_update():
    # a new boost map applies to the next evaluations
    noise = Noise(N, N, exposure_time=EXP_TIME, background_rms=BKG_RMS)
    noise.set_data(_flux())
    noise.C_D, noise.C_D_model(_flux())
    noise.variance_boost_map = np.full((N, N), 2.)
    npt.assert_allclose(noise.C_D_model(_flux()), 2. * _variance(_flux()), rtol=1e-5)
    npt.assert_allclose(noise.C_D, 2. * _variance(_flux()), rtol=1e-5)


@pytest.mark.parametrize("as_jax_array", [True, False])
def test_noise_map_from_model(as_jax_array):
    # once computed from a model, the noise map no longer depends on the model
    noise = Noise(N, N, exposure_time=EXP_TIME, background_rms=BKG_RMS)
    noise.C_D_model(_flux())
    noise.compute_noise_map_from_model(_flux(), as_jax_array=as_jax_array)
    npt.assert_allclose(noise.C_D_model(100. * _flux()), _variance(_flux()), rtol=1e-5)
    npt.assert_allclose(noise.C_D, _variance(_flux()), rtol=1e-5)


def test_noise_map_from_model_replaces_noise_map():
    noise = Noise(N, N, noise_map=np.full((N, N), 0.2), exposure_time=EXP_TIME, background_rms=BKG_RMS)
    noise.C_D, noise.C_D_model(_flux())
    with pytest.warns(UserWarning):
        noise.compute_noise_map_from_model(_flux())
    npt.assert_allclose(noise.C_D_model(_flux()), _variance(_flux()), rtol=1e-5)
    npt.assert_allclose(noise.C_D, _variance(_flux()), rtol=1e-5)


def test_noise_map_from_model_without_exposure():
    noise = Noise(N, N, noise_map=np.full((N, N), 0.2), background_rms=BKG_RMS)
    with pytest.raises(ValueError):
        noise.compute_noise_map_from_model(_flux())


@pytest.mark.parametrize("background, poisson", [(True, False), (False, True), (True, True)])
def test_realisation_variance(background, poisson):
    # sample variance over a large uniform image
    n, flux = 400, 4.
    noise = Noise(n, n, exposure_time=EXP_TIME, background_rms=BKG_RMS)
    realisation = noise.realisation(np.full((n, n), flux), random.PRNGKey(0),
                                    add_background=background, add_poisson_model=poisson)
    expected = background * BKG_RMS**2 + poisson * flux / EXP_TIME
    npt.assert_allclose(np.var(realisation), expected, rtol=0.02)
    npt.assert_allclose(np.mean(realisation), 0., atol=5. * np.sqrt(expected) / n)


def test_background_rms_from_noise_map():
    # without a background value, the median of the noise map is used
    noise = Noise(N, N, noise_map=np.arange(1., N**2 + 1.).reshape(N, N))
    assert noise.background_rms == (N**2 + 1) / 2.


def test_invalid_noise_map():
    with pytest.raises(AssertionError):
        Noise(N, N, noise_map=np.ones((N, N + 1)))
    with pytest.raises(AssertionError):
        Noise(N, N, noise_map=np.zeros((N, N)))
    with pytest.raises(AssertionError):
        Noise(N, N, exposure_time=EXP_TIME, verbose=False).set_data(np.ones((N, N + 1)))


if __name__ == '__main__':
    pytest.main()
