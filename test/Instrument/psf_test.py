# Tests of the point spread function
#
# Copyright (c) 2026, herculens developers and contributors

import pytest
import numpy as np
import numpy.testing as npt
from scipy.signal import convolve2d

from herculens.Instrument.psf import PSF
from herculens.Util import util


FWHM, PIX_SCL = 0.3, 0.1


def _gaussian_kernel(npix, pix_scl=PIX_SCL, fwhm=FWHM):
    # analytic Gaussian on a centered grid, normalized to unit sum
    axis = (np.arange(npix) - (npix - 1) / 2.) * pix_scl
    x, y = np.meshgrid(axis, axis)
    kernel = np.exp(-(x**2 + y**2) / (2. * util.fwhm2sigma(fwhm)**2))
    return kernel / kernel.sum()


def _asymmetric_kernel():
    return np.arange(1., 10.).reshape(3, 3) / 45.


def _all_psf_types():
    return [
        PSF(psf_type='NONE'),
        PSF(psf_type='GAUSSIAN', fwhm=FWHM, pixel_size=PIX_SCL),
        PSF(psf_type='PIXEL', kernel_point_source=2. * _gaussian_kernel(11)),
        PSF(psf_type='PIXEL', kernel_point_source=2. * _gaussian_kernel(33, PIX_SCL / 3.),
            kernel_supersampling_factor=3),
    ]


@pytest.mark.parametrize("psf", _all_psf_types())
def test_kernel_normalized_and_centered(psf):
    kernel = np.asarray(psf.kernel_point_source)
    npt.assert_allclose(kernel.sum(), 1., rtol=1e-5)
    nx, ny = kernel.shape
    assert nx % 2 == 1 and ny % 2 == 1
    assert np.unravel_index(kernel.argmax(), kernel.shape) == (nx // 2, ny // 2)


def test_none_kernel():
    psf = PSF(psf_type='NONE')
    # convolving with the kernel leaves an image unchanged
    image = np.random.default_rng(0).normal(size=(6, 6))
    npt.assert_allclose(convolve2d(image, psf.kernel_point_source, mode='same'), image)
    npt.assert_allclose(psf.kernel_point_source_supersampled(3), psf.kernel_point_source)
    assert psf.kernel_supersampling_factor == 1


def test_gaussian_kernel():
    psf = PSF(psf_type='GAUSSIAN', fwhm=FWHM, pixel_size=PIX_SCL, truncation=5)
    assert psf.fwhm == FWHM
    # full width of truncation * fwhm = 15 pixels
    assert psf.kernel_point_source.shape == (15, 15)
    npt.assert_allclose(psf.kernel_point_source, _gaussian_kernel(15), atol=1e-6)


@pytest.mark.parametrize("fwhm", [0.1, 0.3, 2.])
def test_gaussian_kernel_supersampled(fwhm):
    # same angular width as the native kernel, sampled with smaller pixels
    factor = 3
    psf = PSF(psf_type='GAUSSIAN', fwhm=fwhm, pixel_size=PIX_SCL)
    kernel = psf.kernel_point_source_supersampled(factor)
    npix = len(kernel)
    assert npix % 2 == 1
    npt.assert_allclose(npix * PIX_SCL / factor, len(psf.kernel_point_source) * PIX_SCL, atol=PIX_SCL)
    npt.assert_allclose(kernel, _gaussian_kernel(npix, PIX_SCL / factor, fwhm), atol=1e-6)


def test_gaussian_set_pixel_size():
    # after changing the pixel size, all kernels are those of a PSF created with that pixel size
    psf = PSF(psf_type='GAUSSIAN', fwhm=FWHM, pixel_size=PIX_SCL, truncation=1)
    reference = PSF(psf_type='GAUSSIAN', fwhm=FWHM, pixel_size=PIX_SCL / 2., truncation=1)
    psf.kernel_point_source_supersampled(3, update_cache=True)
    psf.blurring_matrix((12, 12))
    psf.set_pixel_size(PIX_SCL / 2.)
    npt.assert_allclose(psf.kernel_point_source, reference.kernel_point_source)
    npt.assert_allclose(psf.kernel_point_source_supersampled(3),
                        reference.kernel_point_source_supersampled(3))
    npt.assert_allclose(psf.blurring_matrix((12, 12)).toarray(),
                        reference.blurring_matrix((12, 12)).toarray())


def test_pixel_set_pixel_size():
    # the kernel of a pixelated PSF does not depend on the pixel size
    psf = PSF(psf_type='PIXEL', kernel_point_source=_asymmetric_kernel(), pixel_size=PIX_SCL)
    psf.set_pixel_size(PIX_SCL / 2.)
    npt.assert_allclose(psf.kernel_point_source, _asymmetric_kernel())


@pytest.mark.parametrize("factor", [2, 3])
def test_pixel_native_supersampled_kernel(factor):
    # the supersampled kernel given by the user is returned with unit sum
    kernel_super = _gaussian_kernel(33, PIX_SCL / factor)
    psf = PSF(psf_type='PIXEL', kernel_point_source=50. * kernel_super,
              kernel_supersampling_factor=factor)
    assert psf.kernel_supersampling_factor == factor
    npt.assert_allclose(psf.kernel_point_source_supersampled(factor), kernel_super, rtol=1e-6)


@pytest.mark.parametrize("iterative", [False, True])
@pytest.mark.parametrize("factor, npix", [(2, 21), (3, 33)])
def test_pixel_resampled_kernel(factor, npix, iterative):
    # interpolated kernel: expected size, unit sum, peak at the center
    psf = PSF(psf_type='PIXEL', kernel_point_source=_gaussian_kernel(11))
    kernel = psf.kernel_point_source_supersampled(factor, iterative_supersampling=iterative)
    assert kernel.shape == (npix, npix)
    npt.assert_allclose(kernel.sum(), 1., rtol=1e-6)
    assert np.unravel_index(kernel.argmax(), kernel.shape) == (npix // 2, npix // 2)


def test_pixel_supersampled_cache():
    psf = PSF(psf_type='PIXEL', kernel_point_source=_gaussian_kernel(33, PIX_SCL / 3.),
              kernel_supersampling_factor=3)
    with pytest.warns(UserWarning):
        kernel = psf.kernel_point_source_supersampled(5, update_cache=True)
    assert psf.kernel_supersampling_factor == 5
    assert psf.kernel_point_source_supersampled(5) is kernel


def test_pixel_variance_boost_map():
    kernel = _asymmetric_kernel()
    psf = PSF(psf_type='PIXEL', kernel_point_source=kernel)
    npt.assert_allclose(psf.variance_boost_map, np.ones((3, 3)))
    psf = PSF(psf_type='PIXEL', kernel_point_source=kernel, variance_boost_map=1.5)
    npt.assert_allclose(psf.variance_boost_map, np.full((3, 3), 1.5))
    psf = PSF(psf_type='PIXEL', kernel_point_source=kernel, variance_boost_map=2. * kernel)
    npt.assert_allclose(psf.variance_boost_map, 2. * kernel)
    with pytest.raises(ValueError):
        PSF(psf_type='PIXEL', kernel_point_source=kernel, variance_boost_map=np.ones((5, 5)))


def test_blurring_matrix():
    # the matrix-vector product is the convolution with the kernel (zero padding)
    psf = PSF(psf_type='PIXEL', kernel_point_source=_asymmetric_kernel())
    image = np.random.default_rng(0).normal(size=(8, 8))
    blurred = psf.blurring_matrix(image.shape).dot(image.flatten()).reshape(image.shape)
    npt.assert_allclose(blurred, convolve2d(image, _asymmetric_kernel(), mode='same'), rtol=1e-6)
    # recomputed for another image size
    assert psf.blurring_matrix((6, 6)).shape == (36, 36)


@pytest.mark.parametrize("kwargs", [
    dict(psf_type='MOFFAT'),
    dict(psf_type='GAUSSIAN', pixel_size=PIX_SCL),  # no fwhm
    dict(psf_type='GAUSSIAN', fwhm=FWHM),  # no pixel size
    dict(psf_type='PIXEL'),  # no kernel
    dict(psf_type='PIXEL', kernel_point_source=np.ones((4, 4))),  # even size
])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        PSF(**kwargs)
