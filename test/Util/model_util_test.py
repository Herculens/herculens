# This file provides unit tests for functions in herculens.Util.model_util.py.

import pytest
import numpy as np

import herculens as hcl
import herculens.Util.model_util as mut


# Create pytest ficture to define a LensImage instance
@pytest.fixture
def lens_image():
    # Create an instance of the LensImage class
    lens_image = hcl.LensImage(
        hcl.PixelGrid(nx=8, ny=8),
        hcl.PSF(psf_type='GAUSSIAN', fwhm=0.2, pixel_size=0.1),
        noise_class=hcl.Noise(nx=8, ny=8, noise_map=np.ones((8, 8))),
        lens_mass_model_class=hcl.MassModel([hcl.EPL(), hcl.Shear()]),
        source_model_class=hcl.LightModel(
            hcl.PixelatedLight(), 
            kwargs_pixelated={'num_pixels': 12},
        ),
    )
    return lens_image

@pytest.fixture
def kwargs_model():
    # Returns the full dictionary of model parameters consistent 
    # with the LensImage model defined above
    return {
        'kwargs_lens': [
            {'theta_E': 1.0, 'gamma': 2., 'center_x': 0.0, 'center_y': 0.0, 'e1': 0.0, 'e2': 0.0},
            {'gamma1': 0.05, 'gamma2': 0.0},
        ],
        'kwargs_source': [
            {'pixels': np.random.randn(12, 12)}
        ],
    }

def test_critical_lines_caustics(lens_image, kwargs_model):
    # Call the tested function
    critical_lines, caustics, centers = mut.critical_lines_caustics(
        lens_image, 
        kwargs_model['kwargs_lens'],
        return_lens_centers=True,
    )
    # Test that the critical lines and caustics have the correct shape
    assert np.array(critical_lines).ndim == 3
    assert np.array(caustics).ndim == 3
    # Check that the returned centers are consistent with the input kwargs_lens
    assert np.allclose(np.array(centers), np.array([(kw['center_x'], kw['center_y']) for kw in kwargs_model['kwargs_lens'] if 'center_x' in kw]))

def test_shear_deflection_field(lens_image, kwargs_model):
    # Call the tested function
    num_pixels = 15
    x, y, gx, gy = mut.shear_deflection_field(
        lens_image, 
        kwargs_model['kwargs_lens'],
        num_pixels=num_pixels
    )
    # Test that the deflection field has the correct shape
    assert x.shape == (num_pixels, num_pixels)
    assert y.shape == (num_pixels, num_pixels)
    assert gx.shape == (num_pixels, num_pixels)
    assert gy.shape == (num_pixels, num_pixels)

def test_mask_from_source_area(lens_image, kwargs_model):
    mask = mut.mask_from_source_area(lens_image, kwargs_model)
    assert mask.shape == (8, 8)
    # Test that the mask contains only 0s or 1s
    assert np.all(np.isin(mask, [0, 1]))

def test_mask_from_lensed_source(lens_image, kwargs_model):
    mask, binary_source = mut.mask_from_lensed_source(lens_image, kwargs_model)
    assert mask.shape == (8, 8)
    # Test that the mask contains only 0s or 1s
    assert np.all(np.isin(mask, [0, 1]))
    # Same for the binary source
    assert np.all(np.isin(binary_source, [0, 1]))

def test_pixelated_region_from_sersic():
    # Create some fake parameters for a SersicElliptic profile
    kwargs_sersic = {
        'amp': 1.0,
        'R_sersic': 0.5,
        'n_sersic': 4.0,
        'center_x': 0.0,
        'center_y': 0.0,
        'e1': 0.3,
        'e2': -0.1,
    }
    # Call the tested function
    kwargs_pixel_grid = mut.pixelated_region_from_sersic(
        kwargs_sersic, force_square=True,
    )
    # Check that the PixelGrid kwargs represent a square region
    assert kwargs_pixel_grid['grid_shape'][0] == kwargs_pixel_grid['grid_shape'][1]
    # Check that the region is at the same position as the Sersic
    assert np.allclose(
        kwargs_pixel_grid['grid_center'], 
        (kwargs_sersic['center_x'], kwargs_sersic['center_y']),
    )
    # Same when not forcing a square region
    kwargs_pixel_grid = mut.pixelated_region_from_sersic(
        kwargs_sersic, force_square=False,
        min_width=0.1, min_height=0.1,
    )
    assert kwargs_pixel_grid['grid_shape'][0] != kwargs_pixel_grid['grid_shape'][1]
    # Now we test with a non-elliptical Sersic profile (i.e. does not contain e1, e2)
    kwargs_sersic_spherical1 = {
        'amp': 1.0,
        'R_sersic': 0.5,
        'n_sersic': 4.0,
        'center_x': 0.0,
        'center_y': 0.0,
    }
    # We also define other kwargs which contain e1 and e2 but that are zeros
    kwargs_sersic_spherical2 = {
        'amp': 1.0,
        'R_sersic': 0.5,
        'n_sersic': 4.0,
        'center_x': 0.0,
        'center_y': 0.0,
        'e1': 0.0,
        'e2': 0.0,
    }
    # Test that the output of the tested function is the same for both cases
    kwargs_pixel_grid1 = mut.pixelated_region_from_sersic(
        kwargs_sersic_spherical1, force_square=True,
    )
    kwargs_pixel_grid2 = mut.pixelated_region_from_sersic(
        kwargs_sersic_spherical2, force_square=True,
    )
    assert kwargs_pixel_grid1 == kwargs_pixel_grid2

# def test_pixelated_region_from_arc_mask(lens_image, kwargs_model):
#     # Define a fake arc mask image
#     arc_mask = np.zeros((10, 10))
#     arc_mask[2:8, 3:7] = 1
#     # Call the tested function
#     kwargs_pixel_grid = mut.pixelated_region_from_arc_mask(
#         arc_mask, lens_image.Grid, 
#         lens_image.MassModel, kwargs_model['kwargs_lens'],
#     )
#     # Test that the resulting grid settings make senses
#     assert kwargs_pixel_grid['grid_shape'][0] == 6
#     assert kwargs_pixel_grid['grid_shape'][1] == 4

def test_draw_samples_from_covariance():
    # Define a mean and covariance matrix
    mean = np.array([0.0, 0.0])
    cov = np.array([[1.0, 0.5], [0.5, 1.0]])
    # Call the tested function
    num_samples = 2_000
    samples = mut.draw_samples_from_covariance(mean, cov, num_samples=num_samples, seed=3265)
    # Test that the samples have the correct shape
    assert samples.shape == (num_samples, 2)
    # Test that the samples have the correct covariance
    assert np.allclose(np.cov(samples.T), cov, rtol=1e-1)


def _source_plane_mask_bruteforce(lens_image, kwargs_lens, alpha, source_arc_mask=None):
    """Reference: the original brute-force version of source_plane_mask_from_arc_mask,
    which tests every source pixel against every kept Delaunay triangle."""
    from scipy.spatial import Delaunay
    arc_mask = np.array(lens_image.source_arc_mask if source_arc_mask is None else source_arc_mask).astype(bool)
    x_img, y_img = lens_image.Grid.pixel_coordinates
    beta_x, beta_y = lens_image.MassModel.ray_shooting(x_img[arc_mask], y_img[arc_mask], kwargs_lens)
    pts = np.column_stack([np.array(beta_x), np.array(beta_y)])
    simplices = Delaunay(pts).simplices
    A, B, C = pts[simplices[:, 0]], pts[simplices[:, 1]], pts[simplices[:, 2]]
    a = np.linalg.norm(B - C, axis=1)
    b = np.linalg.norm(A - C, axis=1)
    c = np.linalg.norm(A - B, axis=1)
    s = (a + b + c) / 2.0
    area = np.sqrt(np.maximum(s * (s - a) * (s - b) * (s - c), 0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        circumradius = np.where(area > 0, (a * b * c) / (4.0 * area), np.inf)
    tri_pts = pts[simplices[circumradius <= alpha]]           # (K, 3, 2)
    x_src, y_src, _ = lens_image.get_source_coordinates(kwargs_lens)
    test_pts = np.column_stack([np.array(x_src).ravel(), np.array(y_src).ravel()])
    v0 = tri_pts[:, 2] - tri_pts[:, 0]                        # (K, 2)
    v1 = tri_pts[:, 1] - tri_pts[:, 0]
    v2 = test_pts[:, None, :] - tri_pts[None, :, 0]           # (P, K, 2)
    dot00, dot01, dot11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    dot02, dot12 = (v2 * v0[None]).sum(-1), (v2 * v1[None]).sum(-1)
    denom = dot00 * dot11 - dot01**2
    inv = np.where(np.abs(denom) > 1e-30, 1.0 / np.maximum(np.abs(denom), 1e-30), 0.0)
    u = (dot11[None] * dot02 - dot01[None] * dot12) * inv[None]
    v = (dot00[None] * dot12 - dot01[None] * dot02) * inv[None]
    inside = ((u >= 0) & (v >= 0) & (u + v <= 1)).any(axis=1)
    return inside.reshape(np.array(x_src).shape)


def test_source_plane_mask_from_arc_mask():
    # Lens with an annular arc mask and a pixelated source on an adaptive grid
    npix, pix_scl, num_pix_src = 40, 0.1, 30
    pixel_grid = hcl.PixelGrid(nx=npix, ny=npix, ra_at_xy_0=-(npix - 1) / 2 * pix_scl,
                               dec_at_xy_0=-(npix - 1) / 2 * pix_scl, transform_pix2angle=pix_scl * np.eye(2))
    x, y = pixel_grid.pixel_coordinates
    r = np.hypot(x, y)
    arc_mask = (r > 0.7) & (r < 1.4) & (x > -1.2)  # asymmetric annulus
    lens_image = hcl.LensImage(
        pixel_grid,
        hcl.PSF(psf_type='GAUSSIAN', fwhm=0.2, pixel_size=pix_scl),
        noise_class=hcl.Noise(nx=npix, ny=npix, noise_map=np.ones((npix, npix))),
        lens_mass_model_class=hcl.MassModel([hcl.SIE(), hcl.Shear()]),
        source_model_class=hcl.LightModel(
            hcl.PixelatedLight(adaptive_grid=True),
            pixel_adaptive_grid=True,
            kwargs_pixelated={'num_pixels': num_pix_src},
        ),
        source_arc_mask=arc_mask,
    )
    kwargs_lens = [
        {'theta_E': 1.0, 'e1': 0.1, 'e2': -0.05, 'center_x': 0.02, 'center_y': -0.01},
        {'gamma1': 0.04, 'gamma2': 0.02},
    ]

    for alpha in (1, 0.05):
        # arc mask from the LensImage
        mask = mut.source_plane_mask_from_arc_mask(lens_image, kwargs_lens, alpha=alpha)
        assert mask.shape == (num_pix_src, num_pix_src)
        assert mask.dtype == bool
        assert mask.any()
        # same mask as the brute-force point-in-triangle test
        reference = _source_plane_mask_bruteforce(lens_image, kwargs_lens, alpha)
        assert np.array_equal(mask, reference)
        # arc mask given explicitly
        mask_explicit = mut.source_plane_mask_from_arc_mask(lens_image, kwargs_lens, alpha=alpha,
                                                            source_arc_mask=arc_mask)
        assert np.array_equal(mask_explicit, reference)

    # dilation only adds pixels
    mask = mut.source_plane_mask_from_arc_mask(lens_image, kwargs_lens, alpha=1)
    mask_dilated = mut.source_plane_mask_from_arc_mask(lens_image, kwargs_lens, alpha=1, dilation_iterations=2)
    assert mask_dilated.sum() >= mask.sum()
    assert np.all(mask_dilated[mask])
