# Defines the model of a multi-plane strong lens
# 
# Copyright (c) 2024, herculens developers and contributors

__author__ = 'krawczyk'

import numpy as np
import jax
import jax.numpy as jnp
import scipy.ndimage

from functools import partial
from herculens.LensImage.Numerics.numerics import Numerics
from herculens.PointSourceModel.point_source_multiplane import MPPointSourceModel
from herculens.Util import util


class MPLensImage(object):
    """Generate a multi-plane lensed images from source light, lens mass/light, and point source models."""

    def __init__(
        self,
        grid_class,
        psf_class,
        noise_class,
        mass_model_class,
        light_model_class,
        source_arc_masks=None,
        source_grid_scale=None,
        conjugate_points=None,
        kwargs_numerics=None,
        point_source_model_class=None,
        kwargs_solver_point_source=None,
        source_grid_clip_sigma=None,
    ):
        '''Generate a multi-plane lensed images from source light, lens mass/light, and point source models.

        Parameters
        ----------
        grid_class : PixelGrid
            coordinate system, instance of PixelGrid() from herculens.Coordinates.pixel_grid
        psf_class : PSF
            point spread function, instance of PSF() from herculens.Instrument.psf
        noise_class : Noise
            noise properties, instance of Noise() from herculens.Instrument.noise
        mass_model_class : MPMassModel
            multi-plane mass model, instance of MPMassModel() from
            herculens.MassModel.mass_model_multiplane
        light_model_class : MPLightModel
            multi-plane light model, instance of MPLightModel() from
            herculens.LightModel.light_model_multiplane
        source_arc_masks : List of array_like, optional
            list of 2D boolean array to define the region over which the
            (pixelated) lensed source is modeled, one for each plane, by default None
        source_grid_scale : float or list of float, optional
            a float between 0 and 1 indicating a global scale factor for pixelated grids
            (e.g. 0.5 will set the pixel grid to be 50% the extent defined by the arc mask
            traced back to the source plane), or a list with one value for each light plane,
            by default None
        conjugate_points : list of lists, optional
            a list of lists of arrays that can be traced back to each plane
            with the `MPLensImage.trace_conjugate_points` method, by default None
        kwargs_numerics : dict, optional
            keyword arguments for various numerical settings (see herculens.Numerics.numerics),
            by default None
        point_source_model_class : MPPointSourceModel instance, optional
            multi-plane point source model, instance of MPPointSourceModel() from
            herculens.PointSourceModel.point_source_multiplane. Supports two types:
            ``'LENSED_POSITIONS'`` (image-plane positions given directly) and
            ``'SOURCE_POSITION'`` (source-plane position given in a specified plane).
            If None, no point sources are modeled. by default None
        kwargs_solver_point_source : dict, optional
            keyword arguments for the lens equation solver, forwarded to
            ``MPPointSourceModel.get_multiple_images()`` when evaluating
            ``'SOURCE_POSITION'`` point sources. by default None
        source_grid_clip_sigma : float or list of float, optional
            if not None, the extent of the adaptive pixelated grids is limited, along each axis,
            to this number of standard deviations around the mean of the arc mask coordinates
            traced back to the source plane. This prevents a few pixels of the arc mask that are
            traced far away from the others to set the extent of the grid. The mean and standard
            deviation are computed over all pixels of the arc mask. Either a single
            value or a list with one value (or None) for each light plane. By default None,
            i.e. the grids enclose all traced coordinates.
        '''
        self.Grid = grid_class
        self.PSF = psf_class
        self.Noise = noise_class
        self.PSF.set_pixel_size(self.Grid.pixel_width)
        assert light_model_class.number_light_planes == mass_model_class.number_mass_planes + 1
        self.MPMassModel = mass_model_class
        self.MPLightModel = light_model_class

        if source_grid_scale is None:
            self._source_grid_scale = [1.0] * self.MPLightModel.number_light_planes
        elif np.isscalar(source_grid_scale):
            self._source_grid_scale = [source_grid_scale] * self.MPLightModel.number_light_planes
        else:
            self._source_grid_scale = source_grid_scale

        if source_grid_clip_sigma is None or np.isscalar(source_grid_clip_sigma):
            self._source_grid_clip_sigma = [source_grid_clip_sigma] * self.MPLightModel.number_light_planes
        else:
            self._source_grid_clip_sigma = source_grid_clip_sigma
        if len(self._source_grid_clip_sigma) != self.MPLightModel.number_light_planes:
            raise ValueError("`source_grid_clip_sigma` must have one value for each light plane")
        if any(c is not None and not c > 0 for c in self._source_grid_clip_sigma):
            raise ValueError("`source_grid_clip_sigma` must be strictly positive (or None)")

        if conjugate_points is None:
            self.conjugate_points = [None] * self.MPMassModel.number_mass_planes
        else:
            self.conjugate_points = conjugate_points

        for i, has_pixels in enumerate(self.MPMassModel.has_pixels):
            if has_pixels:
                pixel_grid = self.Grid.create_model_grid(
                    **self.MPMassModel.mass_models[i].pixel_grid_settings
                )
                self.MPMassModel.mass_models[i].set_pixel_grid(pixel_grid)

        for i, has_pixels in enumerate(self.MPLightModel.has_pixels):
            if has_pixels:
                pixel_grid = self.Grid.create_model_grid(
                    **self.MPLightModel.light_models[i].pixel_grid_settings
                )
                self.MPLightModel.light_models[i].set_pixel_grid(pixel_grid, self.Grid.pixel_area)
        if source_arc_masks is None:
            self.source_arc_masks = np.stack(
                [np.ones(self.Grid.num_pixel_axes)] * self.MPLightModel.number_light_planes
            )
        else:
            self.source_arc_masks = np.stack([
                np.ones(self.Grid.num_pixel_axes) if m is None else m for m in source_arc_masks
            ])

        self._src_adaptive_grid = self.MPLightModel.pixel_is_adaptive

        if kwargs_numerics is None:
            kwargs_numerics = {}
        self.ImageNumerics = Numerics(pixel_grid=self.Grid, psf=self.PSF, **kwargs_numerics)

        self.MPPointSourceModel = point_source_model_class
        self._kwargs_solver_ps = kwargs_solver_point_source if kwargs_solver_point_source is not None else {}

        ssf = self.ImageNumerics.grid_supersampling_factor

        # get masks in super sampled space
        s_ones = np.ones([ssf, ssf])
        self.source_arc_masks_ss = np.stack([
            np.kron(m, s_ones) for m in self.source_arc_masks
        ])
        # flatten the super sampled masks
        self._source_arc_masks_flat = self.source_arc_masks_ss.reshape(
            self.MPLightModel.number_light_planes,
            -1
        )
        # plt.imshow(self._source_arc_masks_flat[0].reshape(self.Grid.num_pixel_axes), cmap='gray')
        # plt.show()
        # plt.imshow(self._source_arc_masks_flat[1].reshape(self.Grid.num_pixel_axes), cmap='gray')
        # plt.show()
        # get the (flattened) outline of the super sampled masks
        # these boundaries are used to define the extent of pixelated grids
        self._source_arc_masks_flat_bool = np.stack([
            (m - scipy.ndimage.binary_erosion(m))
            for m in self.source_arc_masks_ss
        ]).reshape(
            self.MPLightModel.number_light_planes,
            -1
        ).astype(bool)
        # the full (flattened) super sampled masks are used instead of their outline
        # when the extent of a pixelated grid is clipped (see `source_grid_clip_sigma`),
        # as the mean and standard deviation of the outline are not the ones of the mask
        self._source_arc_masks_flat_full_bool = self._source_arc_masks_flat.astype(bool)

    def point_source_image(self, kwargs_point_source, eta_flat, kwargs_mass, k=None):
        """Compute the PSF-convolved point source contribution to the image plane.

        Parameters
        ----------
        kwargs_point_source : list of dict
            One dict per point source with keys ``'ra'``, ``'dec'``, ``'amp'``.
        eta_flat : jax.numpy array
            Flattened eta matrix for the multi-plane mass model.
        kwargs_mass : list of list of dict
            Per-plane mass model parameters.
        k : int, optional
            If given, only render point source number *k*. Default ``None``
            renders all point sources.

        Returns
        -------
        jax.numpy array
            2-D image at the pixel-grid resolution with the rendered point sources.
        """
        result = jnp.zeros(self.Grid.num_pixel_axes)
        if self.MPPointSourceModel is None:
            return result
        theta_x_list, theta_y_list, amp_list = self.MPPointSourceModel.get_multiple_images(
            kwargs_point_source,
            eta_flat=eta_flat,
            kwargs_mass=kwargs_mass,
            kwargs_solver=self._kwargs_solver_ps,
            k=k,
            with_amplitude=True,
            zero_amp_duplicates=True,
        )
        for i in range(len(theta_x_list)):
            result = result + self.ImageNumerics.render_point_sources(
                theta_x_list[i], theta_y_list[i], amp_list[i]
            )
        return result

    def k_extend(self, k, amount):
        if k is None:
            return jnp.arange(amount)
        elif isinstance(k, int):
            return jnp.array([k])
        else:
            return jnp.array(k)

    @partial(jax.jit, static_argnums=(0, 4, 5, 6, 7, 8, 9, 10, 11))
    def model(
        self,
        eta_flat=None,
        kwargs_mass=None,
        kwargs_light=None,
        supersampled=False,
        unconvolved=False,
        k_mass=None,
        k_light=None,
        k_planes=None,
        apply_mask=True,
        return_pixel_scale=False,
        point_source_add=False,
        kwargs_point_source=None,
    ):
        '''Create the 2D model image from the parameter values.  Note: due to JIT compilation,
        the first call to this method will be slower.

        Parameters
        ----------
        eta_flat : jax.numpy array
            upper triangular elements of eta matrix, values defined as
            eta_ij = D_ij D_i+1 / D_j D_ii+1 where D_ij is the angular diameter
            distance between redshifts i and j. Only include values where
            j > i+1. This convention implies that all einstein radii are defined
            with respect to the **next** mass plane back (**not** the last plane in
            the stack).
            For more details, see comments in the Pull Request #37:
            https://github.com/Herculens/herculens/pull/37#issuecomment-2343179184
        kwargs_mass : list of list
            List of lists of parameter dictionaries of lens mass model parameters
            corresponding to each mass plane.
        kwargs_light : list of list
            List of lists of parameter dictionaries corresponding to each light plane.
        supersampled : bool, optional
            If True, returns the unconvolved model on the higher resolution grid, by default False
        unconvolved : bool, optional
            If True, does perform convolution with the PSF, by default False
        k_mass : list of list, optional
            Only evaluate the k-th mass model (list of list of index values) for each mass
            plane, by default None
        k_light : list of list, optional
            Only evaluate the k-th light model (list of list of index values) for each light
            plane, by default None
        k_planes : list, optional
            List of light plane index values to include in the output, by default None
        apply_mask : bool, optional
            If True, applies the source arc mask to each light plane, by default True
        return_pixel_scale : bool, optional
            If True returns the pixel scale (arcsec/pixel) of each source plane, by default False.
            Note: requites and pixelated adaptive source grid to be used.
        point_source_add : bool, optional
            If True, add the point source contribution to the model image. Requires
            ``MPPointSourceModel`` to have been provided at class instantiation and
            ``kwargs_point_source`` to be passed here. by default False
        kwargs_point_source : list of dict, optional
            One dict per point source with keys ``'ra'``, ``'dec'``, ``'amp'``.
            Required when ``point_source_add=True``. by default None

        Returns
        -------
        model : jax.numpy array
            The 2D model image for the lens system
        pixel_scale : list, optional
            The pixel scale (arcsec/pixel) of each source plane, by default False.
            Note: requires pixelated adaptive source grid to be used and have `return_pixel_scale`
            set to True.
        '''
        ra_grid_img, dec_grid_img = self.ImageNumerics.coordinates_evaluate

        # pixel grid positions on each mass plane (including the lens plane)
        ra_grid_planes, dec_grid_planes = self.MPMassModel.ray_shooting(
            ra_grid_img,
            dec_grid_img,
            eta_flat,
            kwargs_mass,
            k=k_mass
        )
        # (masked) light contribution from each plane
        pixels_x_coord, pixels_y_coord, _ = self.adapt_source_coordinates(
            ra_grid_planes,
            dec_grid_planes
        )
        light_planes = self.MPLightModel.surface_brightness(
            ra_grid_planes,
            dec_grid_planes,
            kwargs_light,
            pixels_x_coord,
            pixels_y_coord,
            k=k_light,
        )
        if apply_mask:
            light_planes = light_planes * self._source_arc_masks_flat
        k_planes = self.k_extend(k_planes, len(light_planes))
        model = light_planes[k_planes].sum(axis=0)
        if not supersampled:
            model = self.ImageNumerics.re_size_convolve(model, unconvolved=unconvolved)
            if point_source_add:
                model = model + self.point_source_image(
                    kwargs_point_source, eta_flat, kwargs_mass
                )
        if return_pixel_scale:
            pixel_scale = [x[1] - x[0] if x is not None else None for x in pixels_x_coord]
            return model, pixel_scale
        else:
            return model

    def simulation(
        self,
        add_poisson=True,
        add_gaussian=True,
        compute_true_noise_map=True,
        noise_seed=18,
        **model_kwargs
    ):
        """
        same as model() but with noise added

        :param compute_true_noise_map: if True (default), define the noise map (diagonal covariance matrix)
        to be the 'true' one, i.e. based on the noiseless model image.
        :param noise_seed: the seed that will be used by the PRNG from JAX to fix the noise realization.
        The default is the arbitrary value 18, so it is the user task to change it for different realizations.
        """
        if self.Noise is None:
            raise ValueError("Impossible to generate noise realization because no noise class has been set")
        model = self.model(**model_kwargs)
        noise = self.Noise.realisation(
            model,
            noise_seed,
            add_poisson=add_poisson,
            add_gaussian=add_gaussian
        )
        simu = model + noise
        self.Noise.set_data(simu)
        if compute_true_noise_map is True:
            self.Noise.compute_noise_map_from_model(model)
        return simu
    
    def C_D_model(self, model, **kwargs_noise):
        return self.Noise.C_D_model(model, **kwargs_noise)

    def normalized_residuals(self, data, model, kwargs_noise=None, mask=None):
        """
        compute the map of normalized residuals,
        given the data and the model image
        """
        if kwargs_noise is None:
            kwargs_noise = {}
        if mask is None:
            mask = np.ones(self.Grid.num_pixel_axes)
        noise_var = self.C_D_model(model, **kwargs_noise)
        noise = np.sqrt(noise_var)
        norm_res_model = (data - model) / noise * mask
        norm_res_tot = norm_res_model
        if mask is not None:
            # outside the mask just add pure data
            norm_res_tot += (data / noise) * (1. - mask)
        # make sure there is no NaN or infinite values
        norm_res_model = np.where(np.isfinite(norm_res_model), norm_res_model, 0.)
        norm_res_tot = np.where(np.isfinite(norm_res_tot), norm_res_tot, 0.)
        return norm_res_model, norm_res_tot

    def reduced_chi2(self, data, model, kwargs_noise=None, mask=None):
        """
        compute the reduced chi2 of the data given the model
        """
        if mask is None:
            mask = np.ones(self.Grid.num_pixel_axes)
        norm_res, _ = self.normalized_residuals(
            data, model, kwargs_noise=kwargs_noise, mask=mask
        )
        num_data_points = np.sum(mask)
        return np.sum(norm_res**2) / num_data_points

    @partial(jax.jit, static_argnums=(0, 3, 4))
    def trace_conjugate_points(self, eta_flat, kwargs_mass, N=1, k_mass=None):
        '''
        Helper function that can be used to ray-trace the list of conjugate points
        provided to the class on initialization to their corresponding source planes.
        '''
        i = N - 1
        if self.conjugate_points[i] is not None:
            x, y = self.conjugate_points[i].T
            conj_x, conj_y = self.MPMassModel.ray_shooting(
                x, y,
                eta_flat,
                kwargs_mass,
                k=k_mass,
                N=N,
            )
            return jnp.vstack([conj_x[-1], conj_y[-1]]).T
        else:
            return None

    def mask_extent(self, x_grid_src, y_grid_src, npix_src, source_grid_scale, source_grid_clip_sigma=None):
        '''Calculate the extent of an arc mask in it's source plane.

        Parameters
        ----------
        x_grid_src : jax.numpy array
            x positions of the arc mask in it's source plane
        y_grid_src : jax.numpy array
            y positions of the arc mask in it's source plane
        npix_src : int
            Number of pixels in the source plane
        source_grid_scale : float
            A float between 0 and 1 indicating a global scale factor for the grid extent
            (e.g. 0.5 will set the pixel grid to be 50% the extent defined by the arc mask
            traced back to the source plane)
        source_grid_clip_sigma : float, optional
            If not None, the extent of the arc mask is limited, along each axis, to this number
            of standard deviations around the mean of the positions, by default None.

        Returns
        -------
        x_adapt : jax.numpy array
            Positions of each x-pixel in the source plane corresponding to the smallest
            square grid that contains the arc mask with the result scaled by `source_grid_scale`.
        y_adapt : jax.numpy array
            Positions of each y-pixel in the source plane corresponding to the smallest
            square grid that contains the arc mask with the result scaled by `source_grid_scale`.
        extent : list
            The bounds of the adaptive grid
        '''
        # create grid encompassed by ray-traced coordinates
        x_left, x_right = util.clipped_min_max(x_grid_src, source_grid_clip_sigma)
        y_bottom, y_top = util.clipped_min_max(y_grid_src, source_grid_clip_sigma)
        # center of the region
        cx = 0.5 * (x_left + x_right)
        cy = 0.5 * (y_bottom + y_top)
        # get the width and height
        width = jnp.abs(x_left - x_right)
        height = jnp.abs(y_bottom - y_top)
        # choose the largest of the two to end up with a square region
        half_size = source_grid_scale * 0.5 * jnp.maximum(height, width)
        # recompute the new boundaries
        x_left = cx - half_size
        x_right = cx + half_size
        y_bottom = cy - half_size
        y_top = cy + half_size
        x_adapt = jnp.linspace(x_left, x_right, npix_src)
        y_adapt = jnp.linspace(y_bottom, y_top, npix_src)
        extent = [x_adapt[0], x_adapt[-1], y_adapt[0], y_adapt[-1]]
        return x_adapt, y_adapt, extent

    @partial(jax.jit, static_argnums=(0, 3, 4, 5))
    def adapt_source_coordinates(
        self,
        ra_grid_planes,
        dec_grid_planes,
        force=False,
        npix_src=100,
        source_grid_scale=1
    ):
        '''Calculate the extent of all arc mask in each of their source planes.

        Parameters
        ----------
        ra_grid_planes, dec_grid_planes : jax.numpy array
            All observed (supersampled) grid traced back to each plane (this will be masked down
            to each arc mask internally to avoid needing to re-calculate the ray shooting).
        force : bool, optional
            If True calculate the adaptive grid position even if no adaptive pixel grids
            are being used in the current model (useful for plotting), by default False.
        npix_src : int, optional
            The size of the adaptive grid to make, by default 100
        source_grid_scale : float, optional
            A float between 0 and 1 indicating a global scale factor for the grid extent
            (e.g. 0.5 will set the pixel grid to be 50% the extent defined by the arc mask
            traced back to the source plane), by default 1.

        Returns
        -------
        x_adapt : jax.numpy array
            Positions of each x-pixel in the source plane corresponding to the smallest
            square grid that contains the arc mask with the result scaled by `source_grid_scale`.
        y_adapt : jax.numpy array
            Positions of each y-pixel in the source plane corresponding to the smallest
            square grid that contains the arc mask with the result scaled by `source_grid_scale`.
        extent : list
            The bounds of the adaptive grid
        '''
        x_adapt = []
        y_adapt = []
        extent_adapt = []
        for i, adapt in enumerate(self._src_adaptive_grid):
            if adapt or force:
                if not force:
                    npix_src, _ = self.MPLightModel.light_models[i].pixel_grid.num_pixel_axes
                    grid_scale = self._source_grid_scale[i]
                else:
                    grid_scale = source_grid_scale
                clip_sigma = self._source_grid_clip_sigma[i]
                if clip_sigma is None:
                    mask_i = self._source_arc_masks_flat_bool[i]  # outline of the arc mask
                else:
                    mask_i = self._source_arc_masks_flat_full_bool[i]
                x_adapt_i, y_adapt_i, extent_i = self.mask_extent(
                    ra_grid_planes[i][mask_i],
                    dec_grid_planes[i][mask_i],
                    npix_src,
                    grid_scale,
                    source_grid_clip_sigma=clip_sigma,
                )
                x_adapt.append(x_adapt_i)
                y_adapt.append(y_adapt_i)
                extent_adapt.append(extent_i)
            else:
                x_adapt.append(None)
                y_adapt.append(None)
                extent_adapt.append(None)
        return x_adapt, y_adapt, extent_adapt

    def get_source_coordinates(
        self,
        eta_flat,
        kwargs_mass,
        force=False,
        npix_src=100,
        source_grid_scale=1.0
    ):
        '''Calculate the adaptive source coordinates give `eta_flat` and `kwargs_mass`.

        Parameters
        ----------
        eta_flat : jax.numpy array
            upper triangular elements of eta matrix, values defined as
            eta_ij = D_ij D_i+1 / D_j D_ii+1 where D_ij is the angular diameter
            distance between redshifts i and j. Only include values where
            j > i+1. This convention implies that all einstein radii are defined
            with respect to the **next** mass plane back (**not** the last plane in
            the stack).
        kwargs_mass : list of list
            List of lists of parameter dictionaries of lens mass model parameters
            corresponding to each mass plane.
        force : bool, optional
            If True calculate the adaptive grid position even if no adaptive pixel grids
            are being used in the current model (useful for plotting), by default False.
        npix_src : int, optional
            The size of the adaptive grid to make, by default 100
        source_grid_scale : float, optional
            A float between 0 and 1 indicating a global scale factor for the grid extent
            (e.g. 0.5 will set the pixel grid to be 50% the extent defined by the arc mask
            traced back to the source plane), by default 1.

        Returns
        -------
        x_adapt : jax.numpy array
            Positions of each x-pixel in the source plane corresponding to the smallest
            square grid that contains the arc mask with the result scaled by `source_grid_scale`.
        y_adapt : jax.numpy array
            Positions of each y-pixel in the source plane corresponding to the smallest
            square grid that contains the arc mask with the result scaled by `source_grid_scale`.
        extent : list
            The bounds of the adaptive grid
        '''
        ra_grid_img, dec_grid_img = self.ImageNumerics.coordinates_evaluate
        ra_grid_planes, dec_grid_planes = self.MPMassModel.ray_shooting(
            ra_grid_img,
            dec_grid_img,
            eta_flat,
            kwargs_mass
        )
        return self.adapt_source_coordinates(
            ra_grid_planes,
            dec_grid_planes,
            force=force,
            npix_src=npix_src,
            source_grid_scale=source_grid_scale
        )

