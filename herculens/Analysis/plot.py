# Class to plot a lens model
# 
# Copyright (c) 2021, herculens developers and contributors

__author__ = 'aymgal'


import copy
import warnings
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
from scipy import ndimage
import matplotlib as mpl
from matplotlib.colors import Normalize, LogNorm, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, ArrowStyle

from herculens.LensImage.lens_image import LensImage, LensImage3D
from herculens.LensImage.lens_image_multiplane import MPLensImage
from herculens.Util.plot_util import nice_colorbar, nice_colorbar_residuals, contour_with_legend
from herculens.Util import model_util


# Some general default for plotting
plt.rc('image', interpolation='none', origin='lower')  # for imshow


__all__ = ['Plotter']


class Plotter(object):
    """
    Helper class to plot the results of a LensImage model.

    Parameters
    ----------
    data_name : str, optional
        The name of the data, by default None.
    base_fontsize : int, optional
        The base fontsize for the plot, by default 14.
    flux_log_scale : bool, optional
        Whether to use a logarithmic scale for the flux, by default True.
    flux_vmin : float, optional
        The minimum value for the flux, by default None.
    flux_vmax : float, optional
        The maximum value for the flux, by default None.
    res_vmax : int, optional
        The maximum value for the residual, by default 6.
    cmap_flux : str, optional
        The colormap for the flux, by default None.
    """

    # Define some custom colormaps
    cmap_flux = copy.copy(plt.get_cmap('magma'))
    cmap_flux.set_under('black')
    cmap_flux.set_over('white')
    cmap_flux.set_bad('black')
    cmap_flux_alt = copy.copy(cmap_flux)
    cmap_flux_alt.set_bad('#222222')  # to emphasize non-positive pixels in log scale
    cmap_res = plt.get_cmap('RdBu_r')
    cmap_corr = plt.get_cmap('RdYlGn')
    cmap_default = plt.get_cmap('viridis')
    cmap_deriv1 = plt.get_cmap('cividis')
    cmap_deriv2 = plt.get_cmap('inferno')
    cmap_bw = copy.copy(plt.get_cmap('gray'))
    cmap_bw.set_under('black')
    cmap_bw.set_over('white')
    cmap_bw.set_bad('black')

    def __init__(self, data_name=None, base_fontsize=14, flux_log_scale=True, 
                 flux_vmin=None, flux_vmax=None, res_vmax=6, cmap_flux=None,
                 ref_lens_image=None, ref_kwargs_result=None):
        self.data_name = data_name
        self.base_fontsize = base_fontsize
        self.flux_log_scale = flux_log_scale
        if self.flux_log_scale is True:
            self.norm_flux = LogNorm(flux_vmin, flux_vmax)
        else:
            self.norm_flux = None
        self.norm_res = Normalize(-res_vmax, res_vmax)
        self.norm_corr = TwoSlopeNorm(0)
        if cmap_flux is not None:
            self.cmap_flux = cmap_flux
            self.cmap_flux_alt = cmap_flux
        if ref_lens_image is not None and ref_kwargs_result is None:
            raise ValueError("If a reference lens image is provided, "
                             "the reference kwargs_result must also be provided.")
        self.ref_lens_image = ref_lens_image
        self.ref_kwargs_result = ref_kwargs_result

    def set_data(self, data):
        self._data = data

    def set_ref_source(self, ref_source, plt_extent=None):
        if self.ref_lens_image is not None:
            raise ValueError("Reference source already set from a LensImage instance.")
        self._ref_source = ref_source
        self._ref_source_extent = plt_extent

    def set_ref_lens_light(self, ref_lens_light):
        self._ref_lens_light = ref_lens_light

    def set_ref_pixelated_potential(self, ref_potential):
        self._ref_pixel_pot = ref_potential

    def plot_flux(self, image, title=None):
        fig, ax = plt.subplots(1, 1)
        im = ax.imshow(image, extent=None, cmap=self.cmap_flux, norm=self.norm_flux)
        if title is not None:
            ax.set_title(title, fontsize=self.base_fontsize)
        nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                      colorbar_kwargs={'orientation': 'horizontal'})
        return fig

    def model_summary(
        self,
        lens_image,
        kwargs_result,
        show_image=True,
        show_source=True,
        show_point_source=True,
        show_lens_light=False,
        show_lens_potential=False,
        show_lens_others=False,
        show_lens_lines=False,
        show_shear_field=False,
        shear_field_type='external_single',
        show_lens_position=False,
        show_reduced_chi2=True,
        show_reduced_chi2_arc_mask=False,
        only_pixelated_potential=False,
        shift_pixelated_potential='none',
        likelihood_mask=None,
        potential_mask=None,
        masked_residuals=True,
        masked_image_model=False,
        masked_source_model=True,
        source_mask_shape_parameter=None,
        source_mask_dilation=0,
        source_mask_border_fracion=0,
        supersampling_lens_lines=3,
        kwargs_grid_source=None,
        lock_colorbars=False,
        vmin_pot=None,
        vmax_pot=None,
        k_source=None,
        k_lens=None,
        k_lens_light=None,
        k_point_source=None,  # for single-plane models
        k_light=None,
        k_mass=None,
        k_planes=None,  # for multi-plane models
        kwargs_noise=None,
        figsize=None,
        show_plot=True,

        # NOTE: the following keyword argument is a temporary way to correctly read multi-band heterogenous LensImage instances. This will not be necessary once the LensImage3D class is properly supported.
        adapted_source_pixels_coords=None,
    ):
        """
        Generate a summary plot of the lens model.

        Parameters
        ----------
        lens_image : LensImage
            A herculens.LensImage instance.
        kwargs_result : dict
            Nested dictionary containing all model parameters.
        show_image : bool, optional
            Whether to show the lens image, by default True.
        show_source : bool, optional
            Whether to show the source model, by default True.
        show_point_source:bool, optional
            Whether to show the point source model, by default True.
        show_lens_light : bool, optional
            Whether to show the lens light model, by default False.
        show_lens_potential : bool, optional
            Whether to show the lens potential model, by default False.
        show_lens_others : bool, optional
            Whether to show other lens models, by default False.
        show_lens_lines : bool, optional
            Whether to show lens lines, by default False.
        show_shear_field : bool, optional
            Whether to show the shear field, by default False.
        shear_field_type : str, optional
            The type of shear field, by default 'external_single'.
        show_lens_position : bool, optional
            Whether to show the lens position, by default False.
        show_reduced_chi2 : bool, optional
            Whether to indicate the reduced chi2 in the residuals panel, by default True.
        show_reduced_chi2_arc_mask : bool, optional
            Whether to also indicate the reduced chi2 over the pixels that are in both
            the source arc mask and the `likelihood_mask`. For multi-plane models, one value
            is given per source plane with an arc mask. No effect if `show_reduced_chi2`
            is False. By default False.
        only_pixelated_potential : bool, optional
            Whether to show only the pixelated potential, by default False.
        shift_pixelated_potential : str, optional
            The type of shift to apply to the pixelated potential, by default 'none'.
        likelihood_mask : ndarray, optional
            The likelihood mask, by default None.
        potential_mask : ndarray, optional
            The potential mask, by default None.
        masked_image_model : bool, optional
            Whether to apply the likelihood mask to the model image, in order
            to hide away regions of the model that were not used in the likelihood.
            By default False.
        masked_source_model : bool, optional
            Whether to apply the mask to the pixelated source model, by default True.
            If `source_arc_mask` has been set in the LensImage, it will be used as mask, 
            otherwise the `likelihood_mask` will be used.
            If the source model is not pixelated, this keyword has no effect.
        source_mask_shape_parameter : float, optional
            The alpha parameter for the source mask, if `masked_source_model` is True, by default None.
        source_mask_dilation : int, optional
            The number of dilation iterations for the source mask, if `masked_source_model` is True, by default 0.
        source_mask_border_fracion : float, optional
            If not None, fraction of the source plane is further masked out
            to avoid showing unconstrained pixels. By default 0.
        masked_residuals : bool, optional
            Whether to show masked residuals, by default True.
        supersampling_lens_lines : int, optional
            The supersampling factor for lens lines, by default 3.
        kwargs_grid_source : dict, optional
            The grid source parameters, by default None.
        lock_colorbars : bool, optional
            Whether to lock the colorbars, by default False.
        vmin_pot : float, optional
            The minimum potential value, by default None.
        vmax_pot : float, optional
            The maximum potential value, by default None.
        k_source : float, optional
            Index of source profiles to consider, by default None (all profiles used).
        k_lens : float, optional
            Index of lens profiles to consider, by default None (all profiles used).
        k_lens_light : float, optional
            Index of lens light profiles to consider, by default None (all profiles used).
        k_point_source : float, optional
            Index of point source profiles to consider (for single-plane models), by default None (all profiles used).
        k_light : float, optional
            Index of light profiles to consider (for multi-plane models), by default None (all profiles used).
        k_mass : float, optional
            Index of mass profiles to consider (for multi-plane models), by default None (all profiles used).
        k_planes : float, optional
            Index of lensing planes to consider (for multi-plane models), by default None (all planes used).
        kwargs_noise : dict, optional
            Parameters given to Noise.C_D_model(mode, **kwargs_noise), by default None.
        figsize : tuple, optional
            The figure size, by default None.
        show_plot : bool, optional
            Whether to call plt.show(), by default True.
        adapted_source_pixels_coords : ndarray, optional
            Adapted source pixel coordinates for multi-band heterogenous LensImage models, by default None.

        Returns
        -------
        type
            The summary plot.
        """
        # For multi-plane models, pixelated potential plots are not supported
        if isinstance(lens_image, MPLensImage) and show_lens_potential:
            warnings.warn("show_lens_potential is not supported for multi-plane models and will be ignored.")
            show_lens_potential = False

        # Number of source rows: one per source plane for multiplane, one for single-plane
        if isinstance(lens_image, MPLensImage):
            num_source_planes = lens_image.MPLightModel.number_light_planes - 1
        else:
            num_source_planes = 1

        n_cols = 3
        n_rows = sum([show_image, show_lens_light,
                      show_lens_potential, show_lens_others])
        n_rows += (num_source_planes if show_source else 0)
        
        # extent = lens_image.Grid.extent
        extent = lens_image.Grid.plt_extent

        ##### PREPARE IMAGES #####

        if kwargs_noise is None:
            kwargs_noise = {}
            
        if show_image:
            # create the resulting model image
            if isinstance(lens_image, (LensImage, LensImage3D)):
                model = lens_image.model(
                    **kwargs_result, 
                    k_lens=k_lens,
                    k_lens_light=k_lens_light,
                    k_source=k_source,
                    k_point_source=k_point_source,
                    adapted_source_pixels_coords=adapted_source_pixels_coords,
                    point_source_add=show_point_source
                )
            elif isinstance(lens_image, MPLensImage):
                model = lens_image.model(
                    **kwargs_result, 
                    k_mass=k_mass,
                    k_light=k_light,
                    k_planes=k_planes,
                    point_source_add=show_point_source,
                )
            if likelihood_mask is None:
                mask_bool = False
                likelihood_mask = np.ones_like(model)
            else:
                mask_bool = True
            # create a mask with NaNs such that unmasked areasa appear transparent 
            likelihood_mask_nans = np.nan*np.copy(likelihood_mask)
            likelihood_mask_nans[likelihood_mask == 0] = 0

            if hasattr(self, '_data'):
                data = self._data
            else:
                data = np.zeros_like(model)

        if show_source and kwargs_result.get('kwargs_source', None) is not None:
            kwargs_source = copy.deepcopy(kwargs_result['kwargs_source'])
            if lens_image.SourceModel.has_pixels or kwargs_grid_source is not None:
                if kwargs_grid_source is not None:
                    grid_src = lens_image.Grid.create_model_grid(**kwargs_grid_source)
                    x_grid_src, y_grid_src = grid_src.pixel_coordinates
                    src_extent = grid_src.plt_extent
                else:
                    x_grid_src, y_grid_src, src_extent = lens_image.get_source_coordinates(
                        kwargs_result['kwargs_lens'], k_lens=k_lens, return_plt_extent=True
                    )
                source_model = lens_image.eval_source_surface_brightness(
                    x_grid_src, y_grid_src, 
                    kwargs_source, kwargs_lens=kwargs_result['kwargs_lens'],
                    k=k_source, k_lens=k_lens, de_lensed=True,
                    adapted_pixels_coords=adapted_source_pixels_coords,
                ) * lens_image.Grid.pixel_area
            else:
                source_model = lens_image.source_surface_brightness(
                    kwargs_source, kwargs_lens=kwargs_result['kwargs_lens'], 
                    de_lensed=True, unconvolved=True, 
                    k=k_source, k_lens=k_lens,
                )
                x_grid_src, y_grid_src = lens_image.ImageNumerics.coordinates_evaluate
                src_extent = extent

            if self.ref_lens_image is not None:
                ref_source = self.ref_lens_image.eval_source_surface_brightness(
                    x_grid_src, y_grid_src, 
                    self.ref_kwargs_result['kwargs_source'], 
                    de_lensed=True, 
                    adapted_pixels_coords=adapted_source_pixels_coords,
                ) * lens_image.Grid.pixel_area
                ref_src_extent = src_extent
                show_source_diff = True
            elif hasattr(self, '_ref_source'):
                ref_source = self._ref_source
                if source_model.shape != ref_source.shape:
                    warnings.warn("Reference source does not have the same shape as model source.")
                    show_source_diff = False
                else:
                    show_source_diff = True
                ref_src_extent = self._ref_source_extent
            else:
                ref_source = None
                ref_src_extent = None
                show_source_diff = False

        elif show_source and isinstance(lens_image, MPLensImage) and kwargs_result.get('kwargs_light', None) is not None:
            # Multi-plane: evaluate each source plane (planes 1..N-1) and store as a list
            mp_source_models = []
            x_coords_all, y_coords_all, extents_all = lens_image.get_source_coordinates(
                kwargs_result['eta_flat'],
                kwargs_result['kwargs_mass'],
            )
            for i_plane in range(1, lens_image.MPLightModel.number_light_planes):
                plane_light_model = lens_image.MPLightModel.light_models[i_plane]
                if plane_light_model is None:
                    mp_source_models.append((None, extent))
                    continue
                x_coord = x_coords_all[i_plane]
                y_coord = y_coords_all[i_plane]
                plane_extent_raw = extents_all[i_plane]
                if x_coord is not None:
                    # adaptive pixelated grid: build 2D meshgrid and compute imshow extent
                    x_grid_src_i, y_grid_src_i = np.meshgrid(x_coord, y_coord)
                    pix_scl_x = float(jnp.abs(plane_extent_raw[0] - plane_extent_raw[1]))
                    pix_scl_y = float(jnp.abs(plane_extent_raw[2] - plane_extent_raw[3]))
                    half_pix_scl = np.sqrt(pix_scl_x * pix_scl_y) / 2.
                    src_extent_i = [
                        float(plane_extent_raw[0]) - half_pix_scl,
                        float(plane_extent_raw[1]) + half_pix_scl,
                        float(plane_extent_raw[2]) - half_pix_scl,
                        float(plane_extent_raw[3]) + half_pix_scl,
                    ]
                elif kwargs_grid_source is not None:
                    grid_src_i = lens_image.Grid.create_model_grid(**kwargs_grid_source)
                    x_grid_src_i, y_grid_src_i = grid_src_i.pixel_coordinates
                    src_extent_i = grid_src_i.plt_extent
                else:
                    x_grid_src_i, y_grid_src_i = lens_image.ImageNumerics.coordinates_evaluate
                    src_extent_i = extent
                source_model_i = plane_light_model.surface_brightness(
                    x_grid_src_i, y_grid_src_i,
                    kwargs_result['kwargs_light'][i_plane],
                    pixels_x_coord=x_coord,
                    pixels_y_coord=y_coord,
                ) * lens_image.Grid.pixel_area
                if np.ndim(source_model_i) == 1:
                    n_side = int(np.sqrt(source_model_i.size))
                    source_model_i = np.array(source_model_i).reshape((n_side, n_side))
                mp_source_models.append((source_model_i, src_extent_i))

        elif show_source and isinstance(lens_image, MPLensImage):
            # no kwargs_light found: fill with empty models
            mp_source_models = [(None, extent)] * (lens_image.MPLightModel.number_light_planes - 1)

        elif show_source:
            source_model = None
            ref_source = None
            if kwargs_grid_source is not None:
                grid_src = lens_image.Grid.create_model_grid(**kwargs_grid_source)
                x_grid_src, y_grid_src = grid_src.pixel_coordinates
                src_extent = grid_src.plt_extent
                source_model = np.zeros(x_grid_src.shape)

        if isinstance(lens_image, MPLensImage):
            ps_src_pos = None  # point source source-plane positions not yet supported for multiplane
        elif len(lens_image.PointSourceModel.type_list) > 0:
            #TODO: support several point source models
            ps0_params = kwargs_result['kwargs_point_source'][0]
            all_ps_src_x, all_ps_src_y = lens_image.PointSourceModel.get_source_plane_points(
                kwargs_result['kwargs_point_source'],
                kwargs_lens=kwargs_result['kwargs_lens'],
                with_amplitude=False,
            )
            ps_src_pos = (all_ps_src_x[0], all_ps_src_y[0])
        else:
            ps_src_pos = None

        if show_lens_light:
            if isinstance(lens_image, MPLensImage):
                # plane 0 of MPLightModel is the lens-light plane
                x_grid_ll, y_grid_ll = lens_image.ImageNumerics.coordinates_evaluate
                lens_light_model = lens_image.MPLightModel.light_models[0].surface_brightness(
                    x_grid_ll, y_grid_ll,
                    kwargs_result['kwargs_light'][0],
                    pixels_x_coord=None,
                    pixels_y_coord=None,
                ) * lens_image.Grid.pixel_area
                if np.ndim(lens_light_model) == 1:
                    n_side = int(np.sqrt(lens_light_model.size))
                    lens_light_model = np.array(lens_light_model).reshape((n_side, n_side))
            else:
                kwargs_lens_light = copy.deepcopy(kwargs_result['kwargs_lens_light'])
                if lens_image.LensLightModel.has_pixels:
                    ll_idx = lens_image.LensLightModel.pixelated_index
                    lens_light_model = kwargs_lens_light[ll_idx]['pixels']
                else:
                    lens_light_model = lens_image.lens_surface_brightness(kwargs_lens_light, unconvolved=True)

            if hasattr(self, '_ref_lens_light'):
                ref_lens_light = self._ref_lens_light
                if lens_light_model.shape != ref_lens_light.shape:
                    warnings.warn("Reference lens light does not have the same shape as model lens light.")
                    show_lens_light_diff = False
                else:
                    show_lens_light_diff = True
            else:
                ref_lens_light = None
                show_lens_light_diff = False

        if show_lens_potential or show_lens_others:
            if isinstance(lens_image, MPLensImage):
                # Multi-plane: use MPMassModel for kappa, magnification and total deflection
                x_grid_lens, y_grid_lens = lens_image.Grid.pixel_coordinates
                # kappa and magnification return shape (N_planes+1, *grid_shape); take the last plane
                kappa = np.array(lens_image.MPMassModel.kappa(
                    x_grid_lens, y_grid_lens,
                    kwargs_result['eta_flat'],
                    kwargs_result['kwargs_mass'],
                ))[-1]
                magnification = np.array(lens_image.MPMassModel.magnification(
                    x_grid_lens, y_grid_lens,
                    kwargs_result['eta_flat'],
                    kwargs_result['kwargs_mass'],
                ))[-1]
                # Total deflection to the last source plane via ray shooting.
                # ray_shooting requires flat (1D) coordinate arrays, so flatten and reshape back.
                x_flat = x_grid_lens.flatten()
                y_flat = y_grid_lens.flatten()
                xs_planes, ys_planes = lens_image.MPMassModel.ray_shooting(
                    x_flat, y_flat,
                    kwargs_result['eta_flat'],
                    kwargs_result['kwargs_mass'],
                )
                alpha_x = np.array(x_flat - xs_planes[-1]).reshape(x_grid_lens.shape)
                if potential_mask is None:
                    potential_mask = np.ones_like(x_grid_lens)
                ref_potential = None
                show_pot_diff = False
            else:
                kwargs_lens = copy.deepcopy(kwargs_result['kwargs_lens'])
                pot_idx = lens_image.MassModel.pixelated_index if only_pixelated_potential else None
                if pot_idx is not None and only_pixelated_potential:
                    x_grid_lens, y_grid_lens = lens_image.MassModel.pixel_grid.pixel_coordinates
                    potential_model = kwargs_lens[pot_idx]['pixels']
                else:
                    x_grid_lens, y_grid_lens = lens_image.Grid.pixel_coordinates
                    if show_lens_potential:
                        potential_model = lens_image.MassModel.potential(x_grid_lens, y_grid_lens,
                                                                         kwargs_lens, k=pot_idx)
                alpha_x, alpha_y = lens_image.MassModel.alpha(x_grid_lens, y_grid_lens,
                                                              kwargs_lens, k=pot_idx)
                kappa = lens_image.MassModel.kappa(x_grid_lens, y_grid_lens,
                                                   kwargs_lens, k=pot_idx)
                magnification = lens_image.MassModel.magnification(x_grid_lens, y_grid_lens, kwargs_lens)

                if potential_mask is None:
                    potential_mask = np.ones_like(x_grid_lens)

                # here we know that there are no perturbations in the reference potential
                if hasattr(self, '_ref_pixel_pot') and show_lens_potential:
                    ref_potential = self._ref_pixel_pot
                    if ref_potential.shape != potential_model.shape:
                        warnings.warn("Reference potential does not have the same shape as model potential.")
                        show_pot_diff = False
                    else:
                        show_pot_diff = True

                    if shift_pixelated_potential == 'min':
                        min_in_mask = potential_model[potential_mask == 1].min()
                        potential_model = potential_model - min_in_mask
                        ref_min_in_mask = ref_potential[potential_mask == 1].min()
                        ref_potential = ref_potential - ref_min_in_mask
                        print("delta_psi shift by min:", min_in_mask)
                    if shift_pixelated_potential == 'max':
                        max_in_mask = potential_model[potential_mask == 1].max()
                        potential_model = potential_model - max_in_mask
                        ref_max_in_mask = ref_potential[potential_mask == 1].max()
                        ref_potential = ref_potential - ref_max_in_mask
                        print("delta_psi shift by max:", max_in_mask)
                    elif shift_pixelated_potential == 'mean':
                        mean_in_mask = potential_model[potential_mask == 1].mean()
                        potential_model = potential_model - mean_in_mask
                        ref_mean_in_mask = ref_potential[potential_mask == 1].mean()
                        ref_potential = ref_potential - ref_mean_in_mask
                        print("delta_psi shift by mean values:", mean_in_mask, ref_mean_in_mask)

                else:
                    ref_potential = None
                    show_pot_diff = False

        if show_lens_lines:
            if isinstance(lens_image, MPLensImage):
                clines, caustics, centers = model_util.critical_lines_caustics(
                    lens_image,
                    kwargs_result['kwargs_mass'],
                    eta_flat=kwargs_result['eta_flat'],
                    return_lens_centers=True,
                    supersampling=supersampling_lens_lines,
                )
            else:
                clines, caustics, centers = model_util.critical_lines_caustics(
                    lens_image,
                    kwargs_result['kwargs_lens'],
                    return_lens_centers=True,
                    supersampling=supersampling_lens_lines,
                )


        ##### BUILD UP THE PLOTS #####
        if figsize is None:
            figsize = (15, n_rows*5)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if len(axes.shape) == 1:
            axes = axes[None, :] # add first axis so axes is always 2d array
        i_row = 0

        if show_image:
            norm_flux = self._get_norm_for_model(model, lock_colorbars)

            ##### IMAGING DATA AND MODEL IMAGE #####
            ax = axes[i_row, 0]
            im = ax.imshow(data, extent=extent, cmap=self.cmap_flux, norm=norm_flux)
            im.set_rasterized(True)
            if mask_bool is True:
                ax.contour(likelihood_mask, extent=extent, levels=[0], 
                           colors='white', alpha=0.3, linewidths=0.5)
            if show_lens_position:
                # For multiplane, lens positions come from plane-0 kwargs_light; for single-plane from kwargs_lens_light
                if isinstance(lens_image, MPLensImage):
                    lens_pos_kwargs = kwargs_result.get('kwargs_light', [[]])[0]
                else:
                    lens_pos_kwargs = kwargs_result.get('kwargs_lens_light', [])
                plotted_centers = []
                for kw in lens_pos_kwargs:
                    if 'center_x' in kw:
                        center = (float(np.mean(kw['center_x'])), float(np.mean(kw['center_y'])))
                        if center not in plotted_centers:
                            ax.plot(*center, linestyle='none', color='black',
                                    markeredgecolor='black', markersize=15, marker='o',
                                    fillstyle='none', markeredgewidth=1)
                        plotted_centers.append(center)
            if show_lens_lines:
                for curve in clines:
                    ax.plot(curve[0], curve[1], linewidth=0.8, color='white')
                ax.scatter(*centers, s=20, c='gray', marker='+', linewidths=0.5)
            if show_shear_field:
                if isinstance(lens_image, MPLensImage):
                    shear_field = model_util.total_shear_deflection_field(
                        lens_image, kwargs_result['kwargs_mass'],
                        eta_flat=kwargs_result['eta_flat'],
                        num_pixels=8,
                    )
                else:
                    shear_field = model_util.shear_deflection_field(
                        lens_image, kwargs_result['kwargs_lens'],
                        num_pixels=8, shear_type=shear_field_type,
                    )
                if shear_field is not None:
                    x_field, y_field, gx_field, gy_field = shear_field
                    ax.quiver(
                        x_field, y_field,
                        gx_field, gy_field,
                        scale=0.2,
                        width=0.05,
                        scale_units='xy', units='xy',
                        pivot='middle',
                        headaxislength=0, headlength=0,
                        color='white', alpha=0.3,
                    )
                    ax.set_xlim(extent[0], extent[1])
                    ax.set_ylim(extent[2], extent[3])
                else:
                    print(f"Warning: no shear field to plot.")
            data_title = self.data_name if self.data_name is not None else "data"
            ax.set_title(data_title, fontsize=self.base_fontsize)
            nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                          colorbar_kwargs={'orientation': 'horizontal'})
            
            ax = axes[i_row, 1]
            if masked_image_model is True:
                model_to_show = np.ma.array(model, mask=(1-likelihood_mask).astype(bool))
            else:
                model_to_show = model
            im = ax.imshow(model_to_show, extent=extent, cmap=self.cmap_flux, norm=norm_flux)
            im.set_rasterized(True)
            ax.set_title("model", fontsize=self.base_fontsize)
            nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                          colorbar_kwargs={'orientation': 'horizontal'})

            ax = axes[i_row, 2]
            model_residuals, residuals = lens_image.normalized_residuals(
                data, model, kwargs_noise=kwargs_noise, mask=likelihood_mask,
            )
            if masked_residuals is True:
                residuals_to_show = model_residuals
            else:
                residuals_to_show = residuals
            im = ax.imshow(residuals_to_show, cmap=self.cmap_res, extent=extent, norm=self.norm_res)
            im.set_rasterized(True)
            if mask_bool is True and masked_residuals is False:
                ax.contour(likelihood_mask, extent=extent, levels=[0], 
                           colors='black', alpha=0.5, linewidths=0.5)
            ax.set_title(r"(f${}_{\rm data}$ - f${}_{\rm model})/\sigma$", fontsize=self.base_fontsize)
            nice_colorbar_residuals(im, residuals_to_show, position='top', pad=0.4, size=0.2, 
                                    vmin=self.norm_res.vmin, vmax=self.norm_res.vmax,
                                    colorbar_kwargs={'orientation': 'horizontal'})
            if show_reduced_chi2:
                red_chi2 = lens_image.reduced_chi2(
                    data, model, kwargs_noise=kwargs_noise, mask=likelihood_mask,
                )
                text = r"$\chi^2_\nu={:.2f}$".format(red_chi2)
                if show_reduced_chi2_arc_mask:
                    arc_masks = self._get_labelled_arc_masks(lens_image)
                    if len(arc_masks) == 0:
                        warnings.warn("No source arc mask found: only the total reduced chi2 is shown.")
                    else:
                        values = [('tot', red_chi2)]
                        for label, arc_mask in arc_masks:
                            values.append((label, lens_image.reduced_chi2(
                                data, model, kwargs_noise=kwargs_noise, mask=likelihood_mask*arc_mask,
                            )))
                        text = "\n".join(
                            r"$\chi^2_{{\nu,\rm {}}}={:.2f}$".format(*v) for v in values
                        )
                ax.text(0.05, 0.05, text, color='black', fontsize=self.base_fontsize-4, 
                        horizontalalignment='left', verticalalignment='bottom',
                        transform=ax.transAxes, bbox={'color': 'white', 'alpha': 0.8})
            i_row += 1

        if show_source and isinstance(lens_image, MPLensImage):
            ##### MULTI-PLANE SOURCE MODELS (one row per source plane) #####
            for i_src, (source_model_i, src_extent_i) in enumerate(mp_source_models):
                i_plane = i_src + 1
                norm_flux = self._get_norm_for_model(source_model_i, lock_colorbars)
                ax = axes[i_row, 0]
                ax.axis('off')
                ax = axes[i_row, 1]
                if source_model_i is not None:
                    im = ax.imshow(source_model_i, extent=src_extent_i,
                                   cmap=self.cmap_flux_alt, norm=norm_flux)
                    im.set_rasterized(True)
                    ax.set_title(f"source model (plane {i_plane})", fontsize=self.base_fontsize)
                    nice_colorbar(im, position='top', pad=0.4, size=0.2,
                                  colorbar_kwargs={'orientation': 'horizontal'})
                    if show_lens_lines:
                        for curve in caustics:
                            ax.plot(curve[0], curve[1], linewidth=0.8, color='white')
                        ax.set_xlim(src_extent_i[0], src_extent_i[1])
                        ax.set_ylim(src_extent_i[2], src_extent_i[3])
                else:
                    ax.axis('off')
                ax = axes[i_row, 2]
                ax.axis('off')
                i_row += 1

        elif show_source:
            norm_flux = self._get_norm_for_model(source_model, lock_colorbars)

            ##### UNLENSED AND UNCONVOLVED SOURCE MODEL #####
            ax = axes[i_row, 0]
            if ref_source is not None:
                im = ax.imshow(ref_source, extent=ref_src_extent, cmap=self.cmap_flux_alt, norm=norm_flux) #, vmax=vmax)
                im.set_rasterized(True)
                ax.set_title("ref. source", fontsize=self.base_fontsize)
                nice_colorbar(im, position='top', pad=0.4, size=0.2,
                              colorbar_kwargs={'orientation': 'horizontal'})
            else:
                ax.axis('off')
            ax = axes[i_row, 1]
            if source_model is not None:
                if masked_source_model is True and lens_image.SourceModel.has_pixels:
                    if lens_image.source_arc_mask is None:
                        source_arc_mask = likelihood_mask
                    else:
                        source_arc_mask = None  # will use the one from the lens_image instance
                    if source_mask_shape_parameter is None:
                        if lens_image.source_arc_mask is not None:
                            source_mask_shape_parameter = 1
                        else:
                            source_mask_shape_parameter = 0.05
                    source_mask = model_util.source_plane_mask_from_arc_mask(
                        lens_image, kwargs_result['kwargs_lens'],
                        alpha=source_mask_shape_parameter,
                        dilation_iterations=source_mask_dilation,
                        source_arc_mask=source_arc_mask,
                    )
                    if source_mask_border_fracion > 0:
                        source_mask_borders = model_util.border_mask(source_mask, border_fraction=source_mask_border_fracion)
                        source_mask[source_mask_borders == 0] = 0
                    source_model_to_show = np.ma.array(source_model, mask=(1-source_mask).astype(bool))
                else:
                    source_model_to_show = source_model
                im = ax.imshow(source_model_to_show, extent=src_extent, cmap=self.cmap_flux_alt, norm=norm_flux) #, vmax=vmax)
                im.set_rasterized(True)
            ax.set_title("source model", fontsize=self.base_fontsize)
            nice_colorbar(im, position='top', pad=0.4, size=0.2,
                          colorbar_kwargs={'orientation': 'horizontal'})
            if show_lens_lines:
                for curve in caustics:
                    ax.plot(curve[0], curve[1], linewidth=0.8, color='white')
                    # force x, y limits to stay the same as
                    ax.set_xlim(src_extent[0], src_extent[1])
                    ax.set_ylim(src_extent[2], src_extent[3])
            if ps_src_pos is not None:
                ax.scatter(*ps_src_pos, s=100, c='tab:green', marker='*', linewidths=0.5,
                           label="point source")
                ax.legend()
            ax = axes[i_row, 2]
            if ref_source is not None and source_model is not None and show_source_diff is True:
                diff = source_model - ref_source
                vmax_diff = ref_source.max() / 10.
                im = ax.imshow(diff, extent=src_extent,
                               cmap=self.cmap_res, norm=Normalize(-vmax_diff, vmax_diff))
                im.set_rasterized(True)
                ax.set_title(r"s${}_{\rm model}$ - s${}_{\rm ref}$", fontsize=self.base_fontsize)
                nice_colorbar_residuals(im, diff, position='top', pad=0.4, size=0.2,
                                        vmin=-vmax_diff, vmax=vmax_diff,
                                        colorbar_kwargs={'orientation': 'horizontal'})
            else:
                ax.axis('off')
            i_row += 1

        if show_lens_light:
            norm_flux = self._get_norm_for_model(lens_light_model, lock_colorbars)

            ##### UNLENSED AND UNCONVOLVED SOURCE MODEL #####
            ax = axes[i_row, 0]
            if ref_lens_light is not None:
                im = ax.imshow(ref_lens_light, extent=extent, cmap=self.cmap_flux_alt, norm=norm_flux) #, vmax=vmax)
                im.set_rasterized(True)
                ax.set_title("ref. lens light", fontsize=self.base_fontsize)
                nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                              colorbar_kwargs={'orientation': 'horizontal'})
            else:
                ax.axis('off')
            ax = axes[i_row, 1]
            im = ax.imshow(lens_light_model, extent=extent, cmap=self.cmap_flux_alt, norm=norm_flux) #, vmax=vmax)
            #im = ax.imshow(lens_light_model, extent=extent, cmap=self.cmap_flux_alt, norm=LogNorm(1e-5))
            im.set_rasterized(True)
            ax.set_title("lens light model", fontsize=self.base_fontsize)
            nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                          colorbar_kwargs={'orientation': 'horizontal'})
            ax = axes[i_row, 2]
            if ref_lens_light is not None:
                diff = lens_light_model - ref_lens_light
                vmax_diff = ref_lens_light.max() / 10.
                im = ax.imshow(diff, extent=extent, 
                               cmap=self.cmap_res, norm=Normalize(-vmax_diff, vmax_diff))
                im.set_rasterized(True)
                ax.set_title(r"l${}_{\rm model}$ - l${}_{\rm ref}$", fontsize=self.base_fontsize)
                nice_colorbar_residuals(im, diff, position='top', pad=0.4, size=0.2, 
                                        vmin=-vmax_diff, vmax=vmax_diff,
                                        colorbar_kwargs={'orientation': 'horizontal'})
            else:
                ax.axis('off')
            i_row += 1

        if show_lens_potential:

            ##### PIXELATED POTENTIAL PERTURBATIONS #####
            ax = axes[i_row, 0]
            if ref_potential is not None:
                im = ax.imshow(ref_potential * potential_mask, extent=extent,
                               vmin=vmin_pot, vmax=vmax_pot,
                               cmap=self.cmap_default)
                im.set_rasterized(True)
                ax.set_title(r"$\psi_{\rm pix, ref}$", fontsize=self.base_fontsize)
                nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                              colorbar_kwargs={'orientation': 'horizontal'})
                ax.imshow(likelihood_mask_nans, extent=extent, cmap='gray_r', vmin=0, vmax=1)
            else:
                ax.axis('off')

            ax = axes[i_row, 1]
            if masked_image_model is True:
                potential_model_to_show = np.ma.array(model, mask=(1-potential_mask).astype(bool))
            else:
                potential_model_to_show = potential_model
            im = ax.imshow(potential_model_to_show, extent=extent,
                           vmin=vmin_pot, vmax=vmax_pot,
                           cmap=self.cmap_default)
            ax.set_title(r"$\psi_{\rm pix}$", fontsize=self.base_fontsize)
            im.set_rasterized(True)
            nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                          colorbar_kwargs={'orientation': 'horizontal'})
            ax.imshow(likelihood_mask_nans, extent=extent, cmap='gray_r', vmin=0, vmax=1)

            ax = axes[i_row, 2]
            if ref_potential is not None and show_pot_diff is True:
                pot_abs_res = (ref_potential - potential_model) * potential_mask
                vmax = np.max(np.abs(ref_potential)) / 2.
                im = ax.imshow(pot_abs_res, extent=extent,
                               vmin=-vmax, vmax=vmax,
                               cmap=self.cmap_res)
                ax.set_title(r"$\psi_{\rm pix}$ - $\psi_{\rm pix, ref}$", fontsize=self.base_fontsize)
                nice_colorbar_residuals(im, pot_abs_res, position='top', pad=0.4, size=0.2, 
                                        vmin=-vmax, vmax=vmax,
                                        colorbar_kwargs={'orientation': 'horizontal'})
                im.set_rasterized(True)
                ax.imshow(likelihood_mask_nans, extent=extent, cmap='gray_r', vmin=0, vmax=1)
            else:
                ax.axis('off')
            i_row += 1

        if show_lens_others:

            ##### DEFLECTION ANGLES, SURFACE MASS DENSITY AND MAGNIFICATION #####
            ax = axes[i_row, 0]
            im = ax.imshow(alpha_x * potential_mask, cmap=self.cmap_deriv1, alpha=1, extent=extent)
            im.set_rasterized(True)
            if isinstance(lens_image, MPLensImage):
                title = r"total deflection ($x$, last plane)"
            elif only_pixelated_potential:
                title = r"$\alpha_{x,\rm pix}$"
            else:
                title = r"deflection field ($x$)"
            ax.set_title(title, fontsize=self.base_fontsize)
            nice_colorbar(im, position='top', pad=0.4, size=0.2,
                          colorbar_kwargs={'orientation': 'horizontal'})
            ax = axes[i_row, 1]
            im = ax.imshow(kappa * potential_mask, cmap=self.cmap_deriv2, norm=LogNorm(),
                           alpha=1, extent=extent)
            im.set_rasterized(True)
            if isinstance(lens_image, MPLensImage):
                title = r"convergence $\kappa$ (last plane)"
            elif only_pixelated_potential:
                title = r"$\kappa_{\rm pix}$"
            else:
                title = "convergence"
            ax.set_title(title, fontsize=self.base_fontsize)
            nice_colorbar(im, position='top', pad=0.4, size=0.2,
                          colorbar_kwargs={'orientation': 'horizontal'})
            ax = axes[i_row, 2]
            im = ax.imshow(magnification * potential_mask, cmap=self.cmap_default, norm=Normalize(-10, 10),
                           alpha=1, extent=extent)
            im.set_rasterized(True)
            if isinstance(lens_image, MPLensImage):
                title = r"magnification $\mu$ (last plane)"
            elif only_pixelated_potential:
                title = r"$\mu_{\rm pix}$"
            else:
                title = "magnification"
            ax.set_title(title, fontsize=self.base_fontsize)
            nice_colorbar(im, position='top', pad=0.4, size=0.2,
                          colorbar_kwargs={'orientation': 'horizontal'})
            i_row += 1

        if show_plot:
            plt.show()
        return fig
    

    def model_summary_multiplane(
            self,
            lens_image,
            kwargs_result,
            kwargs_noise=None,
            likelihood_mask=None,
            masked_residuals=True,
            show_shear_field=False,
            show_reduced_chi2=True,
            norm_kappa=LogNorm(1e-1, 1e1),
            extent_zoom=[-0.5, 0.5, -0.5, 0.5],
            kwargs_grid_source=None,
            linestyles_planes=[':', '-', '--', '-.', ':', '-'],
            colors_planes=['tab:purple', 'tab:cyan', 'tab:orange', 'tab:pink', 'tab:blue', 'tab:red'],
            supersampling_lens_lines=3,
        ):
        """
        Simple function with limited user-control to plot the details
        of a multi-plane lens model based on a MPLensImage instance.

        NOTE: This function will likely improve / be heavily revamped in the future.

        Here `kwargs_grid_source` can also be a list for each source plane
        """
        if not isinstance(lens_image, MPLensImage):
            raise ValueError("This function is only for multi-plane lens models.")
        if kwargs_noise is None:
            kwargs_noise = {}
        
        # get the total number of planes as we will iterate over it
        num_planes = lens_image.MPLightModel.number_light_planes

        # optional grid parameters of sources for each plane
        if not isinstance(kwargs_grid_source, (list, tuple)):
            kwargs_grid_source = [copy.deepcopy(kwargs_grid_source) for _ in range(num_planes - 1)]

        # create a figure with multiple subplots:
        # - the first row contains the data, the model and the normalized residuals, and the model with critical lines overlayed
        # - the second row contains the conjugate points, the convergence map, the (total) shear map as a vector field, and the magnification map
        # - the following rows are for each individual plane, each one showing, in order:
        #   - the data with the light in that plane subtracted
        #   - that light model in the image plane
        #   - that light model in its own plane
        #   - that light model in its own plane with caustics overlayed

        # Create the figure and axes following the same dimensions as the model_summary function
        n_cols = 4
        n_rows = 2 + num_planes
        figsize = (15, n_rows*5)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

        # Get the data and model images
        if hasattr(self, '_data'):
            data = self._data
        else:
            data = np.zeros(lens_image.Grid.number_pixel_axes)

        # Get the model image
        model = lens_image.model(
            **kwargs_result, 
        )

        # Get the residuals
        model_residuals, residuals = lens_image.normalized_residuals(
            data, model, kwargs_noise=kwargs_noise, mask=likelihood_mask,
        )
        if masked_residuals is True:
            residuals_to_show = model_residuals
        else:
            residuals_to_show = residuals
        # Get the extent of the image
        extent = lens_image.Grid.plt_extent
        # Get the critical lines and caustics
        clines_per_plane = []
        caustics_per_plane = []
        centers_per_plane = []
        for idx_plane in range(1, num_planes)[::-1]:
            clines, caustics, centers = model_util.critical_lines_caustics(
                lens_image, 
                kwargs_result['kwargs_mass'], 
                eta_flat=kwargs_result['eta_flat'], 
                return_lens_centers=True,
                k_plane=idx_plane,
                supersampling=supersampling_lens_lines,
            )
            clines_per_plane.append(clines)
            caustics_per_plane.append(caustics)
            centers_per_plane.append(centers)
        # Get the convergence map
        # x_grid, y_grid = lens_image.Grid.pixel_coordinates
        x_grid_highres, y_grid_highres = lens_image.Grid.create_model_grid(
            pixel_scale_factor=0.2
        ).pixel_coordinates
        kappa = lens_image.MPMassModel.kappa(
            x_grid_highres, y_grid_highres, 
            kwargs_result['eta_flat'],
            kwargs_result['kwargs_mass'], 
        )
        kappa = kappa[-1]
        # Get the magnification map
        magnification = lens_image.MPMassModel.magnification(
            x_grid_highres, y_grid_highres, 
            kwargs_result['eta_flat'],
            kwargs_result['kwargs_mass'], 
        )
        magnification = magnification[-1]
        # Get the shear field
        if show_shear_field:
            shear_field = model_util.total_shear_deflection_field(
                lens_image, 
                kwargs_result['kwargs_mass'], 
                eta_flat=kwargs_result['eta_flat'],
                num_pixels=20,
                k_plane=-1,
            )
        else:
            shear_field = None
        # Get the conjugate points
        conj_points_per_plane = lens_image.conjugate_points
        no_conj_points = all([cp is None for cp in conj_points_per_plane])
        traced_conj_points_per_plane = []
        for idx_plane in range(1, num_planes):
            traced_conj_points = lens_image.trace_conjugate_points(
                kwargs_result['eta_flat'],
                kwargs_result['kwargs_mass'], 
                N=idx_plane, k_mass=None,
            )
            traced_conj_points_per_plane.append(traced_conj_points)
        # print("conjugate points:", conj_points_per_plane)
        # print("traced conjugate points:", traced_conj_points_per_plane)

        # We also get the convergence and lens light in plane 0 to compare their isocontours
        # Get the lens light model
        if not lens_image.MPLightModel.light_models[0].has_pixels:
            main_lens_light = lens_image.MPLightModel.light_models[0].surface_brightness( 
                x_grid_highres, y_grid_highres, 
                kwargs_result['kwargs_light'][0], 
                pixels_x_coord=None, pixels_y_coord=None,  # NOTE: this means it would not work with a pixelated ,
            )
        else:
            # TODO: this has not been tested
            main_lens_light = lens_image.model(
                k_light=[[0]],
                **kwargs_result,
            )
            main_lens_light = main_lens_light[0]
        main_lens_mass = lens_image.MPMassModel.mass_models[0].kappa(
            x_grid_highres, y_grid_highres, 
            kwargs_result['kwargs_mass'][0], 
        )
        
        # Populate the figure
        # Data
        ax = axes[0, 0]
        im = ax.imshow(data, extent=extent, cmap=self.cmap_flux, norm=self.norm_flux)
        im.set_rasterized(True)
        ax.set_title("Data", fontsize=self.base_fontsize)
        nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                      colorbar_kwargs={'orientation': 'horizontal'})
        
        # Model
        ax = axes[0, 1]
        im = ax.imshow(model, extent=extent, cmap=self.cmap_flux, norm=self.norm_flux)
        im.set_rasterized(True)
        self._plot_masks_contours(
            ax, lens_image, likelihood_mask=likelihood_mask, extent=extent, color='white', alpha=0.4,
        )
        ax.set_title("Model", fontsize=self.base_fontsize)
        nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                      colorbar_kwargs={'orientation': 'horizontal'})
        
        # Residuals
        ax = axes[0, 2]
        im = ax.imshow(residuals_to_show, cmap=self.cmap_res, extent=extent, norm=self.norm_res)
        im.set_rasterized(True)
        self._plot_masks_contours(
            ax, lens_image, likelihood_mask=likelihood_mask, extent=extent, color='black', alpha=0.6,
        )
        if likelihood_mask is not None and masked_residuals is False:
            ax.contour(likelihood_mask, extent=extent, levels=[0], 
                       colors='black', alpha=0.5, linewidths=0.5)
            
        ax.set_title(r"(f${}_{\rm data}$ - f${}_{\rm model})/\sigma$", fontsize=self.base_fontsize)
        nice_colorbar_residuals(im, residuals_to_show, position='top', pad=0.4, size=0.2, 
                                vmin=self.norm_res.vmin, vmax=self.norm_res.vmax,
                                colorbar_kwargs={'orientation': 'horizontal'})
        if show_reduced_chi2:
            red_chi2 = lens_image.reduced_chi2(
                data, model, kwargs_noise=kwargs_noise, mask=likelihood_mask,
            )
            text = r"$\chi^2_\nu={:.2f}$".format(red_chi2)
            ax.text(0.05, 0.05, text, color='black', fontsize=self.base_fontsize-4, 
                    horizontalalignment='left', verticalalignment='bottom',
                    transform=ax.transAxes, bbox={'color': 'white', 'alpha': 0.8})
        
        # Model with critical lines overlayed
        ax = axes[0, 3]
        im = ax.imshow(data, extent=extent, cmap=self.cmap_bw, norm=self.norm_flux)
        im.set_rasterized(True)
        ax.set_title("Data + critical lines", fontsize=self.base_fontsize)
        nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                      colorbar_kwargs={'orientation': 'horizontal'})
        if likelihood_mask is not None:
            ax.contour(likelihood_mask, extent=extent, levels=[0], 
                       colors='black', alpha=0.5, linewidths=0.5)
        for i, clines in enumerate(clines_per_plane[::-1]):
            src_plane_idx = i + 1
            for j, curve in enumerate(clines):
                ax.plot(curve[0], curve[1], linewidth=2, color=colors_planes[src_plane_idx], linestyle=linestyles_planes[src_plane_idx], 
                        label=f"Source in plane {src_plane_idx}" if j == 0 else None)
        ax.scatter(*centers, s=20, c='gray', marker='+', linewidths=0.5)
        ax.legend()
        # tighten the layout and show the figure
        fig.tight_layout()

        # Conjugate points
        ax = axes[1, 0]
        if not no_conj_points:
            im = ax.imshow(data, extent=extent, cmap=self.cmap_bw, norm=self.norm_flux, 
                           alpha=1)
            nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                          colorbar_kwargs={'orientation': 'horizontal'},
                          invisible=True)
            self._plot_conjugate_points_in_ax(
                ax, num_planes, 
                conj_points_per_plane, 
                traced_conj_points_per_plane,
                extent, extent_zoom=None,
                colors_planes=colors_planes[1:],
            )
            ax.legend(loc='best', fontsize=8)
            ax.set_title("Data + conjugate points", fontsize=self.base_fontsize)
        else:
            ax.axis('off')
            # ax.set_title("No conjugate points", fontsize=self.base_fontsize)
        
        # Zoom-in on the traced conjuate points, or the shear field
        ax = axes[1, 1]
        if show_shear_field:
            x_field, y_field, gx_field, gy_field = shear_field
            ax.quiver(
                x_field, y_field,
                gx_field, gy_field, 
                scale=3, 
                width=0.1,
                scale_units='xy', 
                units='xy',
                pivot='middle',
                headaxislength=0, headlength=0,
                color='black', alpha=0.3,
            )
            ax.set_aspect('equal')
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_title(f"Shear field (w.r.t. plane {num_planes-1})", fontsize=self.base_fontsize)
        else:
            im = ax.imshow(data, extent=extent, cmap=self.cmap_bw, norm=self.norm_flux, alpha=0)  # zero opacity
            nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                          colorbar_kwargs={'orientation': 'horizontal'},
                          invisible=True)
            self._plot_conjugate_points_in_ax(
                ax, num_planes, 
                conj_points_per_plane, traced_conj_points_per_plane,
                extent, extent_zoom=extent_zoom,
                colors_planes=colors_planes[1:],
            )
            ax.legend(loc='best', fontsize=8)

        # Convergence map
        ax = axes[1, 2]
        im = ax.imshow(kappa, extent=extent, cmap=self.cmap_default, norm=norm_kappa)
        im.set_rasterized(True)
        ax.set_title(r"Convergence $\kappa$ (image plane)", fontsize=self.base_fontsize)
        nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                      colorbar_kwargs={'orientation': 'horizontal'})
        # overlay the contours of the lens light and mass models
        contour_with_legend(
            ax,
            [
                main_lens_mass, 
                main_lens_light,
            ], 
            [
                dict(extent=extent, levels=10,
                     colors='black', alpha=0.5,
                     linewidths=0.5, linestyles='-',
                     label="Main lens mass"),
                dict(extent=extent, levels=5,
                     colors='black', alpha=0.5,
                     linewidths=1, linestyles='--',
                     label="Main lens light"),
            ], 
            logscale=True,
        )

        # Magnification map
        ax = axes[1, 3]
        im = ax.imshow(magnification, extent=extent, cmap=self.cmap_default, norm=Normalize(-20, 20), alpha=0.7)
        im.set_rasterized(True)
        ax.set_title(r"Magnification $\mu$ " + f"(w.r.t. plane {num_planes-1})", fontsize=self.base_fontsize)
        nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                      colorbar_kwargs={'orientation': 'horizontal'})
        
        # The remaining axes are the same for each single plane that contains light (lens or source) models
        for i, idx_plane in enumerate(range(num_planes)):
            i_row = i + 2
            axes_row = axes[i_row, :]
            kwargs_grid_source_i = kwargs_grid_source[i-1] if i > 1 else None  # skip lens light plane
            self._plot_data_with_single_plane_model(
                axes_row,
                idx_plane,
                data,
                lens_image,
                kwargs_result,
                extent,
                kwargs_grid_source=kwargs_grid_source_i,
                linestyle=linestyles_planes[i],
                color=colors_planes[i],
            )

        fig.tight_layout()
        return fig

    def plot_conjugate_points(
            self,
            mp_lens_image, 
            kwargs_result, 
            num_zooms=1, 
            extent=None,
            extent_zoom=None,
            redshifts_conjugate_points=None,
            ref_source_plane_positions=None,
            index_source_plane_lines=1,
            supersampling_critical_lines=2,
            show_plot=True, 
            fig_width=15,
        ):
        if num_zooms > 1:
            assert len(extent_zoom) == num_zooms
            extent_zoom_list = extent_zoom
        else:
            if len(extent_zoom) == 4:
                extent_zoom_list = [extent_zoom]
            else:
                extent_zoom_list = extent_zoom
        if not isinstance(index_source_plane_lines, (list, tuple)):
            index_source_plane_lines = [index_source_plane_lines]
        # Create the figure and axes following the same dimensions as the model_summary function
        n_cols = 1
        n_rows = 1 + num_zooms
        figsize = (fig_width, fig_width/3.*n_rows)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_rows == 1:
            axes = [axes]
        # get the total number of planes as we will iterate over it
        num_planes = mp_lens_image.MPLightModel.number_light_planes
        # get the model extent
        if extent is None:
            extent = mp_lens_image.Grid.plt_extent
        # Get the conjugate points
        conj_points_per_plane = mp_lens_image.conjugate_points
        #no_conj_points = all([cp is None for cp in conj_points_per_plane])
        traced_conj_points_per_plane = []
        for idx_plane in range(1, num_planes):
            traced_conj_points = mp_lens_image.trace_conjugate_points(
                kwargs_result['eta_flat'],
                kwargs_result['kwargs_mass'], 
                N=idx_plane, 
                k_mass=None,
            )
            traced_conj_points_per_plane.append(traced_conj_points)
        clines_per_plane = []
        for idx_plane in index_source_plane_lines:
            clines, _ = model_util.critical_lines_caustics(
                mp_lens_image, 
                kwargs_result['kwargs_mass'], 
                eta_flat=kwargs_result['eta_flat'], 
                return_lens_centers=False,
                k_plane=idx_plane+1,
                supersampling=supersampling_critical_lines,
            )
            clines_per_plane.append((idx_plane, clines))
        # create a large color palette with a variety of colors
        colors_per_planes = mpl.color_sequences['tab20'] + mpl.color_sequences['Pastel1'] + mpl.color_sequences['Pastel2']
        # if the data has been set, also show the data
        data = self._data if hasattr(self, '_data') else None
        for i, ax in enumerate(axes):
            if data is not None:
                im = axes[0].imshow(data, extent=mp_lens_image.Grid.plt_extent, 
                                    cmap=self.cmap_bw, norm=self.norm_flux, alpha=0.8)
                im.set_rasterized(True)
            self._plot_conjugate_points_in_ax(
                ax, num_planes, 
                conj_points_per_plane, 
                traced_conj_points_per_plane,
                extent, 
                extent_zoom=extent_zoom_list[i-1] if i > 0 else None,
                colors_planes=colors_per_planes,
                redshift_per_plane=redshifts_conjugate_points,
                ref_traced_conj_points_per_plane=ref_source_plane_positions,
            )
            for idx_plane, clines in clines_per_plane:
                for j, curve in enumerate(clines):
                    ax.plot(curve[0], curve[1], 
                            color=colors_per_planes[idx_plane],   # -1 because colors_per_planes starts at 0
                            linestyle='--', linewidth=1.5, alpha=1, 
                            label=f"Critical lines for z={redshifts_conjugate_points[idx_plane] if redshifts_conjugate_points is not None else -1.:.3f}" if j == 0 else None)
            ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
            if i == 0:
                ax.set_title("Base view")
            else:
                ax.set_title(f"Zoom-in view {i}")
        fig.tight_layout()
        if show_plot:
            plt.show()
        return fig

    def imshow_flux(self, ax, image, colorbar=True):
        im = ax.imshow(image, cmap=self.cmap_flux, norm=self.norm_flux)
        if colorbar is True:
            nice_colorbar(im)


    def _get_norm_for_model(self, model, lock_colorbars):
        if lock_colorbars is True and self.norm_flux is None:
            if self.flux_log_scale is True:
                norm_flux = LogNorm(model.min(), model.max())
            else:
                norm_flux = Normalize(model.min(), model.max())
        else:
            norm_flux = self.norm_flux
        return norm_flux
    
    @staticmethod
    def _get_labelled_arc_masks(lens_image):
        """Return a list of (label, mask), one per source arc mask set in lens_image."""
        if isinstance(lens_image, MPLensImage):
            # planes without arc mask have a mask filled with ones
            return [
                (rf"arc\,{i}", np.asarray(mask, dtype=float))
                for i, mask in enumerate(lens_image.source_arc_masks)
                if i > 0 and not np.all(mask)
            ]
        mask = getattr(lens_image, 'source_arc_mask', None)  # not defined for LensImage3D
        return [] if mask is None else [('arc', np.asarray(mask, dtype=float))]

    @staticmethod
    def _plot_masks_contours(ax, lens_image, likelihood_mask=None, extent=None, alpha=0.5, color='red'):
        if likelihood_mask is not None:
            ax.contour(likelihood_mask, extent=extent, levels=[0], 
                    colors=color, alpha=alpha, linewidths=1.5, linestyles='-',
                    label="Likelhood mask")
        if not all([m is None for m in lens_image.source_arc_masks]):
            for j, mask in enumerate(lens_image.source_arc_masks):
                ax.contour(mask, extent=extent, levels=[0], 
                        colors=color, alpha=alpha, linewidths=1.5, linestyles=':',
                        label="Source arc mask" if j == 0 else None)

    @staticmethod
    def _plot_conjugate_points_in_ax(
            ax, num_planes, 
            conj_points_per_plane,
            traced_conj_points_per_plane, 
            extent, 
            extent_zoom=None,
            colors_planes=['tab:orange', 'tab:purple', 'tab:cyan', 'tab:pink', 'tab:blue', 'tab:red'],
            redshift_per_plane=None,
            ref_traced_conj_points_per_plane=None,
        ):
        for idx_plane in range(num_planes-1):
            if conj_points_per_plane[idx_plane] is None:
                continue
            color = colors_planes[idx_plane % len(colors_planes)]
            cps = conj_points_per_plane[idx_plane].T
            tcps = traced_conj_points_per_plane[idx_plane].T
            # check if the conjugate points are in the extent
            extent_check = extent_zoom if extent_zoom is not None else extent
            if not (np.any(
                    ((extent_check[0] < cps[0]) & (cps[0] < extent_check[1])) &
                    ((extent_check[2] < cps[1])) & (cps[1] < extent_check[3])
                ) or np.any(
                    ((extent_check[0] < tcps[0]) & (tcps[0] < extent_check[1])) &
                    ((extent_check[2] < tcps[1])) & (tcps[1] < extent_check[3])
                )):
                continue
            # plot the conjugate points and traced conjugate points
            label = f"Plane {idx_plane+1}"
            if redshift_per_plane is not None:
                label += f" (z={redshift_per_plane[idx_plane]:.3f})"
            ax.scatter(*cps, s=140, edgecolors=color, marker='o', linewidths=2, facecolors='none',
                       label=label)
            ax.scatter(*tcps, s=400 if extent_zoom else 140, facecolors='none', edgecolors=color, marker='*', linewidths=2)
            if (ref_traced_conj_points_per_plane is not None
                and ref_traced_conj_points_per_plane[idx_plane] is not None):
                ref_tcps = ref_traced_conj_points_per_plane[idx_plane].T
                ax.scatter(*ref_tcps, s=400 if extent_zoom else 140, facecolors=color, edgecolors='none', marker='*', linewidths=0)
            for conj_point, traced_conj_point in zip(conj_points_per_plane[idx_plane], traced_conj_points_per_plane[idx_plane]):
                conj_point_arrow = FancyArrowPatch(
                    (traced_conj_point[0], traced_conj_point[1]), 
                    (conj_point[0], conj_point[1]), 
                    arrowstyle=ArrowStyle("Fancy", head_length=1, head_width=1, tail_width=1), 
                    color=color, lw=2, alpha=0.2, clip_on=True,
                )
                ax.add_patch(conj_point_arrow)
        ax.set_aspect('equal')
        lim_extent = extent_zoom if extent_zoom is not None else extent
        ax.set_xlim(lim_extent[0], lim_extent[1])
        ax.set_ylim(lim_extent[2], lim_extent[3])
        
    def _plot_data_with_single_plane_model(
        self,
        axes_row,
        k_plane,
        data,
        lens_image,
        kwargs_result,
        extent,
        kwargs_grid_source=None,
        linestyle='-',
        color='tab:blue',
        ):
        """Populate axes (single row) with, in order:
           - the data with the light in that plane subtracted
           - that light model in the image plane
           - that light model in its own plane
           - that light model in its own plane with caustics overlayed
        """
        # Get the lensed source model of the required plane
        observed_light_model = lens_image.model(
            k_planes=k_plane,
            **kwargs_result,
        )
        # Subtract the lensed source model from the data
        data_subtracted = data - observed_light_model
        # Get the unlensed source model of the required plane
        if k_plane > 0:
            plane_has_pixels = lens_image.MPLightModel.light_models[k_plane].has_pixels
            if plane_has_pixels:
                # TODO: the following complicated code should be implemented wthin MPLensImage (similar to LensImage)
                # get the adapted coordinates axes
                x_coord, y_coord, orig_extent_tmp = lens_image.get_source_coordinates(
                    kwargs_result['eta_flat'],
                    kwargs_result['kwargs_mass'],
                )
                # select the right plane
                x_coord, y_coord = x_coord[k_plane], y_coord[k_plane]
                orig_extent_tmp = orig_extent_tmp[k_plane]  # NOTE: this is not a "plot" extent (misses half pixels at each end)
            else:
                x_coord, y_coord = None, None
            if kwargs_grid_source is not None:
                grid_src = lens_image.Grid.create_model_grid(**kwargs_grid_source)
                x_grid_src, y_grid_src = grid_src.pixel_coordinates
                orig_extent = grid_src.plt_extent
            elif plane_has_pixels:
                # create a 2d grid out of the axes
                x_grid_src, y_grid_src = np.meshgrid(x_coord, y_coord)
                # transform the proper extent to the one usable with imshow 
                pix_scl_x = jnp.abs(orig_extent_tmp[0]-orig_extent_tmp[1])
                pix_scl_y = jnp.abs(orig_extent_tmp[2]-orig_extent_tmp[3])
                half_pix_scl = jnp.sqrt(pix_scl_x*pix_scl_y) / 2.
                orig_extent = [
                    orig_extent_tmp[0]-half_pix_scl, orig_extent_tmp[1]+half_pix_scl, 
                    orig_extent_tmp[2]-half_pix_scl, orig_extent_tmp[3]+half_pix_scl
                ]
            else:
                # fall-back case when no grid is provided nor found
                x_grid_src, y_grid_src = lens_image.ImageNumerics.coordinates_evaluate  # NOTE: coordinates are 1d here
                orig_extent = extent
            original_light_model = lens_image.MPLightModel.light_models[k_plane].surface_brightness(
                x_grid_src, y_grid_src, 
                kwargs_result['kwargs_light'][k_plane],
                pixels_x_coord=x_coord,
                pixels_y_coord=y_coord,
            ) * lens_image.Grid.pixel_area
            # if original_light_model.ndim == 1:
            #     original_light_model = lens_image.ImageNumerics.re_size_convolve(
            #         original_light_model, unconvolved=True, input_as_list=False,
            #     )
        else:
            # for the lens plane, we do not have a source model
            # original_light_model = lens_image.model(
            #     k_planes=k_plane,
            #     unconvolved=True,
            #     **kwargs_result,
            # )
            # orig_extent = extent
            x_grid_model, y_grid_model = lens_image.ImageNumerics.coordinates_evaluate  # NOTE: coordinates are 1d here
            original_light_model = lens_image.MPLightModel.light_models[0].surface_brightness(
                x_grid_model, y_grid_model, 
                kwargs_result['kwargs_light'][0],
                pixels_x_coord=None,
                pixels_y_coord=None,
            ) * lens_image.Grid.pixel_area
            orig_extent = extent
        
        # typically when we used lens_image.ImageNumerics.coordinates_evaluate
        if original_light_model.ndim == 1:
            n_side = int(np.sqrt(original_light_model.size))
            original_light_model = original_light_model.reshape((n_side, n_side))

        # Get the caustics
        _, caustics = model_util.critical_lines_caustics(
            lens_image, 
            kwargs_result['kwargs_mass'], 
            eta_flat=kwargs_result['eta_flat'], 
            return_lens_centers=False,
            k_plane=k_plane,
            supersampling=6,
        )

        # Get the traced conjugate points
        traced_conj_points = lens_image.trace_conjugate_points(
            kwargs_result['eta_flat'],
            kwargs_result['kwargs_mass'], 
            N=k_plane,
        )

        # Source-subtracted data
        ax = axes_row[0]
        im = ax.imshow(data_subtracted, extent=extent, cmap=self.cmap_flux, norm=self.norm_flux)
        im.set_rasterized(True)
        ax.set_title(f"Subtracted model in plane {k_plane}", fontsize=self.base_fontsize)
        nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                      colorbar_kwargs={'orientation': 'horizontal'})
        
        # Light model in image plane
        ax = axes_row[1]
        im = ax.imshow(observed_light_model, extent=extent, cmap=self.cmap_flux, norm=self.norm_flux)
        im.set_rasterized(True)
        ax.set_title(f"Obs. light model in plane {k_plane}", fontsize=self.base_fontsize)
        nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                      colorbar_kwargs={'orientation': 'horizontal'})
        
        # Light model in "original form"
        ax = axes_row[2]
        im = ax.imshow(original_light_model, extent=orig_extent, cmap=self.cmap_flux_alt, norm=self.norm_flux)
        im.set_rasterized(True)
        if k_plane > 0:
            ax.set_title(f"Unlensed model in plane {k_plane}", fontsize=self.base_fontsize)
        else:
            ax.set_title(f"Unconvolved model in plane {k_plane}", fontsize=self.base_fontsize)
        nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                        colorbar_kwargs={'orientation': 'horizontal'})
            
        # Source model with caustics overlayed )
        ax = axes_row[3]
        if k_plane > 0:
            im = ax.imshow(original_light_model, extent=orig_extent, cmap=self.cmap_bw, norm=self.norm_flux)
            im.set_rasterized(True)
            nice_colorbar(im, position='top', pad=0.4, size=0.2, 
                          colorbar_kwargs={'orientation': 'horizontal'})
            ax.set_title(f"With caustics + conj. points", fontsize=self.base_fontsize)
            # FIXME: caustics are not plotted correctly
            for j, curve in enumerate(caustics):
                # print(j, curve)
                ax.plot(curve[0], curve[1], linewidth=2, color=color, linestyle=linestyle)
            ax.scatter(*traced_conj_points.T, c=color, s=300, marker='*', linewidths=1, edgecolors='white', facecolors=color)
            ax.set_xlim(orig_extent[0], orig_extent[1])
            ax.set_ylim(orig_extent[2], orig_extent[3])
            ax.set_aspect('equal')
        else:
            ax.axis('off')
