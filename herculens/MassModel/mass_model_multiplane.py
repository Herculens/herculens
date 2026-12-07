# Describes a collection of mass models used for multi-plane lensing
#
# Copyright (c) 2024, herculens developers and contributors

__author__ = 'krawczyk', 'martin-millon', 'aymgal'

import numpy as np
import jax
import jax.numpy as jnp
from functools import partial
from scipy.constants import arcsec

try:
    import jax_cosmo as jc
except ImportError as e:
    jc = None

from herculens.MassModel.mass_model import MassModel, ZeroMassModel


def _is_jax_cosmo(cosmology):
    """Check if the cosmology object is a jax_cosmo.Cosmology instance."""
    if jc is None:
        has_jc_attr = hasattr(cosmology, '_Omega_c') and hasattr(cosmology, '_workspace')
        if has_jc_attr:
            raise ImportError("The passed cosmology instance seems like a jax_cosmo.Cosmology instance. However, jax_cosmo is not installed. Please install jax_cosmo to use this function.")
        return False
    return isinstance(cosmology, jc.Cosmology)


def _ang_dist(cosmology, z):
    """Angular diameter distance D_A(0, z) as a scalar.
    Works with both astropy and jax_cosmo cosmology objects.
    Return distances in Mpc
    """
    if _is_jax_cosmo(cosmology):
        a = 1.0 / (1.0 + z)
        return jnp.squeeze(jc.background.angular_diameter_distance(cosmology, a) / cosmology.h)
    else:
        return cosmology.angular_diameter_distance(z).value


def _ang_dist_z1z2(cosmology, z1, z2):
    """Angular diameter distance D_A(z1, z2) as a scalar.
    Works with both astropy and jax_cosmo cosmology objects.
    Return distances in Mpc
    """
    if _is_jax_cosmo(cosmology):
        return jnp.squeeze(jc.background.angular_diameter_distance_z1z2(cosmology, z1, z2) / cosmology.h)
    else:
        return cosmology.angular_diameter_distance_z1z2(z1, z2).value



# def ray_shooting_static_for_scan(
#         alpha_list,
#         eta_matrix_t,
#         carry,
#         j,
#     ):
#     xs, ys = carry
#     dx, dy = jax.lax.switch(j, alpha_list, xs[j], ys[j])
#     etas_j = jax.lax.dynamic_slice(eta_matrix_t, (0, j), (len(alpha_list)+1, 1))
#     xs = xs - etas_j * dx
#     ys = ys - etas_j * dy
#     return (xs, ys), None


class MPMassModel(object):
    def __init__(
            self,
            mp_mass_model_list,
            deflection_scaling_convention='standard',
            **mass_model_kwargs,
        ):
        '''
        Create a MPMassModel object.

        Parameters
        ----------
        mp_mass_model_list : list of str
            List of lists containing Lens model profiles for each plane of
            the lens system. One inner list per plane with the outer list
            sorted by distance from observer.
            If a mass plane has no mass model associated to it, use None.
        mass_model_kwargs : dictionary for settings related to PIXELATED
            profiles.
        deflection_scaling_convention : str, optional
            Either 'standard' or 'glee'. Determines the convention used for
            the eta matrix. The default is 'standard' (see build_eta_matrix() docstring).
            If 'glee' is used, the eta matrix is built by assuming additional
            distance ratio factors as is done in the GLEE lens modelling software.
            The default is 'standard'.
        '''
        string_input = all([isinstance(mm, list) or mm is None for mm in mp_mass_model_list])
        instance_input = all([isinstance(mm, MassModel) or mm is None for mm in mp_mass_model_list])
        if deflection_scaling_convention.lower() not in ('standard', 'glee'):
            raise ValueError(
                "MPMassModel convention must be either 'standard' or 'glee'."
            )
        else:
            self._scaling_conv = deflection_scaling_convention.lower()
        zero_mass = ZeroMassModel()
        if string_input:
            self.mass_models = [MassModel(mm, **mass_model_kwargs) if mm is not None else zero_mass for mm in mp_mass_model_list]
            self.mp_profile_type_list = mp_mass_model_list
        elif instance_input:
            self.mass_models = [mm if mm is not None else zero_mass for mm in mp_mass_model_list]
            self.mp_profile_type_list = [mm.func_list if mm is not None else None for mm in mp_mass_model_list]
        else:
            raise ValueError(
                "MPMassModel needs to be initialized either with a list of lists of strings (or None), "
                "or directly with a list of (single plane) MassModel instances (or None)."
            )
        self.number_mass_planes = len(self.mass_models)
        if self._scaling_conv == 'glee':
            # Eta will be passed in flattened to `ray_shooting`, use these
            # index values to un-flatten it back into an array
            self.eta_idx = np.triu_indices(self.number_mass_planes + 1, k=1)
            # The know values for the un-flattened eta array
            self.base_eta = jnp.zeros((self.number_mass_planes + 1, self.number_mass_planes + 1))
        else:
            # Eta will be passed in flattened to `ray_shooting`, use these
            # index values to un-flatten it back into an array
            self.eta_idx = np.triu_indices(self.number_mass_planes + 1, k=2)
            # The know values for the un-flattened eta array
            self.base_eta = jnp.eye(self.number_mass_planes + 1, k=1)

    @property
    def has_pixels(self):
        # An list of bools indicating if a plane contains an pixelated mass model
        if not hasattr(self, '_has_pixels'):
            self._has_pixels = [mass_model.has_pixels if mass_model is not None else False for mass_model in self.mass_models]
        return self._has_pixels

    @property
    def has_mass(self):
        if not hasattr(self, '_has_mass'):
            # An list of bools indicating if a plane contains a mass model
            self._has_mass = [not isinstance(mass_model, ZeroMassModel) for mass_model in self.mass_models]
        return self._has_mass

    @property
    def indices_planes_with_mass(self):
        if not hasattr(self, '_indices_planes_with_mass'):
            # An list of bools indicating if a plane contains a mass model
            self._indices_planes_with_mass = [i for i in range(self.number_mass_planes) if self.has_mass[i]]
        return self._indices_planes_with_mass

    @partial(jax.jit, static_argnums=(0, 5, 6))
    def ray_shooting(self, x, y, eta_flat, kwargs, N=None, k=None):
        '''Maps image to source position (inverse deflection) on each mass plane

        Parameters
        ----------
        x : jax.numpy array
            x-position (preferentially arcsec)
        y : jax.numpy array
            y-position (preferentially arcsec)
        eta_flat : jax.numpy array
            upper triangular elements of eta matrix, values defined as
            eta_ij = D_ij D_i+1 / D_j D_ii+1 where D_ij is the angular diameter
            distance between redshifts i and j. Only include values where
            j > i+1. This convention implies that all einstein radii are defined
            with respect to the **next** mass plane back (**not** the last plane in the stack).
        kwargs: list of list
            List of lists of parameter dictionaries of lens mass model parameters
            corresponding to each mass plane.
        N : int, optional
            number of planes to ray trace (front to back, starting at 1), by default None
        k : list of list, optional
            only evaluate the k-th lens model (list of list of index values) for a particular
            plane, by default None

        Returns
        -------
        x_deflected : jax.numpy array
            x source plane positions on each mass plane (first index of each corresponds to
            mass plane)
        y_deflected : jax.numpy array
            y source plane positions on each mass plane (first index of each corresponds to
            mass plane)
        '''
        if (N is None) or (N > self.number_mass_planes):
            N = self.number_mass_planes
        if k is None:
            k = [None] * N
        # un-flatten eta_flat into full eta array
        etas_t = self.base_eta.at[self.eta_idx].set(eta_flat)[:-1, :(N + 1)].T

        # create output array
        xs = jnp.stack([x] * (N + 1), axis=0)
        ys = jnp.stack([y] * (N + 1), axis=0)

        # iterate the lensing equation for each mass plane
        for j in range(N):
            dx, dy = self.mass_models[j].alpha(
                xs[j],
                ys[j],
                kwargs=kwargs[j],
                k=k[j]
            )
            etas_j = etas_t[:, j:j + 1]
            xs = xs - etas_j * dx
            ys = ys - etas_j * dy

        # WIP: the following code is better jax code but can still be improved
        # alpha_list = [
        #     partial(
        #         self.mass_models[j].alpha,
        #         kwargs=kwargs[j],
        #         k=k[j],
        #     ) for j in range(N)
        # ]
        # # recursive function with keywords filled in
        # partial_ray_shooting = partial(
        #     ray_shooting_static_for_scan,
        #     alpha_list,
        #     etas_t,
        # )
        # # run recursion function
        # xs = jnp.stack([x] * (N + 1), axis=0)
        # ys = jnp.stack([y] * (N + 1), axis=0)
        # (xs, ys), _ = jax.lax.scan(
        #     partial_ray_shooting,
        #     (xs, ys),
        #     jnp.arange(N, dtype=int),
        # )

        return xs, ys

    def _ray_shooting_slice(self, x, y, eta_flat, kwargs):
        '''Helper function that give *scalar* inputs of x and y give a *vector*
        output for each mass plane. Used for the vectorization of the `A` method'''
        return jnp.stack(
            self.ray_shooting(jnp.array([x]), jnp.array([y]), eta_flat, kwargs)
        ).T.squeeze()

    def _A_stack(self, x, y, eta_flat, kwargs, kind='auto'):
        '''Helper function that takes the jacobian of the ray shooting give *scalar*
        inputs for x and y and returns a 2x2 array.'''
        if kind == 'auto':
            return jnp.stack(
                jax.jacfwd(
                    self._ray_shooting_slice,
                    argnums=(0, 1)
                )(x, y, eta_flat, kwargs)
            )
        elif kind == 'direct':
            N = self.number_mass_planes
            A = jnp.kron(jnp.eye(2), jnp.ones((N + 1, 1))).reshape(2, N + 1, 2)
            xs, ys = self.ray_shooting(jnp.array([x]), jnp.array([y]), eta_flat, kwargs)
            etas_t = self.base_eta.at[self.eta_idx].set(eta_flat)[:-1, :(N + 1)].T
            for j in range(N):
                if self.has_mass[j]:
                    hxx, hxy, hyx, hyy = self.mass_models[j].hessian(
                        xs[j][0],
                        ys[j][0],
                        kwargs[j]
                    )
                else:
                    hxx, hxy, hyx, hyy = 0., 0., 0., 0.
                etas_j = etas_t[:, j:j + 1]
                A_H = A[:, j, :] @ jnp.array([[hxx, hxy], [hyx, hyy]])
                A = A - jnp.kron(A_H, etas_j).reshape(2, N + 1, 2)
            return A

    @partial(jax.jit, static_argnums=(0, 5))
    def A(self, x, y, eta_flat, kwargs, kind='auto'):
        '''
        Area distortion matrix of the lens mapping.

        Parameters
        ----------
        x : jax.numpy array
            x-position (preferentially arcsec)
        y : jax.numpy array
            y-position (preferentially arcsec)
        eta_flat : jax.numpy array
            upper triangular elements of eta matrix, values defined as
            eta_ij = D_ij D_i+1 / D_j D_ii+1 where D_ij is the angular diameter
            distance between redshifts i and j. Only include values where
            j > i+1. This convention implies that all einstein radii are defined
            with respect to the **next** mass plane back (**not** the last plane in
            the stack).
        kwargs: list of list
            List of lists of parameter dictionaries of lens mass model parameters
            corresponding to each mass plane.
        kind : str, optional
            either "auto" or "direct". Determines how the distortion matrix is
            computed, "auto" will using automatic differentiation using using JAX's
            `jaxfwd` function. "direct" will using the `hessian` method for each
            mass plane. "auto" is typically faster and is the default and recommended
            method.

        Returns
        -------
        jax.numpy array
            The area distortion matrix of the lens for each position
            and each mass plane (including the image plane) with shape
            (N+1, *(x.shape), 2, 2) where N is the number of mass planes.
        '''
        A_stack_part = partial(
            self._A_stack,
            eta_flat=eta_flat,
            kwargs=kwargs,
            kind=kind
        )
        return jnp.moveaxis(jnp.vectorize(
            A_stack_part,
            signature='(),()->(i,j,i)'
        )(x, y), -2, 0)

    def inverse_magnification(self, x, y, eta_flat, kwargs, kind='auto'):
        '''Return the inverse magnification map for each plane of the lens
        system.

        Parameters
        ----------
        x : jax.numpy array
            x-position (preferentially arcsec)
        y : jax.numpy array
            x-position (preferentially arcsec)
        eta_flat : jax.numpy array
            upper triangular elements of eta matrix, values defined as
            eta_ij = D_ij D_i+1 / D_j D_ii+1 where D_ij is the angular diameter
            distance between redshifts i and j. Only include values where
            j > i+1. This convention implies that all einstein radii are defined
            with respect to the **next** mass plane back (**not** the last plane in
            the stack).
        kwargs : list of list
            List of lists of parameter dictionaries of lens mass model parameters
            corresponding to each mass plane.
        kind : str, optional
            either "auto" or "direct". Determines how the distortion matrix is
            computed, "auto" will using automatic differentiation using using JAX's
            `jaxfwd` function. "direct" will using the `hessian` method for each
            mass plane. "auto" is typically faster and is the default and recommended
            method.

        Returns
        -------
        jax.numpy array
            The inverse magnification of the lens for each position
            and each mass plane (including the image plane) with shape
            (N+1, *(x.shape)) where N is the number of mass planes.
        '''
        A = self.A(x, y, eta_flat, kwargs, kind=kind)
        return A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]

    def magnification(self, x, y, eta_flat, kwargs, kind='auto'):
        '''Return the magnification map for each plane of the lens
        system.

        Parameters
        ----------
        x : jax.numpy array
            x-position (preferably arcsec)
        y : jax.numpy array
            x-position (preferably arcsec)
        eta_flat : jax.numpy array
            upper triangular elements of eta matrix, values defined as
            eta_ij = D_ij D_i+1 / D_j D_ii+1 where D_ij is the angular diameter
            distance between redshifts i and j. Only include values where
            j > i+1. This convention implies that all einstein radii are defined
            with respect to the **next** mass plane back (**not** the last plane in
            the stack).
        kwargs : list of list
            List of lists of parameter dictionaries of lens mass model parameters
            corresponding to each mass plane.
        kind : str, optional
            either "auto" or "direct". Determines how the distortion matrix is
            computed, "auto" will using automatic differentiation using using JAX's
            `jaxfwd` function. "direct" will using the `hessian` method for each
            mass plane. "auto" is typically faster and is the default and recommended
            method.

        Returns
        -------
        jax.numpy array
            The magnification of the lens for each position and each mass plane (including the
            image plane) with shape (N+1, *(x.shape)) where N is the number of mass planes.
        '''
        return 1. / self.inverse_magnification(x, y, eta_flat, kwargs, kind=kind)

    def kappa(self, x, y, eta_flat, kwargs, kind='auto'):
        '''Lensing convergence k = 1/2 laplacian(phi) map for each plane of the lens
        system.

        Parameters
        ----------
        x : jax.numpy array
            x-position (preferentially arcsec)
        y : jax.numpy array
            x-position (preferentially arcsec)
        eta_flat : jax.numpy array
            upper triangular elements of eta matrix, values defined as
            eta_ij = D_ij D_i+1 / D_j D_ii+1 where D_ij is the angular diameter
            distance between redshifts i and j. Only include values where
            j > i+1. This convention implies that all einstein radii are defined
            with respect to the **next** mass plane back (**not** the last plane in
            the stack).
        kwargs : list of list
            List of lists of parameter dictionaries of lens mass model parameters
            corresponding to each mass plane.
        kind : str, optional
            either "auto" or "direct". Determines how the distortion matrix is
            computed, "auto" will using automatic differentiation using using JAX's
            `jaxfwd` function. "direct" will using the `hessian` method for each
            mass plane. "auto" is typically faster and is the default and recommended
            method.

        Returns
        -------
        jax.numpy array
            The lensing convergence for each position and each mass plane (including the
            image plane) with shape (N+1, *(x.shape)) where N is the number of mass planes.
        '''
        A = self.A(x, y, eta_flat, kwargs, kind=kind)
        return 1 - 0.5 * (A[..., 0, 0] + A[..., 1, 1])

    def gamma(self, x, y, eta_flat, kwargs, kind='auto'):
        '''shear computation for each plane of the lens system
        g1 = 1/2(d^2phi/dx^2 - d^2phi/dy^2)
        g2 = d^2phi/dxdy

        Parameters
        ----------
        x : jax.numpy array
            x-position (preferentially arcsec)
        y : jax.numpy array
            x-position (preferentially arcsec)
        eta_flat : jax.numpy array
            upper triangular elements of eta matrix, values defined as
            eta_ij = D_ij D_i+1 / D_j D_ii+1 where D_ij is the angular diameter
            distance between redshifts i and j. Only include values where
            j > i+1. This convention implies that all einstein radii are defined
            with respect to the **next** mass plane back (**not** the last plane in
            the stack).
        kwargs : list of list
            List of lists of parameter dictionaries of lens mass model parameters
            corresponding to each mass plane.
        kind : str, optional
            either "auto" or "direct". Determines how the distortion matrix is
            computed, "auto" will using automatic differentiation using using JAX's
            `jaxfwd` function. "direct" will using the `hessian` method for each
            mass plane. "auto" is typically faster and is the default and recommended
            method.

        Returns
        -------
        gamma1 : jax.numpy array
            The first shear component for each position and each mass plane (including the
            image plane) with shape (N+1, *(x.shape)) where N is the number of mass planes.
        gamma2 : jax.numpy array
            The second shear component for each position and each mass plane (including the
            image plane) with shape (N+1, *(x.shape)) where N is the number of mass planes.
        '''
        A = self.A(x, y, eta_flat, kwargs, kind=kind)
        gamma1 = 0.5 * (A[..., 1, 1] - A[..., 0, 0])
        gamma2 = -A[..., 0, 1]
        return gamma1, gamma2

    def build_eta_matrix(
            self,
            cosmology,
            redshifts,
            return_matrix=False,
            return_labels=False,
        ):
        """Utility function to build the eta matrix with the right conventions
        for use in a multi-plane lens model.

        For more details, see comments in the Pull Request #37:
        https://github.com/Herculens/herculens/pull/37#issuecomment-2343179184

        Note however that when deflection_scaling_convention is set to 'glee', the
        eta matrix is built by assuming the GLEE convention, which contains
        additional scaling factors, including in the upper diagonal elements of the matrix.

        Parameters
        ----------
        cosmology : Astropy cosmology or jax_cosmo.Cosmology
            Instance of an Astropy cosmology (e.g. `FlatLambdaCDM`) or a
            `jax_cosmo.Cosmology` object. Both are supported transparently;
            since eta elements are distance ratios, the Mpc vs Mpc/h unit
            difference cancels out.
        redshifts : list or ndarray
            List or 1D array containing the redshift for each plane, starting from the lowest redshift one.
        return_matrix : bool
            If True, returns also the full matrix which includes
            trivial elements of the matrix (0s and 1s). Default is False.
        return_labels : bool
            If True, returns the strings for each eta element that detail
            the distance ratios and their individual values. Default is False.
        """
        # check that the redshifts are sorted and unique (skip for JAX tracers)
        if not _is_jax_cosmo(cosmology):
            np.testing.assert_equal(np.sort(redshifts), redshifts)
            np.testing.assert_equal(np.unique(redshifts), redshifts)
        if self._scaling_conv == 'glee':
            return self._build_eta_matrix_glee(
                cosmology,
                redshifts,
                return_matrix=return_matrix,
                return_labels=return_labels,
            )
        else:
            return self._build_eta_matrix_std(
                cosmology,
                redshifts,
                return_matrix=return_matrix,
                return_labels=return_labels,
            )

    def eta_flat_to_matrix(self, eta_flat):
        """Un-flatten the eta matrix from the flat version to the full version
        (including the trivial elements of the matrix)."""
        #N = self.number_mass_planes
        # un-flatten eta_flat into full eta array
        return self.base_eta.at[self.eta_idx].set(eta_flat) #[:-1, :(N + 1)]

    def _build_eta_matrix_std(
            self,
            cosmology,
            redshifts,
            return_matrix=False,
            return_labels=False,
        ):
        # iterate over the planes
        _jax = _is_jax_cosmo(cosmology)
        num_tot_planes = len(redshifts)
        eta_flat = []
        eta_labels = []
        for i in range(num_tot_planes):
            for j in range(i+2, num_tot_planes):

                z_i = redshifts[i]
                z_ip1 = redshifts[i+1]
                z_j  = redshifts[j]

                D_j  = _ang_dist(cosmology, z_j)
                D_i_j = _ang_dist_z1z2(cosmology, z_i, z_j)
                D_ip1 = _ang_dist(cosmology, z_ip1)
                D_i_ip1 = _ang_dist_z1z2(cosmology, z_i, z_ip1)

                eta_ij = (D_i_j * D_ip1) / (D_j * D_i_ip1)

                # Labels use string formatting which is incompatible with
                # JAX tracers, so only build them for the astropy path.
                if not _jax and return_labels:
                    eta_labels.append(
                        f"eta_{i}_{j} "
                        f"= ( D_{i}_{j}({z_i:.3f}, {z_j:.3f}) x D_{i+1}(0, {z_ip1:.3f}) ) / ( D_{j}(0, {z_j:.3f}) x D_{i}_{i+1}({z_i:.3f}, {z_ip1:.3f}) ) "
                        f"= ( {D_i_j:.1f} x {D_ip1:.1f} ) / ( {D_j:.1f} x {D_i_ip1:.1f} ) "
                        f"= {eta_ij:.2f}"
                    )

                eta_flat.append(eta_ij)

        eta_flat = jnp.stack(eta_flat) if _jax else np.array(eta_flat)

        if return_matrix is False:
            if return_labels is True:
                return eta_flat, eta_labels
            else:
                return eta_flat

        eta_full = self.eta_flat_to_matrix(eta_flat)

        if return_labels is True:
            return eta_flat, eta_full, eta_labels
        else:
            return eta_flat, eta_full

    def _build_eta_matrix_glee(
            self,
            cosmology,
            redshifts,
            return_matrix=False,
            return_labels=False,
        ):
        """
        TODO
        """
        # iterate over the planes
        _jax = _is_jax_cosmo(cosmology)
        num_tot_planes = len(redshifts)
        eta_flat = []
        eta_labels = []
        for i in range(num_tot_planes-1):
            z_i = redshifts[i]
            z_ip1 = redshifts[i+1]

            # D_i = _ang_dist(cosmology, z_i)
            D_ip1 = _ang_dist(cosmology, z_ip1)
            D_i_ip1 = _ang_dist_z1z2(cosmology, z_i, z_ip1)

            eta_i_ip1 = (D_i_ip1 / D_ip1)
            eta_flat.append(eta_i_ip1)

            for j in range(i+2, num_tot_planes):
                z_j  = redshifts[j]

                D_j  = _ang_dist(cosmology, z_j)
                D_i_j = _ang_dist_z1z2(cosmology, z_i, z_j)

                eta_ij = (D_i_j / D_j)

                if not _jax and return_labels:
                    eta_labels.append("N/A")  # TODO

                eta_flat.append(eta_ij)

        eta_flat = jnp.stack(eta_flat) if _jax else np.array(eta_flat)

        if return_matrix is False:
            if return_labels is True:
                return eta_flat, eta_labels
            else:
                return eta_flat

        eta_full = self.eta_flat_to_matrix(eta_flat)

        if return_labels is True:
            return eta_flat, eta_full, eta_labels
        else:
            return eta_flat, eta_full

    def fermat_potential(self, ximg, yimg, kwargs_lens, eta_flat, i=0):
        r"""
        Unscaled Fermat Potential \phi_{i, i+1} as defined in Eq. 17 and 18
        of Johnson, Fleury and Millon (2026) (https://arxiv.org/pdf/2602.02697)
        Assumed convention: eta convention for fermat potential
        For the Beta convention (as in glee for example), see Eq. A6

        This function can be used to manually sample eta_flat and Tau_ij (time-delay distances)
        """

        beta_x, beta_y = self.ray_shooting(ximg, yimg, eta_flat, kwargs_lens)
        potential_i = self.mass_models[i].potential(beta_x[i], beta_y[i], kwargs_lens[i])

        d_beta_x = beta_x[i+1] - beta_x[i]
        d_beta_y = beta_y[i+1] - beta_y[i]
        fermat_pot = (d_beta_x**2 + d_beta_y**2) / 2. - potential_i

        return fermat_pot

    @partial(jax.jit, static_argnums=0)
    def arrival_time(self, ximg, yimg, kwargs_lens, cosmo, redshift_list):
        """
        Compute the light arrival time for a set of lensed image positions in a
        multi-plane lensing configuration.

        The arrival time is computed by summing the contribution of the Fermat
        potential across all lens planes following the multi-plane lensing
        formalism. The returned quantity corresponds to the absolute arrival time
        in days for each image position.

        Parameters
        ----------
        ximg : array_like
            x-coordinates of the image positions in the image plane (in arcseconds).

        yimg : array_like
            y-coordinates of the image positions in the image plane (in arcseconds).

        kwargs_lens : list[dict]
            List of keyword arguments describing the parameters of each lens mass
            model. Each element corresponds to one mass plane.

        cosmo : jax_cosmo.Cosmology
            Cosmology object used to compute angular diameter distances.

        redshift_list : list or array_like
            List of redshifts defining the multi-plane configuration. The list must
            contain the redshifts of all mass planes followed by the source
            redshift, in strictly increasing order. Its length must therefore be
            `number_mass_planes + 1`.

        Returns
        -------
        dt : jax.numpy.ndarray
            Arrival time for each image position in units of days.
        """

        assert len(redshift_list) == self.number_mass_planes + 1, "Redshift list dimension must be number of mass planes + 1"
        assert _is_jax_cosmo(cosmo), "Cosmology must be a jax_cosmo.Cosmology object."

        redshift_list = jnp.asarray(redshift_list)

        c = 8.39428867311569e-10
        arcsec2 = 2.350443053817325e-11

        eta_flat = self.build_eta_matrix(cosmo, redshift_list)

        beta_x, beta_y = self.ray_shooting(ximg, yimg, eta_flat, kwargs_lens)

        dt = jnp.zeros_like(ximg)

        for i in range(self.number_mass_planes):
            potential_i = self.mass_models[i].potential(
                beta_x[i], beta_y[i], kwargs_lens[i]
            )

            d_beta_x = beta_x[i + 1] - beta_x[i]
            d_beta_y = beta_y[i + 1] - beta_y[i]

            fermat_pot = 0.5 * (d_beta_x ** 2 + d_beta_y ** 2) - potential_i

            zi = redshift_list[i]
            zj = redshift_list[i + 1]

            Di = jc.background.angular_diameter_distance(
                cosmo, 1. / (1. + zi)
            ) / cosmo.h

            Dj = jc.background.angular_diameter_distance(
                cosmo, 1. / (1. + zj)
            ) / cosmo.h

            Dij = jc.background.angular_diameter_distance_z1z2(
                cosmo, zi, zj
            ) / cosmo.h

            prefactor = (1 / c) * (1 + zi) * (Di * Dj) / Dij * arcsec2

            dt = dt + prefactor * fermat_pot

        return dt

    @partial(jax.jit, static_argnums=0)
    def time_delay(self, ximg, yimg, kwargs_lens, cosmo, redshift_list):
        """
        Compute the time-delay, relative to the first image, for a set of lensed image positions in a
        multi-plane lensing configuration. See self.arrival_time() for more details.
        """

        arrival_time = self.arrival_time(ximg, yimg, kwargs_lens, cosmo, redshift_list)
        return arrival_time[1:] - arrival_time[0]
