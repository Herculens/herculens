# Defines a non-singular isothermal ellipsoid
# 
# Copyright (c) 2021, herculens developers and contributors
# Copyright (c) 2018, Simon Birrer & lenstronomy contributors
# based on the LensModel.Profiles module from lenstronomy (version 1.9.3)

__author__ = 'sibirrer', 'austinpeel', 'aymgal'


import numpy as np
import jax
import jax.numpy as jnp
import herculens.Util.util as util
import herculens.Util.param_util as param_util


__all__ = ['NIE', 'NIEMajorAxis']


class NIE(object):
    """
    Non-singular isothermal ellipsoid
    kappa = theta_E/2 [s2IE + r2(1 - e * cos(2*phi)]^-1/2

    where s (or s_scale) has been named r_core in the input parameters.
    """
    param_names = ['theta_E', 'e1', 'e2', 'r_core', 'center_x', 'center_y']
    lower_limit_default = {'theta_E': 0, 'e1': -0.5, 'e2': -0.5, 'r_core': 0, 'center_x': -100, 'center_y': -100}
    upper_limit_default = {'theta_E': 10, 'e1': 0.5, 'e2': 0.5, 'r_core': 100, 'center_x': 100, 'center_y': 100}
    fixed_default = {key: False for key in param_names}
    
    def __init__(self):
        self.nie_major_axis = NIEMajorAxis()
        super(NIE, self).__init__()

    def param_conv(self, theta_E, e1, e2, r_core):
        """
        Convert parameters from 2*kappa = bIE [s2IE + r2(1 - e *cos(2*phi)]^-1/2 to
        2*kappa=  b *(q2(s2 + x2) + y2)^-1/2
        see expressions after Equation 8 in Keeton and Kochanek 1998, https://arxiv.org/pdf/astro-ph/9705194.pdf

        Parameters
        ----------
        theta_E : float
            Einstein radius
        e1 : float
            Eccentricity component
        e2 : float
            Eccentricity component
        r_core : float
            Core radius (sometimes referred to as scale radius or smoothing scale)

        Returns
        -------
        b : float
            Critical radius
        s : float
            Smoothing scale
        q : float
            Axis ratio
        phi_G : float
            Orientation angle
        """

        phi_G, q = param_util.ellipticity2phi_q(e1, e2)
        theta_E_conv = self._convert_theta_E_to_major_axis(theta_E, q)
        b = theta_E_conv * jnp.sqrt((1 + q**2)/2)
        s = r_core / jnp.sqrt(q)
        # s = r_core * jnp.sqrt((1 + q**2) / (2*q**2))
        return b, s, q, phi_G

    def function(self, x, y, theta_E, e1, e2, r_core, center_x=0, center_y=0):
        """
        Lensing potential.

        Parameters
        ----------
        x : float
            x-coordinate in image plane
        y : float
            y-coordinate in image plane
        theta_E : float
            Einstein radius
        e1 : float
            Eccentricity component
        e2 : float
            Eccentricity component
        r_core : float
            Core radius (sometimes referred to as scale radius or smoothing scale)
        center_x : float
            Profile center x-coordinate
        center_y : float
            Profile center y-coordinate

        Returns
        -------
        float
            Lensing potential
        """
        b, s, q, phi_G = self.param_conv(theta_E, e1, e2, r_core)
        # shift
        x_ = x - center_x
        y_ = y - center_y
        # rotate
        x__, y__ = util.rotate(x_, y_, phi_G)
        # evaluate
        f_ = self.nie_major_axis.function(x__, y__, b, s, q)
        # rotate back
        return f_

    def derivatives(self, x, y, theta_E, e1, e2, r_core, center_x=0, center_y=0):
        """
        Lensing potential derivatives.

        Parameters
        ----------
        x : float
            x-coordinate in image plane
        y : float
            y-coordinate in image plane
        theta_E : float
            Einstein radius
        e1 : float
            Eccentricity component
        e2 : float
            Eccentricity component
        r_core : float
            Core radius (sometimes referred to as scale radius or smoothing scale)
        center_x : float
            Profile center x-coordinate
        center_y : float
            Profile center y-coordinate

        Returns
        -------
        float
            Lensing potential derivative in x-direction
        float
            Lensing potential derivative in y-direction
        """
        b, s, q, phi_G = self.param_conv(theta_E, e1, e2, r_core)
        # shift
        x_ = x - center_x
        y_ = y - center_y
        # rotate
        x__, y__ = util.rotate(x_, y_, phi_G)
        # evaluate
        f__x, f__y = self.nie_major_axis.derivatives(x__, y__, b, s, q)
        # rotate back
        f_x, f_y = util.rotate(f__x, f__y, -phi_G)
        return f_x, f_y

    def hessian(self, x, y, theta_E, e1, e2, r_core, center_x=0, center_y=0):
        """
        Hessian matrix of the lensing potential.

        Parameters
        ----------
        x : float
            x-coordinate in image plane
        y : float
            y-coordinate in image plane
        theta_E : float
            Einstein radius
        e1 : float
            Eccentricity component
        e2 : float
            Eccentricity component
        r_core : float
            Core radius (sometimes referred to as scale radius or smoothing scale)
        center_x : float
            Profile center x-coordinate
        center_y : float
            Profile center y-coordinate

        Returns
        -------
        float
            Hessian second derivative in x-direction
        float
            Hessian second derivative in y-direction
        float
            Hessian cross derivative
        """
        b, s, q, phi_G = self.param_conv(theta_E, e1, e2, r_core)
        # shift
        x_ = x - center_x
        y_ = y - center_y
        # rotate
        x__, y__ = util.rotate(x_, y_, phi_G)
        # evaluate
        f__xx, f__yy, f__xy = self.nie_major_axis.hessian(x__, y__, b, s, q)
        # rotate back
        kappa = 1./2 * (f__xx + f__yy)
        gamma1__ = 1./2 * (f__xx - f__yy)
        gamma2__ = f__xy
        gamma1 = jnp.cos(2. * phi_G) * gamma1__ - jnp.sin(2. * phi_G) * gamma2__
        gamma2 = jnp.sin(2. * phi_G) * gamma1__ + jnp.cos(2. * phi_G) * gamma2__
        f_xx = kappa + gamma1
        f_yy = kappa - gamma1
        f_xy = gamma2
        return f_xx, f_yy, f_xy

    def _convert_theta_E_to_major_axis(self, theta_E, q):
        """
        Convert a product-averaged Einstein radius to a major axis Einstein radius.

        Parameters
        ----------
        theta_E : float
            Product-averaged Einstein radius
        q : float
            Axis ratio minor/major

        Returns
        -------
        float
            theta_E in convention of kappa = b *(q2(s2 + x2) + y2)^-1/2
        """
        theta_E_new = theta_E / (jnp.sqrt((1. + q**2) / (2. * q)))
        return theta_E_new


class NIEMajorAxis(object):
    """
    This class contains the function and the derivatives of the non-singular isothermal ellipse.
    See Keeton and Kochanek 1998, https://arxiv.org/pdf/astro-ph/9705194.pdf

    .. math::
        kappa =  b *(q2(s2 + x2) + y2)^{-1/2}`

    """

    param_names = ['b', 's', 'q', 'center_x', 'center_y']

    def __init__(self, diff=0.0000000001):
        # NOTE: `diff` is not used anymore, as hessian() is computed with automatic
        # differentiation; it is only kept for backward compatibility.
        self._diff = diff
        super(NIEMajorAxis, self).__init__()

    def function(self, x, y, b, s, q):
        psi = self._psi(x, y, q, s)
        alpha_x, alpha_y = self.derivatives(x, y, b, s, q)
        f_ = x * alpha_x + y * alpha_y - b * s * 1. / 2. * jnp.log((psi + s)**2 + (1. - q**2) * x**2)
        return f_

    def derivatives(self, x, y, b, s, q):
        """
        returns df/dx and df/dy of the function
        """
        q = jnp.clip(q, max=0.99999999)
        psi = self._psi(x, y, q, s)
        # The textbook expressions are
        #   f_x = b / sqrt(1 - q^2) * arctan(sqrt(1 - q^2) * x / (psi + s))
        #   f_y = b / sqrt(1 - q^2) * arctanh(sqrt(1 - q^2) * y / (psi + q^2 * s))
        # which are 0/0 when q rounds to 1 (e.g. in single precision for small ellipticities,
        # where the clipping above has no effect). We thus write them as
        # b * t * arctan(z) / z with z = sqrt(1 - q^2) * t, which is finite for z -> 0.
        one_minus_q2 = 1. - q**2
        t_x = x / (psi + s)
        t_y = y / (psi + q**2 * s)
        f_x = b * t_x * self._arctan_over_z(one_minus_q2 * t_x**2)
        f_y = b * t_y * self._arctan_over_z(one_minus_q2 * t_y**2, hyperbolic=True)
        return f_x, f_y

    def hessian(self, x, y, b, s, q):
        """
        returns Hessian matrix of function d^2f/dx^2, d^f/dy^2, d^2/dxdy
        """
        x, y = jnp.broadcast_arrays(jnp.asarray(x, dtype=float), jnp.asarray(y, dtype=float))

        def _derivatives(x_, y_):
            return self.derivatives(x_, y_, b, s, q)

        # derivatives() acts element-wise on (x, y), hence a forward-mode derivative
        # along x (resp. y) gives the derivatives with respect to x (resp. y) at each position.
        _, (f_xx, _) = jax.jvp(_derivatives, (x, y), (jnp.ones_like(x), jnp.zeros_like(y)))
        _, (f_xy, f_yy) = jax.jvp(_derivatives, (x, y), (jnp.zeros_like(x), jnp.ones_like(y)))
        return f_xx, f_yy, f_xy

    @staticmethod
    def _arctan_over_z(z2, hyperbolic=False):
        """
        arctan(z) / z (or arctanh(z) / z if hyperbolic is True) as a function of z2 = z^2 >= 0,
        using a series expansion for small z2 such that the value and its gradient
        are well-defined at z2 = 0.

        :param z2: squared argument z^2
        :param hyperbolic: if True, returns arctanh(z) / z instead
        :return: arctan(z) / z or arctanh(z) / z
        """
        z2_small = 1e-4  # the truncation error of the series below is < 2e-17 for z2 < 1e-4
        sign = 1. if hyperbolic else -1.
        series = 1. + sign * z2 / 3. + z2**2 / 5. + sign * z2**3 / 7.
        is_small = z2 < z2_small
        z = jnp.sqrt(jnp.where(is_small, z2_small, z2))
        exact = (jnp.arctanh(z) if hyperbolic else jnp.arctan(z)) / z
        return jnp.where(is_small, series, exact)

    @staticmethod
    def kappa(x, y, b, s, q):
        """
        convergence

        :param x: major axis coordinate
        :param y: minor axis coordinate
        :param b: normalization
        :param s: smoothing scale
        :param q: axis ratio
        :return: convergence
        """
        kappa = b/2. * (q**2 * (s**2 + x**2) + y**2)**(-1./2)
        return kappa

    @staticmethod
    def _psi(x, y, q, s):
        """
        expression after equation (8) in Keeton&Kochanek 1998

        :param x: semi-major axis coordinate
        :param y: semi-minor axis coordinate
        :param q: axis ratio minor/major
        :param s: smoothing scale in major axis direction
        :return: phi
        """
        return jnp.sqrt(q**2 * (s**2 + x**2) + y**2)
