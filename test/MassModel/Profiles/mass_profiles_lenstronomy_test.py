# Tests of the analytical mass profiles against lenstronomy (independent implementation)
#
# Copyright (c) 2026, herculens developers and contributors

import pytest
import numpy as np
import numpy.testing as npt
import jax
try:
    from jax import enable_x64  # recent jax
except ImportError:  # older jax (e.g. 0.7.0, the oldest supported version)
    from jax.experimental import enable_x64

import herculens as hcl
from herculens.MassModel.Profiles.gaussian_potential import Gaussian
from herculens.MassModel.Profiles.multipole import Multipole

lenstronomy_profiles = pytest.importorskip("lenstronomy.LensModel.Profiles")
from lenstronomy.LensModel.Profiles.epl import EPL as EPLRef
from lenstronomy.LensModel.Profiles.nie import NIE as NIERef
from lenstronomy.LensModel.Profiles.sie import SIE as SIERef
from lenstronomy.LensModel.Profiles.sis import SIS as SISRef
from lenstronomy.LensModel.Profiles.shear import Shear as ShearRef, ShearGammaPsi as ShearGammaPsiRef
from lenstronomy.LensModel.Profiles.point_mass import PointMass as PointMassRef
from lenstronomy.LensModel.Profiles.convergence import Convergence as ConvergenceRef
from lenstronomy.LensModel.Profiles.gaussian_potential import GaussianPotential as GaussianRef
from lenstronomy.LensModel.Profiles.multipole import Multipole as MultipoleRef


# (herculens profile, lenstronomy profile, keyword arguments common to both)
CASES = {
    'EPL': (hcl.EPL(), EPLRef(), dict(theta_E=1.2, gamma=2.1, e1=-0.2, e2=0.3, center_x=0.1, center_y=-0.03)),
    'NIE': (hcl.NIE(), NIERef(), dict(theta_E=1.89, e1=-0.02, e2=0.08, center_x=0.21, center_y=-0.13)),
    'SIE': (hcl.SIE(), SIERef(), dict(theta_E=1.3, e1=0.1, e2=-0.15, center_x=0.21, center_y=-0.13)),
    'SIE (EPL)': (hcl.SIE(backend_profile='EPL'), SIERef(),
                  dict(theta_E=1.3, e1=0.1, e2=-0.15, center_x=0.21, center_y=-0.13)),
    'SIS': (hcl.SIS(), SISRef(), dict(theta_E=1.243, center_x=0.21, center_y=-0.13)),
    'SHEAR': (hcl.Shear(), ShearRef(), dict(gamma1=0.107, gamma2=-0.073, ra_0=0.1, dec_0=-0.03)),
    'SHEAR_GAMMA_PSI': (hcl.ShearGammaPsi(), ShearGammaPsiRef(),
                        dict(gamma_ext=0.08, psi_ext=0.4, ra_0=0.1, dec_0=-0.03)),
    'POINT_MASS': (hcl.PointMass(), PointMassRef(), dict(theta_E=0.8, center_x=0.1, center_y=-0.2)),
    'CONVERGENCE': (hcl.Convergence(), ConvergenceRef(), dict(kappa=0.12, ra_0=0.1, dec_0=-0.2)),
    'GAUSSIAN': (Gaussian(), GaussianRef(), dict(amp=1.5, sigma_x=0.7, sigma_y=0.4, center_x=0.1, center_y=-0.2)),
    'MULTIPOLE': (Multipole(), MultipoleRef(), dict(m=4, a_m=0.05, phi_m=0.3, center_x=0.1, center_y=-0.2)),
}
# NIE core radius, named differently in each code
CASES['NIE'][2]['r_core'] = 0.11

# lenstronomy computes the NIE (hence SIE) hessian by finite differences, accurate to ~1e-5
HESSIAN_RTOL = {'NIE': 1e-4, 'SIE': 1e-4, 'SIE (EPL)': 1e-4}

X = np.array([1., 0.5, -2., 3., 0.03])
Y = np.array([2., -0.4, 1., -1., 0.02])


def _kwargs_ref(name, kwargs):
    if name == 'NIE':
        kwargs = dict(kwargs)
        kwargs['s_scale'] = kwargs.pop('r_core')
    return kwargs


@pytest.mark.parametrize("name", list(CASES.keys()))
def test_against_lenstronomy(name):
    profile, profile_ref, kwargs = CASES[name]
    kwargs_ref = _kwargs_ref(name, kwargs)
    with enable_x64(True):
        npt.assert_allclose(profile.function(X, Y, **kwargs),
                            profile_ref.function(X, Y, **kwargs_ref), rtol=1e-6, atol=1e-10)
        npt.assert_allclose(profile.derivatives(X, Y, **kwargs),
                            profile_ref.derivatives(X, Y, **kwargs_ref), rtol=1e-6, atol=1e-10)
        # lenstronomy returns (f_xx, f_xy, f_yx, f_yy), herculens returns (f_xx, f_yy, f_xy)
        f_xx, f_xy, _, f_yy = profile_ref.hessian(X, Y, **kwargs_ref)
        npt.assert_allclose(np.broadcast_arrays(X, *profile.hessian(X, Y, **kwargs))[1:],
                            np.broadcast_arrays(X, f_xx, f_yy, f_xy)[1:],
                            rtol=HESSIAN_RTOL.get(name, 1e-6), atol=1e-10)
