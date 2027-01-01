#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Physical constants; the single definition used by every HetKin module.

The Boltzmann constant, the elementary charge, the Planck constant, and the
Avogadro constant are exact by definition of the SI (CODATA 2018 adjustment).
The remaining constants are computed from them, so no value is rounded twice
and no module carries a private copy.
"""

from math import log

# Exact SI defining constants.
K_B_J = 1.380649e-23  # Boltzmann constant, J/K
ELEMENTARY_CHARGE_C = 1.602176634e-19  # elementary charge, C
PLANCK_J_S = 6.62607015e-34  # Planck constant, J*s
AVOGADRO_PER_MOL = 6.02214076e23  # Avogadro constant, 1/mol

# Constants derived from the defining constants.
K_B_EV = K_B_J / ELEMENTARY_CHARGE_C  # Boltzmann constant, eV/K
PLANCK_EV_S = PLANCK_J_S / ELEMENTARY_CHARGE_C  # Planck constant, eV*s
GAS_CONSTANT_J = K_B_J * AVOGADRO_PER_MOL  # molar gas constant, J/(mol*K)
FARADAY = ELEMENTARY_CHARGE_C * AVOGADRO_PER_MOL  # Faraday constant, C/mol
EV_TO_J_PER_MOL = FARADAY  # energy conversion, J/mol per eV

# Exact non-defining SI values.
SPEED_OF_LIGHT_CM_S = 2.99792458e10  # speed of light, cm/s
ATOMIC_MASS_UNIT_KG = 1.66053906660e-27  # atomic mass constant, kg (CODATA 2018)

LN_10 = log(10.0)
