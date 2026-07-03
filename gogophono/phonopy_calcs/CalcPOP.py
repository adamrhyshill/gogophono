# CalcPOP.py


import json

import numpy as np

from scipy.integrate import nquad

from spectroscopy.constants import ZERO_TOLERANCE

from spectroscopy.interfaces.phonopy_interface import (
    read_mesh_yaml, read_born)

from spectroscopy.ir import calculate_ir_intensity
from spectroscopy.utilities import eigenvectors_to_eigendisplacements


if __name__ == "__main__":
    # Read input data.
    
    (freqs, evecs), structure, masses = read_mesh_yaml(r"mesh.yaml")
    born_chgs = read_born(structure, r"BORN")
    
    edisps = eigenvectors_to_eigendisplacements(evecs, masses)
    
    # Method 1: Weighted by IR activity.
    
    i_ir = [calculate_ir_intensity(edisp, born_chgs) for edisp in edisps]
    
    w_po_1 = np.sum(np.multiply(freqs, i_ir) / np.sum(i_ir))
    
    print("  Method 1: w_po = {0:.2f} THz".format(w_po_1))
    
    # Method 2: Procedure used by AMSET phonon_frequency.py tool.
    
    # The weights are computed as:
    #     w_v = \sum_k { [ 1 / (m_k \omega_qv ) ]^(1/2)
    #               x q \dot (Z*)_k \dot e_kv(q)
    
    # The w_v are calculated for the Gamma-point modes, but are averaged over
    # the (directions of) a sphere with r = 0.01. The "kernel" of the problem
    # is an integration with respect to q over the full polar solid angle.
    
    # This is performed using Lebedev quaderature, which defines a set of 
    # directions and associated integration weights. These are taken from a
    # file called quad_data.json in pymatgen. The original data appears to have
    # come from a package called quadpy that requires a license costing EUR 50
    # *per year* to use (!?).
    
    quad_data = None
    
    with open(r"quad_data.json", 'r') as f:
        quad_data = json.load(f)
    
    quad_d = 0.01 * np.array(quad_data['points']['data'])
    quad_w = np.array(quad_data['weights']['data'])
    
    assert np.abs(1.0 - np.sum(quad_w)) < ZERO_TOLERANCE
    
    weights = []
    
    for edisp, freq in zip(edisps, freqs):
        z_dot_x = [np.dot(z, x) for z, x in zip(born_chgs, edisp)]
        
        w_temp = 0.0
        
        for d, w in zip(quad_d, quad_w):
            # Not sure why we need to take the absolute value of the dipole
            # change, but this is what is done in the get_phonon_weight()
            # routine in AMSET.
            
            w_temp += w * np.abs(np.sum([np.dot(d, v) for v in z_dot_x]))
        
        w_temp /= np.sqrt(freq)
        
        if np.isnan(w_temp):
            weights.append(0.0)
        else:
            weights.append(w_temp)
    
    w_po_2 = np.sum(np.multiply(freqs, weights) / np.sum(weights))

    print("* Method 2: w_po = {0:.2f} THz".format(w_po_2))    
    
    # Method 3: Alternative numerical integration strategy to avoid the
    # requirement for quad_data.json from pymatgen.
    
    # Sanity check: Intgrating over the unit sphere should return 4 \pi
    # steradians. (An initial attempt using the dblquad routine returned
    # something very different!)
    
    def _unit_sphere(theta, phi):
        return np.sin(theta)
    
    res, err = nquad(_unit_sphere, [(0.0, np.pi), (0.0, 2.0 * np.pi)])
    
    assert np.abs(res - 4.0 * np.pi) < ZERO_TOLERANCE
    
    weights = []
    
    for edisp, freq in zip(edisps, freqs):
        z_dot_x = [np.dot(z, x) for z, x in zip(born_chgs, edisp)]
    
        def _integrand(theta, phi):
            q_x = 0.01 * np.sin(theta) * np.cos(phi)
            q_y = 0.01 * np.sin(theta) * np.sin(phi)
            q_z = 0.01 * np.cos(theta)
            
            return np.abs(np.sum(np.dot([q_x, q_y, q_z], v) for v in z_dot_x))
        
        res, err = nquad(_integrand, [(0.0, np.pi), (0.0, 2.0 * np.pi)])
        
        res /= (4.0 * np.pi * np.sqrt(freq))
        
        if np.isnan(res):
            weights.append(0.0)
        else:
            weights.append(res)
    
    w_po_3 = np.sum(np.multiply(freqs, weights) / np.sum(weights))

    print("  Method 3: w_po = {0:.2f} THz".format(w_po_3)) 
