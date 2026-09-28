# -*- coding: utf-8 -*-
"""
Created on Wed Sep  2 16:07:05 2026

@author: Fabian
"""

import numpy as np
#from SimulerDeuxCapteurs import SimulationDeuxCapteurs
from SimulerMOP import SimulationMOP
from GenerateurVolumeCylindre import creer_volume_cylindrique, calculer_positions_ER1R2
from PropietesOptiques2Capt import propietes_Optiques
#import matplotlib.pyplot as plt

resolution = 0.15 # 0.3 mm por vóxel
volx, voly, volz = 32, 32, 34 # en mm
nx, ny, nz = int(volx/resolution), int(voly/resolution), int(volz/resolution)
vol = np.zeros((nx, ny, nz), dtype=np.uint8)
vol,nx,ny,nz,centre_x,centre_y, coupe_2d = creer_volume_cylindrique(resolution, volz)

rayon_os = 16

# ==========================================
# GÉOMÉTRIE SOURCE ET DÉTECTEURS (2 RÉCEPTEURS)
# ==========================================
# Distances source-détecteur (en mm)
d_SR1 = 4.4/resolution  # Récepteur 1 (Canal court)
d_SR2 = 20.0/resolution  # Récepteur 2 (Canal long)

Ex, Ey, Ez, R1x, R1y,R1z, R2x, R2y, R2z = calculer_positions_ER1R2(d_SR1,d_SR2, centre_x, centre_y, resolution,rayon_os,volz)

tailleRx2 = 0.9 / resolution  # Radio del detector en vóxeles (ej. 1 mm de radio)
tailleRx1 = 0.9 / resolution  # Radio del detector en vóxeles (ej. 1 mm de radio)

V_fs = np.array([
    0.0,    # ID 0: Air 
    0.001,   # ID 1: Os Vertebral 
    0.07,   # ID 2: Os spongieux( ~ 4%)
    0.0035,   # ID 3: epidural (~ 1%)
    0.01,   # ID 4: Duremere (~ 1%)
    0.0,    # ID 5: LCR 
    0.015,  # ID 6: Matière blanche (~ 1.5%)
    0.045   # ID 7: Matière gris (~ 4.5%)
])
# ==========================================
# PROPRIÉTÉS OPTIQUES [mu_a, mu_s, g, n]
# ==========================================
props = propietes_Optiques(0,0,0,V_fs,2)
# ==========================================
# Simulation MCX
# ==========================================
MOP = np.zeros([8,2])
intensite_normalisee = np.zeros(2)
QuantitePhotons = np.zeros(2)
photonsMoelle = np.zeros(2)

MOP[:,0], intensite_normalisee[0], QuantitePhotons[0], photonsMoelle[0] = SimulationMOP(1e7,resolution,vol,7,[Ex,Ey,Ez],[R1x, R1y, R1z, tailleRx1],props,centre_x,centre_y)
MOP[:,1], intensite_normalisee[1], QuantitePhotons[1], photonsMoelle[1] = SimulationMOP(1e7,resolution,vol,7,[Ex,Ey,Ez],[R2x, R2y, R2z, tailleRx2],props,centre_x,centre_y)