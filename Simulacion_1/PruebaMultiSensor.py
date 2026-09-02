# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 11:15:23 2026

@author: Fabian
"""

import numpy as np
import pmcx
#import matplotlib.pyplot as plt

resolution = 0.2 # 0.3 mm por vóxel
volx, voly, volz = 34, 34, 44 # en mm
nx, ny, nz = int(volx/resolution), int(voly/resolution), int(volz/resolution)
vol = np.zeros((nx, ny, nz), dtype=np.uint8)

# Système coordonné au centre
centre_x, centre_y = nx // 2, ny // 2
Y, X = np.ogrid[:ny, :nx]
distance_carre = (X - centre_x)**2 + (Y - centre_y)**2

# ==========================================
# CREATION DES CILINDRES CONCENTRIQUES
# ==========================================
rayon_os = 16
vol[distance_carre <= (int(rayon_os/resolution))**2] = 1 

rayon_epidural = 11
vol[distance_carre <= (int(rayon_epidural/resolution))**2] = 2

rayon_dure = 9
vol[distance_carre <= (int(rayon_dure/resolution))**2] = 3

rayon_meninges = 8
vol[distance_carre <= (int(rayon_meninges/resolution))**2] = 4

rayon_LCR = 7
vol[distance_carre <= (int(rayon_LCR/resolution))**2] = 5

rayon_blanche = 6
vol[distance_carre <= (int(rayon_blanche/resolution))**2] = 6

rayon_gris = 3
vol[distance_carre <= (int(rayon_gris/resolution))**2] = 7

# ==========================================
# GÉOMÉTRIE SOURCE ET DÉTECTEURS (2 RÉCEPTEURS)
# ==========================================
# Distances source-détecteur (en mm)
d_SR1 = 4.4/resolution  # Récepteur 1 (Canal court)
d_SR2 = 30.0/resolution  # Récepteur 2 (Canal long)

Ex,Ey = centre_x-int(d_SR2/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_SR2/2)**2))
alpha = 2*np.arcsin(d_SR1/(2*rayon_os/resolution))
beta = np.arcsin(np.sqrt((rayon_os/resolution)**2-(d_SR2/2)**2)/(rayon_os/resolution))
R1x, R1y = centre_x-int(rayon_os/resolution*np.cos(alpha+beta)),centre_y-int(rayon_os/resolution*np.sin(alpha+beta))
R2x, R2y = centre_x+int(d_SR2/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_SR2/2)**2))

#d_SR1 = d_SR1 / resolution
#d_SR2 = d_SR2 / resolution
tailleRx2 = 0.9 / resolution  # Radio del detector en vóxeles (ej. 1 mm de radio)
tailleRx1 = 0.9 / resolution  # Radio del detector en vóxeles (ej. 1 mm de radio)

r_os_vox = rayon_os / resolution
Ez = int(nz / 2)

# Position de la source (au pôle supérieur du cylindre)
Sx = Ex
Sy = Ey
Sz = Ez

# Position Récepteur 1 (décalé sur l'arc / tangentielle)
#R1x = centre_x + int(d_SR1)
#R1y = centre_y - int(np.sqrt(np.maximum(0, r_os_vox**2 - d_SR1**2)))
R1z = Ez

# Position Récepteur 2
#R2x = centre_x + int(d_SR2)
#R2y = centre_y - int(np.sqrt(np.maximum(0, r_os_vox**2 - d_SR2**2)))
R2z = Ez

# ==========================================
# PROPRIÉTÉS OPTIQUES [mu_a, mu_s, g, n]
# ==========================================
E770 = [
    [0.0, 0.0, 1.0, 1.0],        # ID 0: Air
    [0.013, 15.0, 0.90, 1.550],  # ID 1: Os
    [0.003, 10.2, 0.90, 1.440],  # ID 2: Épidural
    [0.015, 19.5, 0.88, 1.470],  # ID 3: Dure-mère
    [0.018, 20.0, 0.88, 1.460],  # ID 4: Méninges
    [0.004, 0.30, 0.89, 1.335],  # ID 5: LCR
    [0.080, 39.0, 0.85, 1.380],  # ID 6: Matière blanche
    [0.020, 8.4,  0.90, 1.370]   # ID 7: Matière grise
]

# ==========================================
# CONFIGURATION MCX
# ==========================================
cfg = {}
cfg['vol'] = vol
cfg['tstart'] = 0.0
cfg['tend'] = 4e-9
cfg['tstep'] = 1e-10
cfg['prop'] = E770

cfg['srcpos'] = [Sx, Sy, Sz]
cfg['srcdir'] = [0.0, 1.0, 0.0]  # Pointant vers le centre (+y)
cfg['nphoton'] = 1e7

# Deux récepteurs : [ [x1, y1, z1, r1], [x2, y2, z2, r2] ]
cfg['detpos'] = [
    [R1x, R1y, R1z, tailleRx1],  # ID 1
    [R2x, R2y, R2z, tailleRx2]   # ID 2
]

cfg['savedetflag'] = 'dpw' # 'd'=detid, 'p'=ppath, 'w'=initial weight
cfg['issaveref'] = 0
cfg['unitinmm'] = resolution

# ==========================================
# EXÉCUTION DE LA SIMULATION
# ==========================================
res = pmcx.run(cfg)

if 'detp' in res and len(res['detp']) > 0:
    photons_bruts = res['detp']

    # Convertir en structure lisible
    if isinstance(photons_bruts, np.ndarray):
        medianum = len(cfg['prop']) - 1
        photons_detectes = pmcx.detphoton(
            photons_bruts,
            medianum,
            cfg['savedetflag'],
            cfg.get('issaveref', 0),
        )
    else:
        photons_detectes = photons_bruts

    # Extraire les IDs des détecteurs (1 pour R1, 2 pour R2)
    detid = photons_detectes['detid'].flatten()
    distances = photons_detectes['ppath'] # Shape: (N_photons, N_milieux)

    # Calcul des poids exacts atténués par Beer-Lambert
    poids_photons = pmcx.detweight(photons_detectes, prop=np.array(cfg['prop']), unitinmm=cfg['unitinmm'])
    if isinstance(poids_photons, dict):
        poids_photons = poids_photons.get('w', poids_photons.get('w0', None))

    poids_photons = np.array(poids_photons).flatten()

    # ==========================================
    # SÉPARATION ET ANALYSE PAR CAPTEUR
    # ==========================================
    for d_idx, d_name in zip([1,2], ["Récepteur 1 (Canal Court)", "Récepteur 2 (Canal Long)"]):
        mask = (detid == d_idx)
        n_detectes = np.sum(mask)

        print(f"\n--- {d_name} (ID {d_idx}) ---")
        print(f"Photons captés : {n_detectes}")

        if n_detectes > 0:
            poids_capteur = poids_photons[mask]
            ppath_capteur = distances[mask, :]

            # Intensité totale reçue (Somme des poids normalisés)
            intensite_totale = np.sum(poids_capteur)
            print(f"Intensité totale détectée (I) : {intensite_totale:.6e}")

            # MOP pondéré par les poids des photons
            #MOP = 
            chemin_total_par_photon = np.sum(ppath_capteur, axis=1) * resolution # en mm
            mop_pondere = np.sum(chemin_total_par_photon * poids_capteur) / intensite_totale
            print(f"MOP pondéré : {mop_pondere:.3f} mm")
            
            # Chemins moyens par couche de tissu (DPF partiel)
            ppath_moyen_par_couche = np.sum(ppath_capteur * poids_capteur[:, np.newaxis], axis=0) * resolution / intensite_totale
            for couche_id, mop_couche in enumerate(ppath_moyen_par_couche):
                if mop_couche > 0.001:
                    print(f"  └ Couche {couche_id} : {mop_couche:.3f} mm")
        else:
            print("Aucun photon détecté pour ce récepteur.")
else:
    print("Aucun photon détecté lors de la simulation.")