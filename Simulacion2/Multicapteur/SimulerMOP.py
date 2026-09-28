# -*- coding: utf-8 -*-
"""
Created on Mon Sep  7 17:08:40 2026

@author: Fabian
"""
import numpy as np
import pmcx

def SimulationMOP(nPhotons,resolution,vol,couches,Emeteur,Recepteur1,Propietes,cx,cy):
    """
    Paramètres
    ----------
    nPhotons : quantité de photons à émettre, le nombre doit être un entier
    resolution : taille du voxel en millimètres
    vol : np.array avec différentes valeurs à chaque position spécifiant le 
    type de tissu que le voxel représente
    couches : quantité de couches à simuler (np.max(vol))
    Emeteur : np.array de 3 éléments avec la position de l'émetteur ordonnée 
    comme suit : [position x, position y, position z]
    Recepteur 1: np.array de 4 éléments avec la position du récepteur le plus proche
    à l'émetteur et sa taille ordonnées comme suit : 
    [position x, position y, position z, rayon du capteur]
    Propietes : Liste de listes avec les propriétés optiques des tissus, les
    propriétés de chaque tissu doivent être écrites dans une liste, et chaque liste
    doit contenir [mu_a, mu_s, g, n]
    cx : flottant représentant le centre du volume sur l'axe x
    cy : flottant représentant le centre du volume sur l'axe y

    Retours
    -------
    MOP : tableau qui contient la longueur du chemin moyen parcouru par les 
    photons dans chaque couche pour les deux récepteurs, il est organisée de la
    façon suivante :
        MOP[0] : MOP totale pour le capteur x+1
        MOP[1:couches] : MOP de chaque couche (1:couches) 
    intensite_normalisee : tableau contenant la valeur normalisée de la somme
    des poids des photons reçus (somme des poids des photons détectés divisée par
    la quantité totale de photons émis).
    QuantitePhotons : tableau contenant la quantité des photons reçus.
    photonsMoelle : tableau contenant la quantité des photons ayant traversé la
    moelle épiniere.
    
    """
    
    # ==========================================
    # CONFIGURATION MCX
    # ==========================================
    cfg = {}
    cfg['vol'] = vol
    cfg['tstart'] = 0.0
    cfg['tend'] = 5e-9
    cfg['tstep'] = 1e-10
    cfg['prop'] = Propietes    
    
    magnitude_emission = np.sqrt((cx - Emeteur[0])**2 + (cy - Emeteur[1])**2)
    
    # 1. Nous déclarons que la source est gaussienne (elle a une taille et une divergence)
    cfg['srctype'] = 'gaussian'
    
    # 2. Taille physique de la puce émettrice (Die Size)
    # La taille de la puce interne de Marktech est d'environ 0,35 mm x 0,35 mm
    rayon_puce_mm = 0.35 / 2
    sigma_spatial_voxels = rayon_puce_mm / resolution
    cfg['srcparam1'] = [sigma_spatial_voxels, 0.0, 0.0, 0.0]  
    
    # 3. Ouverture angulaire de la LED (Variation angulaire de ±60° convertie en radians)
    angle_demi_intensite_rad = 60.0 * (np.pi / 180.0) # ~1.0472 rad
    cfg['srcparam2'] = [angle_demi_intensite_rad, 0.0, 0.0, 0.0]

    #---------------------------------------------------------------------------
    # Position de la source NIRS (x, y, z)

    cfg['srcpos'] = Emeteur
    cfg['srcdir'] = [(cx - Emeteur[0]) / magnitude_emission, (cy - Emeteur[1]) / magnitude_emission, 0.0] # Visant le centre
    cfg['nphoton'] = nPhotons # Nombre de photons utilisés
   #----------------------------------------------------------------------------
    # Prémier récepteur : [ [x1, y1, z1, r1] ]
    cfg['detpos'] = [
        Recepteur1,  # ID 1
    ]

    cfg['savedetflag'] = 'dpw'
    cfg['issaveref'] = 0
    cfg['issave2pt'] = 0
    cfg['unitinmm'] = resolution
    cfg['seed'] = 1648335518  # Semilla entera fija

    # ==========================================
    # EXÉCUTION DE LA SIMULATION
    # ==========================================
    res = pmcx.run(cfg)
    MOP = np.zeros(couches+1)
    intensite_normalisee = 0
    QuantitePhotons = 0
    photonsMoelle = 0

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
        distances = photons_detectes['ppath'] # Shape: (N_photons, N_milieux)
        n, m = distances.shape
        
        # Calcul des poids exacts atténués par Beer-Lambert
        poids_photons = pmcx.detweight(photons_detectes, prop=np.array(cfg['prop']), unitinmm=cfg['unitinmm'])
        if isinstance(poids_photons, dict):
            poids_photons = poids_photons.get('w', poids_photons.get('w0', None))

        poids_photons = np.array(poids_photons).flatten()
        # Quantité et poids des photons reçus
        QuantitePhotons = len(distances)
        if QuantitePhotons > 0:
            print(f"Photons captés : {QuantitePhotons}")
            photonsMoelle = np.sum(distances[:, m - 1] > 0)

            # Somme des poids atténués par Beer-Lambert
            intensite_totale = np.sum(poids_photons)
            print(f"Intensité totale détectée (I) : {intensite_totale:.6e}")
            intensite_normalisee = intensite_totale / nPhotons

            # MOP moyen total pondéré (en mm)
            chemin_total_par_photon = (
                np.sum(distances, axis=1) * resolution
            )  # mm
            MOP[0] = (
                np.sum(chemin_total_par_photon * poids_photons)
                / intensite_totale
            )
            print(f"MOP total pondéré : {MOP[0]:.3f} mm")

            # MOP partiel moyen par couche de tissu (en mm)
            ppath_moyen_par_couche = (
                np.sum(distances * poids_photons[:, np.newaxis], axis=0)
                * resolution
                / intensite_totale
            )
            for couche_id, mop_couche in enumerate(ppath_moyen_par_couche):
                MOP[couche_id + 1] = mop_couche
        else:
            print("Aucun photon détecté pour ce récepteur.")
    else:
        print("Aucun photon détecté lors de la simulation.")
    
    return MOP, intensite_normalisee, QuantitePhotons, photonsMoelle 