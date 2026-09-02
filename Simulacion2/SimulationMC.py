# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 10:12:21 2026

@author: Fabian
"""
import numpy as np
import pmcx

def Simulation(nPhotons, resolution, vol, Emeteur, Recepteur, Propietes, cx, cy):
    """
    Paramètres
    ----------
    nPhotons : quantité de photons à émettre, le nombre doit être un entier
    resolution : taille du voxel en millimètres
    vol : np.array avec différentes valeurs à chaque position spécifiant le 
    type de tissu que le voxel représente
    Emeteur : np.array de 3 éléments avec la position de l'émetteur ordonnée 
    comme suit : [position x, position y, position z]
    Recepteur : np.array de 4 éléments avec la position du récepteur et sa
    taille ordonnées comme suit : [position x, position y, position z, rayon du capteur]
    Propietes : Liste de listes avec les propriétés optiques des tissus, les
    propriétés de chaque tissu doivent être écrites dans une liste, et chaque liste
    doit contenir [mu_a, mu_s, g, n]
    cx : flottant représentant le centre du volume sur l'axe x
    cy : flottant représentant le centre du volume sur l'axe y

    Retours
    -------
    MOP : flottant qui contient la longueur du chemin moyen parcouru par les 
    photons.
    intensite_normalisee : flottant contenant la valeur normalisée de la somme
    des poids des photons (somme des poids des photons détectés divisée par
    la quantité totale de photons émis).
    """
    # Configuration du simulateur
    cfg = {}
    cfg['vol'] = vol
    cfg['tstart'] = 0.0  # Temps de début
    cfg['tend'] = 5e-9   # Temps de fin (nanosecondes)
    cfg['tstep'] = 1e-10 # Pas de temps (time step)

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

    # Position du récepteur
    # [x, y, z, rayon_du_recepteur]
    cfg['detpos'] = [Recepteur]
    cfg['savedetflag'] = 'dpw'
    cfg['issaveref'] = 0
    cfg['issave2pt'] = 0
    cfg['unitinmm'] = resolution

    #------------------------------------------------------------------------

    res = pmcx.run(cfg)
    distances = None

    if 'detp' in res:
        photons_bruts = res['detp']

        # 1. Convertir la matrice brute en dictionnaire contenant 'ppath'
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

        distances = photons_detectes['ppath']

        # 2. Utiliser detweight pour calculer les poids exacts basés sur mu_a et ppath
        try:
            # detweight a besoin du dictionnaire (photons_detectes) et des propriétés (cfg['prop'])
            poids_photons = pmcx.detweight(photons_detectes, prop=np.array(cfg['prop']), unitinmm=cfg['unitinmm'])
            
            # Selon la version, detweight peut retourner un dictionnaire ou directement un tableau numpy
            if isinstance(poids_photons, dict):
                poids_photons = poids_photons.get('w', poids_photons.get('w0', None))
            
            if poids_photons is not None:
                intensite_normalisee = np.sum(poids_photons) / nPhotons
                print(f"Nombre de photons détectés : {len(poids_photons)}")
                print(f"Intensité réelle (Somme des poids calculée par detweight) : {intensite_normalisee}")
            else:
                intensite_normalisee = 0
                print("Attention : Impossible d'extraire les poids depuis detweight.")
                
        except Exception as e:
            intensite_normalisee = 0
            print(f"Erreur lors du calcul des poids avec detweight : {e}")
            
        # Addition des distances parcourues dans chaque couche par photon (OP_j)
        chemin_total_par_photon = np.sum(distances, axis=1)

        # MOP = moyenne des chemins parcourus par chaque photon
        MOP = np.mean(chemin_total_par_photon) * resolution
        n, m = distances.shape
        photonsMoelle = np.sum(distances[:, m-2] > 1)

        print(f"Le MOP calculé par MCX est : {MOP} millimètres")
        
    else:
        MOP = 0
        intensite_normalisee = 0
        poids_photons = [1]
        photonsMoelle = 0
        print("Les informations du capteur ne sont pas sauvegardées. Vérifiez cfg['savedetflag'].")
        
    return MOP, intensite_normalisee, len(poids_photons), photonsMoelle