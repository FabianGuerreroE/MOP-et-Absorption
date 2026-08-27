# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 10:12:21 2026

@author: Fabian
"""
import numpy as np
import pmcx

def Simulation(nPhotons,resolution,vol,Emeteur,Recepteur,Propietes,cx,cy):
    """
    Parameters
    ----------
    nPhotons : amount of photons to emit, the number needs to be an integer
    resolution : size of the voxel in milimiters
    vol : np.array with diferent values in each position specifying the value 
    type of tissue that the voxel represents
    Emeteur : np.array of 3 elements with the position of the emitter ordered 
    as follows: [xposition,yposition,z position]
    Recepteur : np.array of 4 elements with the position of the receiver and its
    size ordered as follows: [xposition,yposition,z position,ratius of sensor]
    Propietes : List of lists with the optical properties of the tissues, each
    tissue's properties should be writen in a list, and each list should contain
    [mu_a,mu_s, g, n]
    cx : float that has the center of the volume in the x axis
    cy : float that has the center of the volume in the y axis

    Returns
    -------
    MOP : float that contains the length of the mean path followed by the 
    photons.
    intensite_normalisee : float containing the normalized value of the photon's
    weight sum, it is the sum of the weights of the detected photons divided by
    the total amount of photons emitted.

    """
    # Configuration du simulateur
    cfg = {}
    cfg['vol'] = vol
    cfg['tstart'] = 0.0 # Temp de commencement
    cfg['tend'] = 5e-9  # Temp de finalisation (nanosecondes)
    cfg['tstep'] = 1e-10 # time step

    cfg['prop'] = Propietes
    
    magnitude_Emision = np.sqrt((cx-Emeteur[0])**2+(cy-Emeteur[1])**2)
    
    # 1. Declaramos que la fuente es gaussiana (tiene tamaño y divergencia)
    cfg['srctype'] = 'gaussian'
    
    # 2. Tamaño físico del chip emisor (Die Size)
    # El tamaño del chip interno de Marktech es de aprox 0.35 mm x 0.35 mm
    radio_chip_mm = 0.35 / 2
    sigma_espacial_voxels = radio_chip_mm / resolution
    cfg['srcparam1'] = [sigma_espacial_voxels, 0.0, 0.0, 0.0]  
    
    # 3. Apertura angular del LED (Variación angular de ±60° pasada a radianes)
    angulo_semi_intensidad_rad = 60.0 * (np.pi / 180.0) # ~1.0472 rad
    cfg['srcparam2'] = [angulo_semi_intensidad_rad, 0.0, 0.0, 0.0]

    #---------------------------------------------------------------------------
    # Position de la source NIRS (x, y, z)

    cfg['srcpos'] = Emeteur
    cfg['srcdir'] = [(cx-Emeteur[0])/magnitude_Emision, (cy-Emeteur[1])/magnitude_Emision, 0.0] # Visant le centre
    cfg['nphoton'] = nPhotons #Nombre de photons utilisés

    # Position du recepteur
    # [x, y, z, rayon_du_recepteur]
    cfg['detpos'] = [Recepteur]
    cfg['savedetflag'] = 'dpw'
    cfg['issaveref'] = 0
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
                intensite_normalisee = np.sum(poids_photons)/nPhotons
                print(f"Nombre de photons détectés : {len(poids_photons)}")
                print(f"Intensité réelle (Somme des poids calculée par detweight) : {intensite_normalisee}")
            else:
                intensite_normalisee = 0
                print("Attention : Impossible d'extraire les poids depuis detweight.")
                
        except Exception as e:
            intensite_normalisee = 0
            print(f"Erreur lors du calcul des poids avec detweight : {e}")
            
        # Addition des distances parcourues en chaque couche par photon (OP_j)
        chemin_total_par_photon = np.sum(distances, axis=1)

        # MOP = moyenne des chemins parcourus par chaque photon
        
        MOP = np.mean(chemin_total_par_photon)*resolution
        n,m = distances.shape
        photonsMoelle = np.sum(distances[:,m-2]>1)

        print(f"Le MOP calculé par MCX est: {MOP} milimetres")
        
    else:
        MOP = 0
        intensite_normalisee = 0
        poids_photons = [1]
        photonsMoelle = 0
        print("Les informations du capteur ne sont pas sauvegardés. Verifiez cfg['savedetflag'].")
        
    
    return MOP,intensite_normalisee,len(poids_photons),photonsMoelle