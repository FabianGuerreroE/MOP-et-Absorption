# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 10:31:17 2026

@author: Fabian
"""
import numpy as np
import pmcx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PropietesOptiques import propietes_Optiques,print_Props
import os # Importado para verificar si el archivo existe

def Simulation(nPhotons,resolution,vol,Emeteur,Recepteur,Propietes,cx,cy):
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
                intensite_totale = np.sum(poids_photons)/nPhotons
                print(f"Nombre de photons détectés : {len(poids_photons)}")
                print(f"Intensité réelle (Somme des poids calculée par detweight) : {intensite_totale}")
            else:
                intensite_totale = 0
                print("Attention : Impossible d'extraire les poids depuis detweight.")
                
        except Exception as e:
            intensite_totale = 0
            print(f"Erreur lors du calcul des poids avec detweight : {e}")
            
        # Addition des distances parcourues en chaque couche par photon (OP_j)
        chemin_total_par_photon = np.sum(distances, axis=1)

        # MOP = moyenne des chemins parcourus par chaque photon
        MOP = np.mean(chemin_total_par_photon)*resolution
        photonsMoelle = np.sum(distances[:,6]>1)

        print(f"Le MOP calculé par MCX est: {MOP} milimetres")
        
    else:
        MOP = 0
        intensite_totale = 0
        poids_photons = [1]
        photonsMoelle = 0
        print("Les informations du capteur ne sont pas sauvegardés. Verifiez cfg['savedetflag'].")
        
    
    return MOP,intensite_totale,len(poids_photons),photonsMoelle

plt.close('all')

resolution = 0.05 #1mm
volx, voly, volz = 26,25,15 #44 mm par coté
distance_ER = np.arange(10,26,1)
d_ER = distance_ER/resolution
Longueur = np.array([2,3,4])#int(input("Quelle est la longueur d'onde ?\n1. 670 nm\n2. 770 nm\n3. 810 nm\n4. 850 nm\n5. 950 nm\n >"))
tailleRx = 5/resolution #5mm de rayon pour le recepteur
nx, ny, nz = int(volx/resolution),int(voly/resolution),int(volz/resolution)
vol = np.zeros((nx, ny, nz), dtype=np.uint8)

# Systeme coordoné au centre
centre_x, centre_y = nx // 2,ny // 2
X,Y = np.ogrid[:nx,:ny]
distance_carre = (X - centre_x)**2 + (Y - centre_y)**2

#==========================================
#CREATION DES CILINDRES

# Couche 1: os

rayon_os = 16 #16 mm
vol[distance_carre <= (int(rayon_os/resolution))**2] = 1 
Ez = nz//2
Rz = Ez
# Couche 2: tissu épidural
rayon_epidural = 11 #11 mm
vol[distance_carre <= (int(rayon_epidural/resolution))**2] = 2

# Couche 3: dure-mère
rayon_dure = 9 #11 mm
vol[distance_carre <= (int(rayon_dure/resolution))**2] = 3

# Couche 4: méninges
rayon_meninges = 8 #11 mm
vol[distance_carre <= (int(rayon_meninges/resolution))**2] = 4

# Couche 5 : Liquide céphalo-rachidien
rayon_LCR = 7 #11 mm
vol[distance_carre <= (int(rayon_LCR/resolution))**2] = 5

# Couche 6 : Matière blanche
rayon_blanche = 6 #11 mm
vol[distance_carre <= (int(rayon_blanche/resolution))**2] = 6

# Couche 7 : Matière gris
rayon_gris = 3 #11 mm
vol[distance_carre <= (int(rayon_gris/resolution))**2] = 7

SPO2 = np.arange(0.7,1.01,0.05)
archivo_resultados = 'Correccion_cylindre_GPU_1mm.npz'
cargar_datos = False

# Verificar si ya existe un archivo con resultados anteriores
if os.path.exists(archivo_resultados):
    respuesta = input(f"\n[!] Se encontró el archivo '{archivo_resultados}'.\n¿Deseas cargar estos datos sin simular de nuevo? (s/n): ")
    if respuesta.lower() == 's':
        cargar_datos = True
if cargar_datos:
    print("\nCargando datos previamente guardados...")
    datos_guardados = np.load(archivo_resultados)
    MOPath = datos_guardados['MOPath']
    intensite = datos_guardados['intensite']

else:
    MOPath = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    intensite = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    photonsEnMoelle = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    fotondetectes = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    compter = 0
    total = len(d_ER)*len(SPO2)*3*2
    Ct = 145 #g/L
    noFotones = 1e5
    for d in [14,15]:#range(len(d_ER)):
        Ey, Ex = centre_x-int(d_ER[d]/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_ER[d]/2)**2))
        Ry, Rx = centre_x+int(d_ER[d]/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_ER[d]/2)**2))
        for L in Longueur:
            for S in range(len(SPO2)):
                for p in range(2):
                    if p == 0:
                        phase = 'S'
                    else:
                        phase='D'
                    Coefficients = propietes_Optiques(phase,SPO2[S], Ct, L)
                    Emi1 = [Ex,Ey,Ez]
                    Recep1 = [Rx,Ry,Rz,tailleRx]
                    MOPath[S,L-2,p,d],intensite[S,L-2,p,d],fotondetectes[S,L-2,p,d],photonsEnMoelle[S,L-2,p,d] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                    while fotondetectes[S,L-2,p,d]<20:
                        noFotones = noFotones*10
                        MOPath[S,L-2,p,d],intensite[S,L-2,p,d],fotondetectes[S,L-2,p,d],photonsEnMoelle[S,L-2,p,d] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                    compter = compter+1
                    print(f'############   SIMULATION  : {compter}/{total} ##############')
    print("\nSauvegarde des résultats")
    np.savez(archivo_resultados, MOPath=MOPath, photonsEnMoelle=photonsEnMoelle, intensite=intensite, fotondetectes=fotondetectes, SPO2=SPO2, Longueur=Longueur)
    print(f"Résultats sauvegardes dans '{archivo_resultados}'!\n")