# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 15:13:29 2026

@author: Segula
"""

import numpy as np
import pmcx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LogNorm
from mpl_toolkits.mplot3d import Axes3D

def Simulation(resolution,vol,Emeteur,Recepteur,Propietes,cx,cy,quantitePhotons):
    # Configuration du simulateur
    cfg = {}
    cfg['vol'] = vol
    cfg['tstart'] = 0.0 # Temp de commencement
    cfg['tend'] = 4e-9  # Temp de finalisation (nanosecondes)
    cfg['tstep'] = 1e-10 # time step

    cfg['prop'] = Propietes
    
    magnitude_Emision = np.sqrt((cx-Emeteur[0])**2+(cy-Emeteur[1])**2)

    #---------------------------------------------------------------------------
    # Position de la source NIRS (x, y, z)

    cfg['srcpos'] = Emeteur
    cfg['srcdir'] = [(cx-Emeteur[0])/magnitude_Emision, (cy-Emeteur[1])/magnitude_Emision, 0.0] # Visant le centre
    cfg['nphoton'] = quantitePhotons #Nombre de photons utilisés
    
    # Type d'emetteur
    cfg['srctype'] = 'gaussian'
    
    # 2. Tamaño físico del chip emisor (Die Size)
    # El tamaño del chip interno de Marktech es de aprox 0.35 mm x 0.35 mm
    radio_chip_mm = 0.35 / 2
    sigma_espacial_voxels = radio_chip_mm / resolution
    cfg['srcparam1'] = [sigma_espacial_voxels, 0.0, 0.0, 0.0]  
    
    # 3. Apertura angular del LED (Variación angular de ±60° pasada a radianes)
    angulo_semi_intensidad_rad = 60.0 * (np.pi / 180.0) # ~1.0472 rad
    cfg['srcparam2'] = [angulo_semi_intensidad_rad, 0.0, 0.0, 0.0]

    # Position du recepteur
    # [x, y, z, rayon_du_recepteur]
    cfg['detpos'] = [Recepteur]
    cfg['savedetflag'] = 'dp'
    cfg['issaveref'] = 0
    cfg['unitinmm'] = resolution


    #------------------------------------------------------------------------

    res = pmcx.run(cfg)
    distances = None

    if 'detp' in res:
        photons_detectes = res['detp']

        if isinstance(photons_detectes, np.ndarray):
            medianum = len(cfg['prop']) - 1
            photons_detectes = pmcx.detphoton(
                photons_detectes,
                medianum,
                cfg['savedetflag'],
                cfg.get('issaveref', 0),
            )

        distances = photons_detectes['ppath']

        # Addition des distances parcourues en chaque couche par photon (OP_j)
        chemin_total_par_photon = np.sum(distances, axis=1)

        # MOP = moyenne des chemins parcourus par chaque photon
        MOP = np.mean(chemin_total_par_photon)*resolution

        print(f"Le MOP calculé par MCX est: {MOP} milimetres")
        
    else:
        print("Les informations du capteur ne sont pas sauvegardés. Verifiez cfg['savedetflag'].")
        
    #flux = res['flux']
    return distances, MOP

plt.close('all')
nombrePhotons = 1e6
resolution = 0.2 #1mm
volx, voly, volz = 34,34,20 #44 mm par coté

tailleRx = 5/resolution #5mm de rayon pour le recepteur
nx, ny, nz = int(volx/resolution),int(voly/resolution),int(volz/resolution)
vol = np.zeros((nx, ny, nz), dtype=np.uint8)

# Systeme coordoné au centre
centre_x, centre_y = nx // 2, ny // 2
Y, X = np.ogrid[:ny, :nx]
distance_carre = (X - centre_x)**2 + (Y - centre_y)**2

#==========================================
#CREATION DES CILINDRES

# Couche 1: os
rayon_os = 16 #16 mm
vol[distance_carre <= (int(rayon_os/resolution))**2] = 1 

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

#===========================================================================

#PROPIÉTÉS DES TISSUES par lambda

# Propietes optiques [mu_a, mu_s, g, n] par longeur d'onde

E670 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.018, 16.5, 0.90, 1.55], # ID 1: Os Vertebre
    [0.005, 11.5, 0.90, 1.44], # ID 2: épidural
    [0.020, 22.0, 0.87, 1.47], # ID 3: dure-mére
    [0.024, 23.0, 0.87, 1.46],  # ID 4: méninges : aracnoides et piamère
    [0.004, 0.35, 0.89, 1.335], # ID 5: LCR
    [0.070, 40.1, 0.85, 1.38], # ID 6: Matière blanche
    [0.020, 8.4, 0.90, 1.37]   # ID 7: Matière gris
]

E770 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.013, 15.0, 0.90, 1.550], # ID 1: Os Vertebre
    [0.003, 10.2, 0.90, 1.440], # ID 2: épidural
    [0.015, 19.5, 0.88, 1.470], # ID 3: dure-mére
    [0.018, 20.0, 0.88, 1.460],  # ID 4: méninges : aracnoides et piamère
    [0.004, 0.30, 0.89, 1.335], # ID 5: LCR
    [0.080, 39.0, 0.85, 1.380], # ID 6: Matière blanche
    [0.020, 8.4, 0.90, 1.370]   # ID 7: Matière gris
]

E810 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.010, 13.3, 0.90, 1.55], # ID 1: Os Vertebre
    [0.001, 9.1, 0.90, 1.44], # ID 2: épidural
    [0.012, 17.0, 0.88, 1.47], # ID 3: dure-mére
    [0.014, 17.5, 0.88, 1.46],  # ID 4: méninges : aracnoides et piamère
    [0.003, 0.01, 0.89, 1.335], # ID 5: LCR
    [0.092, 38.0, 0.87, 1.38], # ID 6: Matière blanche
    [0.028, 7.3, 0.89, 1.37]   # ID 7: Matière gris
]

E850 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.010, 11.9, 0.90, 1.55], # ID 1: Os Vertebre
    [0.001, 8.3, 0.90, 1.44], # ID 2: épidural
    [0.014, 15.5, 0.88, 1.47], # ID 3: dure-mére
    [0.016, 16.0, 0.88, 1.46],  # ID 4: méninges : aracnoides et piamère
    [0.042, 0.01, 0.89, 1.335], # ID 5: LCR
    [0.100, 35.0, 0.87, 1.38], # ID 6: Matière blanche
    [0.033, 7.0, 0.90, 1.37]   # ID 7: Matière gris
]

E950 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.021, 10.5, 0.90, 1.55], # ID 1: Os Vertebre
    [0.006, 9.3, 0.90, 1.44], # ID 2: épidural
    [0.018, 13.0, 0.88, 1.47], # ID 3: dure-mére
    [0.020, 14.5, 0.88, 1.46],  # ID 4: méninges : aracnoides et piamère
    [0.050, 0.01, 0.89, 1.335], # ID 5: LCR
    [0.110, 32.5, 0.87, 1.38], # ID 6: Matière blanche
    [0.045, 6.0, 0.90, 1.37]   # ID 7: Matière gris
]


#=================================================================================
# SIMULACIÖN DES DISTANCES ET MOP à DIFERENTES LONGUEURS D'ONDA
distance_ER = np.linspace(8,25,18)

L = [0,1,2,3,4]
Ondes = 5
MOPs = np.zeros([18,Ondes])
Blanche = np.zeros([18,Ondes])
Gris = np.zeros([18,Ondes])
Total = np.zeros([18,Ondes])

for d in range(len(distance_ER)):
    d_ER = distance_ER[d]/resolution
    Ey, Ex = centre_x-int(d_ER/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_ER/2)**2))
    Ry, Rx = centre_x+int(d_ER/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_ER/2)**2))
    Ez = nz//2
    Rz = Ez
    for Longueur in L:
        if Longueur == 0:
            Coefficients = E670
        elif Longueur == 1:
            Coefficients = E770
        elif Longueur == 2:
            Coefficients = E810
        elif Longueur == 3:
            Coefficients = E850
        else:
            Coefficients = E950
        
        Emi = [Ex,Ey,Ez]
        Recep = [Rx,Ry,Rz,tailleRx]
        trayectorias_parciales, MOPs[d,Longueur-1] = Simulation(resolution,vol,Emi,Recep,Coefficients,centre_x,centre_y,nombrePhotons)
        
        Total[d,Longueur-1] = len(trayectorias_parciales)
        
        for i in range(len(trayectorias_parciales)):
            if trayectorias_parciales[i,6] >0:
                Gris[d,Longueur-1] = Gris[d,Longueur-1]+1
            if trayectorias_parciales[i,5] >0:
                Blanche[d,Longueur-1] = Blanche[d,Longueur-1]+1



X = distance_ER[:, np.newaxis]
MOP_lineare = np.zeros(np.shape(MOPs))
l = [670,770,810,850,950]
plt.close('all')

for i in range(Ondes):
    # np.linalg.lstsq devuelve varios valores, el primero [0] es el coeficiente k
    k, residuos, rango, valores_singulares = np.linalg.lstsq(X-8, MOPs[:,i]- MOPs[0,i], rcond=None)
    c = -8*k[0]+MOPs[0,i]
    print(f"La regression lineaire pour {l[i]} nm est: {k[0]:.4f}d+{c}")
    print(residuos)
    A, B, C = np.polyfit(distance_ER, MOPs[:,i], 2)
    print(f"Coefficients calculés à {l[i]} nm:")
    print(f"A = {A:.4f}")
    print(f"B = {B:.4f}")
    print(f"C = {C:.4f}")
    MOP_lineare[:,i] = (distance_ER-8)*k[0]+MOPs[0,i]

plt.figure()
plt.plot(distance_ER,MOPs,'*',label = ['650 nm','770 nm', '810 nm', '850 nm','950 nm'])
plt.gca().set_prop_cycle(None)
plt.plot(distance_ER,MOP_lineare)
plt.xlabel('distance entre Emetteur et Recepteur (mm)')
plt.ylabel('MOP (mm)')
plt.title('MOP obtenu')
plt.legend()

plt.figure()
plt.plot(distance_ER,Total/nombrePhotons*100,label = ['650 nm','770 nm', '810 nm', '850 nm','950 nm'])
plt.title('Poucentage de photons detectés avec des differentes\nlongueurs d\'onde')
plt.xlabel('distance entre Emetteur et Recepteur (mm)')
plt.ylabel('Pourcentage de photons émis qui ont été detectés (%)')
plt.legend()

for i in range(Ondes):
    plt.figure()
    plt.plot(distance_ER,Blanche[:,i]/Total[:,i]*100,color = 'red', label = 'Photons traversant la matière blanche')
    plt.plot(distance_ER,Gris[:,i]/Total[:,i]*100,color = 'green', label = 'Photons traversant la matière gris')
    plt.title(f'Pourcentage des photons detectés traversant la moëlle\népinière avec une longueur d\'onde de {l[i]} nm')
    plt.xlabel('distance entre Emetteur et Recepteur (mm)')
    plt.ylabel('Pourcentage de photons detectés traversant la moëlle (%)')
    plt.legend()

plt.figure()
plt.plot(distance_ER,Blanche, label = ['650 nm','770 nm', '810 nm', '850 nm','950 nm'])
plt.title(f'Photons detectés traversant la matière blanche\navec une longueur d\'onde de {l[i]} nm')
plt.xlabel('distance entre Emetteur et Recepteur (mm)')
plt.ylabel('Photons detectés traversant la matière blanche')
plt.legend()

plt.figure()
plt.plot(distance_ER,Gris, label = ['650 nm','770 nm', '810 nm', '850 nm','950 nm'])
plt.title(f'Photons detectés traversant la matière gris\navec une longueur d\'onde de {l[i]} nm')
plt.xlabel('distance entre Emetteur et Recepteur (mm)')
plt.ylabel('Photons detectés traversant la matière gris')
plt.legend()