# -*- coding: utf-8 -*-
"""
Created on Mon Jun 15 14:06:55 2026

@author: Fabian
"""

import numpy as np
import pmcx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LogNorm
from mpl_toolkits.mplot3d import Axes3D

def Simulation(resolution,vol,Emeteur,Recepteur,Propietes,cx,cy):
    # Configuration du simulateur
    cfg = {}
    cfg['vol'] = vol
    cfg['tstart'] = 0.0 # Temp de commencement
    cfg['tend'] = 5e-9  # Temp de finalisation (nanosecondes)
    cfg['tstep'] = 1e-10 # time step

    cfg['prop'] = Propietes
    
    #magnitude_Emision = 1
    
    # 1. Declaramos que la fuente es gaussiana (tiene tamaño y divergencia)
    cfg['srctype'] = 'pencil'#'gaussian'
    """
    # 2. Tamaño físico del chip emisor (Die Size)
    # El tamaño del chip interno de Marktech es de aprox 0.35 mm x 0.35 mm
    radio_chip_mm = 0.35 / 2
    sigma_espacial_voxels = radio_chip_mm / resolution
    cfg['srcparam1'] = [sigma_espacial_voxels, 0.0, 0.0, 0.0]  
    
    # 3. Apertura angular del LED (Variación angular de ±60° pasada a radianes)
    angulo_semi_intensidad_rad = 60.0 * (np.pi / 180.0) # ~1.0472 rad
    cfg['srcparam2'] = [angulo_semi_intensidad_rad, 0.0, 0.0, 0.0]
    """
    #---------------------------------------------------------------------------
    # Position de la source NIRS (x, y, z)

    cfg['srcpos'] = Emeteur
    cfg['srcdir'] = [0,0,1] # En direction Z
    cfg['nphoton'] = 1e6 #Nombre de photons utilisés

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
        
    flux = res['flux']
    return flux, distances

plt.close('all')

resolution = 0.1 #1mm
volx, voly, volz = 20,20,10 #44 mm par coté

tailleRx = 1/resolution #5mm de rayon pour le recepteur
nx, ny, nz = int(volx/resolution),int(voly/resolution),int(volz/resolution)
vol = np.zeros((nx, ny, nz), dtype=np.uint8)

# Systeme coordoné au centre
centre_x, centre_y = nx // 2,ny // 2

#==========================================
#CREATION DES COUCHES

# Couche 1: preuve
vol[:,:,:] = 1 
Ey, Ex = centre_y,centre_x-int(2/resolution)
Ry, Rx = centre_y,centre_x+int(2/resolution)
Ez = 0
Rz = Ez


#===========================================================================

#PROPIÉTÉS DES TISSUES par lambda

# Propietes optiques [mu_a, mu_s, g, n] par longeur d'onde
prop = [
    [0.0,   0.0, 1.0, 1.0],  # Medio 0: Aire
    [0.011, 11.0, 0.90, 1.46]  # Medio 1: Tu tejido (mua=0.11, mus=110, g=0.9, n=1.46)
]

Emi2 = [Ex,Ey,Ez]
Recep2 = [Rx,Ry,Rz,tailleRx]
flujo_4d,trayectorias_parciales2 = Simulation(resolution,vol,Emi2,Recep2,prop,centre_x,centre_y)
Total = len(trayectorias_parciales2)
print(f"Photons detectés: {Total}")
"""
Emi2 = [Rx,Ry,Ez]
Recep2 = [Ex,Ey,Rz,tailleRx]
flujo_4d2,trayectorias_parciales2 = Simulation(resolution,vol,Emi2,Recep2,prop,centre_x,centre_y)
Total = len(trayectorias_parciales2)
print(f"Photons detectés: {Total}")

flujo_4d_banane = np.zeros([nx,ny,nz,50])
for i in range(50):
    for j in range(50):
        flujo_4d_banane[:,:,:,i] = flujo_4d_banane[:,:,:,i]+flujo_4d[:,:,:,i]*flujo_4d2[:,:,:,j]

flujo_3d_banane = np.sum(flujo_4d_banane,axis = 3)
flujo_3d_banane = flujo_3d_banane/np.max(flujo_3d_banane)*Total
flujo_3d_banane = flujo_3d_banane*(flujo_3d_banane>=1)
flujo_log_banane = np.log10(flujo_3d_banane + 1e-9)


# Queremos ver un corte longitudinal de la médula
# Como pusimos el emisor y receptor en Z=20, cortamos el cilindro por esa mitad
corte_dispersion_banane = flujo_log_banane[:, Ey, :]

# ==========================================
# PLOTEAR EL RESULTADO
# ==========================================
plt.figure(figsize=(10, 6))

# Al hacer .T, matplotlib ahora recibirá una matriz 2D perfecta.
img = plt.imshow(corte_dispersion_banane.T,cmap = 'rainbow',interpolation='bilinear')
plt.colorbar(img, label='Log10(Densité des photons)')
"""
