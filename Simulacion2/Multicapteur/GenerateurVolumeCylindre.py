# -*- coding: utf-8 -*-
"""
Created on Wed Sep  2 10:50:50 2026

@author: Fabian
Générateur de volume 3D à partir de cylindres de differentes tailles.
Applique l'échelle physique pour redimensionner dynamiquement les voxels.
"""
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import matplotlib.patches as mpatches

def creer_volume_cylindrique(resolution, volz):
    """
    Crée un modéle formé par des cercles concentriques evoquant chaque couche 
    de la vértebre et moelle épiniaire et les extrude en un volume 3D pour MCX.
    
    :param resolution : Taille du voxel en mm (ex. 0,2 mm)
    :param volz : Profondeur du modèle 3D en mm (ex. 20 mm)
    :return : vol (matrice 3D), nx, ny, nz, centro_x, centro_y, corte_2d
    """
    volx, voly = 32, 32 # en mm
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
    vol[distance_carre <= (int(rayon_epidural/resolution))**2] = 3

    rayon_dure = 9
    vol[distance_carre <= (int(rayon_dure/resolution))**2] = 4

    rayon_LCR = 8
    vol[distance_carre <= (int(rayon_LCR/resolution))**2] = 5

    rayon_blanche = 6
    vol[distance_carre <= (int(rayon_blanche/resolution))**2] = 6

    rayon_gris = 3
    vol[distance_carre <= (int(rayon_gris/resolution))**2] = 7
    
    # Créer le "canevas" 2D vide
    coupe_2d = vol[:,:,int(nz/2)]
    
    return vol,nx,ny,nz,centre_x,centre_y, coupe_2d
    
def calculer_positions_ER(d_SR1,d_SR2, centre_x, centre_y, resolution,rayon_os,volz):

    """
    d_SR1 = distance entre l'émetteur et le récepteur le plus proche
    d_SR2 = distance entre l'émetteur et le récepteur 2 le plus éloigné
    centre_x et centre_y : coordonées du centre du volume
    resolution : Taille du voxel en mm
    rayon_os : rayon du os de la vértebre en milimétres
    volz : Profondeur du modèle 3D en mm (ex. 20 mm)
    """
    nz = int(volz/resolution)
    Ex,Ey = centre_x-int(d_SR2/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_SR2/2)**2))
    alpha = 2*np.arcsin(d_SR1/(2*rayon_os/resolution))
    beta = np.arcsin(np.sqrt((rayon_os/resolution)**2-(d_SR2/2)**2)/(rayon_os/resolution))
    R1x, R1y = centre_x-int(rayon_os/resolution*np.cos(alpha+beta)),centre_y-int(rayon_os/resolution*np.sin(alpha+beta))
    R2x, R2y = centre_x+int(d_SR2/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_SR2/2)**2))

    #d_SR1 = d_SR1 / resolution
    #d_SR2 = d_SR2 / resolution
    Ez = int(nz / 2)

    # Position Récepteur 1 (décalé sur l'arc / tangentielle)
    #R1x = centre_x + int(d_SR1)
    #R1y = centre_y - int(np.sqrt(np.maximum(0, r_os_vox**2 - d_SR1**2)))
    R1z = Ez

    # Position Récepteur 2
    #R2x = centre_x + int(d_SR2)
    #R2y = centre_y - int(np.sqrt(np.maximum(0, r_os_vox**2 - d_SR2**2)))
    R2z = Ez
    return Ex, Ey, Ez, R1x, R1y,R1z, R2x, R2y, R2z

if __name__ == '__main__':
    vol, nx, ny, nz, centre_x, centre_y, coupe_2d = creer_volume_cylindrique(0.01, 0.08)
    couleurs_tissus = {
        1: [0.5, 0.5, 0.5, 0.25], 2: [0.8, 0.7, 0.5, 0.35],
        3: [0.8, 0.7, 0.2, 0.45], 4: [0.7, 0.4, 0.7, 0.55],
        5: [0.4, 0.8, 1.0, 0.20], 6: [0.9, 0.9, 0.85, 0.75],
        7: [0.7, 0.1, 0.1, 1.0]
    }
    
    plt.figure()
    coupe_couleur = np.zeros([nx, ny, 3])
    
    for tissu_id, rgba in couleurs_tissus.items():
        coupe_couleur[vol[:,:,0] == tissu_id] = rgba[0:3]
        
    x, y, z = coupe_couleur.shape
    image = np.zeros([y, x, z])
    image[:,:,0] = coupe_couleur[:,:,0].T
    image[:,:,1] = coupe_couleur[:,:,1].T
    image[:,:,2] = coupe_couleur[:,:,2].T
    
    plt.imshow(image)
    
    legend_elements = [
        mpatches.Patch(facecolor=couleurs_tissus[1], label='Os'),
        mpatches.Patch(facecolor=couleurs_tissus[2], label='Os spongieux'),
        mpatches.Patch(facecolor=couleurs_tissus[3], label='Épidural'),
        mpatches.Patch(facecolor=couleurs_tissus[4], label='Dure-mère'),
        mpatches.Patch(facecolor=couleurs_tissus[5], label='LCR'),
        mpatches.Patch(facecolor=couleurs_tissus[6], label='Matière Blanche'),
        mpatches.Patch(facecolor=couleurs_tissus[7], label='Matière Grise'),
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=8)
    plt.show()