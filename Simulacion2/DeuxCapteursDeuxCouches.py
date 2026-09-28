# -*- coding: utf-8 -*-
"""
Created on Wed Sep  9 20:34:23 2026

@author: Fabian
"""
import numpy as np
from SimulerMOP import SimulationMOP
from GenerateurCylindre2Couches import creer_volume_cylindrique, calculer_positions_ER1R2
from Proprietes2Couches import propietes_Optiques

resolution = 0.05 # 0.3 mm por vóxel
volz = 32
vol,nx,ny,nz,centre_x,centre_y, coupe_2d = creer_volume_cylindrique(resolution, volz)
print(nx,ny,nz)
fichier = 'DeuxCouches2CaptVariationMoelle.npz'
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
#============================================
# VOLUME DE SANG DANS CHAQUE COUCHE
#============================================
V_fs = np.array([
    0.0,    # ID 0: Air 
    0.0,   # ID 1: Couverture 
    0.024011628   # Moelle
])
# ==========================================
# PROPRIÉTÉS OPTIQUES [mu_a, mu_s, g, n]
# ==========================================
SPO2 = np.arange(0.7,1.01,0.1)
Ct = 145 #g/L Concentration d'hemoglobine en sang
nPhotons = 1e8
couches = np.max(vol)
MOP = np.zeros([couches+1,2,3,9,len(SPO2)])
intensite_normalisee = np.zeros([2,3,9,len(SPO2)])
QuantitePhotons = np.zeros([2,3,9,len(SPO2)])
photonsMoelle = np.zeros([2,3,9,len(SPO2)])
total = 3*9*len(SPO2)
compte = 0
for L in range(3):
    for S in range(len(SPO2)):
        for V in range(9):
            volume = (V*2)/100 #Variation de volume de 8% (92 - 100% de perfusion)
            props = propietes_Optiques(volume,SPO2[S],Ct,V_fs,L+2)
            # ==========================================
            # Simulation MCX
            # ==========================================
            MOP[:,0,L,V,S], intensite_normalisee[0,L,V,S], QuantitePhotons[0,L,V,S], photonsMoelle[0,L,V,S] = SimulationMOP(nPhotons,resolution,vol,couches,[Ex,Ey,Ez],[R1x, R1y, R1z, tailleRx1],props,centre_x,centre_y)
            MOP[:,1,L,V,S], intensite_normalisee[1,L,V,S], QuantitePhotons[1,L,V,S], photonsMoelle[1,L,V,S] = SimulationMOP(nPhotons*2,resolution,vol,couches,[Ex,Ey,Ez],[R2x, R2y, R2z, tailleRx2],props,centre_x,centre_y)
            compte = compte+1
            print(f'\nSimulation {compte/total}\n')

print('Sauvegardant les tableaux dans le fichier ...')
np.savez(fichier, MOPath=MOP, photonsEnMoelle=photonsMoelle, intensite=intensite_normalisee, fotondetectes=QuantitePhotons, SPO2=SPO2 , photonsEmis = nPhotons)
print(f"Resultats sauves dans '{fichier}'!\n")
