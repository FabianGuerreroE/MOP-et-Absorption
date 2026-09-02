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
from SimulationMC import Simulation
import os # Importado para verificar si el archivo existe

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