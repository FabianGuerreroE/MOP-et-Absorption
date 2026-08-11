# -*- coding: utf-8 -*-
"""
Created on Mon Jul 27 13:36:29 2026

@author: Fabian
"""
import numpy as np
import matplotlib.pyplot as plt
from PropietesCouche import propietes_1Couche
import os # Importado para verificar si el archivo existe
from SimulerPMCX import Simulation

plt.close('all')

resolution = 0.2 #1mm
archivo_resultados = 'Sans_Sang__2.npz'
volx, voly, volz = 40,40,40 #50 mm par coté
distance_ER = np.arange(10,26,0.5)
d_ER = distance_ER/resolution
Longueur = np.array([2,3,4])#int(input("Quelle est la longueur d'onde ?\n1. 670 nm\n2. 770 nm\n3. 810 nm\n4. 850 nm\n5. 950 nm\n >"))
tailleRx = 0.9/resolution #0.9mm de rayon pour le recepteur
nx, ny, nz = int(volx/resolution),int(voly/resolution),int(volz/resolution)
vol = np.zeros((nx, ny, nz), dtype=np.uint8)

# Systeme coordoné au centre
centre_x, centre_y = nx // 2,ny // 2
X,Y = np.ogrid[:nx,:ny]
#distance_carre = np.zeros([nx,ny])
distance_carre = (nx-X)**2+(Y-Y)**2

#==============================================================================
#CREATION DE LA COUCHE

# Couche 1: os

rayon_os = 16 #16 mm
vol[distance_carre <= (int(39/resolution)**2)] = 1 
Ez = nz//2
Rz = Ez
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
    photonsEnMoelle = datos_guardados['photonsEnMoelle']
    fotondetectes = datos_guardados['fotondetectes']
    print("¡Datos cargados exitosamente! Procediendo a generar las gráficas...\n")
    compter = 24*3
    total = 3
    #Ct = 145 #g/L
    noFotones = 1e5
    Ey = centre_y
    Ry = centre_y
    Ex = int(1/resolution)
    Rx = nx-1     
    for L in Longueur:
        Coefficients = propietes_1Couche('N',0, 0, L)
        Emi1 = [Ex,Ey,Ez]
        Recep1 = [Rx,Ry,Rz,tailleRx]
        MOPath[L-2],intensite[L-2],fotondetectes[L-2],photonsEnMoelle[L-2] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
        while fotondetectes[L-2]<10:
            noFotones = noFotones*5
            MOPath[L-2],intensite[L-2],fotondetectes[L-2],photonsEnMoelle[L-2] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
        compter = compter+1
        print(f'############   SIMULATION  : {compter}/{total} ##############')
    print("\nGuardando resultados en disco...")
    np.savez(archivo_resultados, MOPath=MOPath, photonsEnMoelle=photonsEnMoelle, intensite=intensite, fotondetectes=fotondetectes,Longueur=Longueur)
    print(f"¡Resultados guardados exitosamente en '{archivo_resultados}'!\n")

else:
    MOPath = np.zeros(len(Longueur))
    intensite = np.zeros(len(Longueur))
    photonsEnMoelle = np.zeros(len(Longueur))
    fotondetectes = np.zeros(len(Longueur))
    compter = 0
    total = 3
    #Ct = 145 #g/L
    noFotones = 1e8
    Ey = centre_y
    Ry = centre_y
    Ex = int(1/resolution)
    Rx = nx-1     
    for L in Longueur:
        Coefficients = propietes_1Couche('N',0, 0, L)
        Emi1 = [Ex,Ey,Ez]
        Recep1 = [Rx,Ry,Rz,tailleRx]
        MOPath[L-2],intensite[L-2],fotondetectes[L-2],photonsEnMoelle[L-2] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
        while fotondetectes[L-2]<10:
            noFotones = noFotones*5
            MOPath[L-2],intensite[L-2],fotondetectes[L-2],photonsEnMoelle[L-2] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
        compter = compter+1
        print(f'############   SIMULATION  : {compter}/{total} ##############')
    print("\nGuardando resultados en disco...")
    #np.savez(archivo_resultados, MOPath=MOPath, photonsEnMoelle=photonsEnMoelle, intensite=intensite, fotondetectes=fotondetectes, Longueur=Longueur)
    print(f"¡Resultados guardados exitosamente en '{archivo_resultados}'!\n")