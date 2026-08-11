# -*- coding: utf-8 -*-
"""
Created on Tue Jul 21 10:49:14 2026

@author: Fabian
"""
import numpy as np
import matplotlib.pyplot as plt
from PropietesCouche import propietes_1Couche
import os # Importado para verificar si el archivo existe
from SimulerPMCX import Simulation

plt.close('all')

resolution = 0.2 #1mm
archivo_resultados = 'Une_couche_200um_1.npz'
volx, voly, volz = 50,50,50 #44 mm par coté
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
#CREATION DES CILINDRES

# Couche 1: os

rayon_os = 16 #16 mm
vol[distance_carre <= (int(50/resolution)**2)] = 1 
Ez = nz//2
Rz = Ez
SPO2 = np.arange(0.7,1.01,0.05)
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
    compter = 24*42
    total = len(d_ER)*len(SPO2)*3*2
    Ct = 145 #g/L
    noFotones = 1e5
    Coefficients = np.zeros([2,4])
    for d in [0]:#np.arange(24,len(d_ER),1):
        Ey = centre_y#int(centre_y - (d_ER[d] / 2))
        Ry = centre_y#int(centre_y + (d_ER[d] / 2))
        Ex = int(2/resolution)
        Rx = int(52/resolution)-1      
        for L in Longueur:
            for S in range(len(SPO2)):
                for p in range(2):
                    if p == 0:
                        phase = 'S'
                    else:
                        phase='D'
                    Coefficients = propietes_1Couche(phase,SPO2[S], Ct, L)
                    Emi1 = [Ex,Ey,Ez]
                    Recep1 = [Rx,Ry,Rz,tailleRx]
                    MOPath[S,L-2,p,d],intensite[S,L-2,p,d],fotondetectes[S,L-2,p,d],photonsEnMoelle[S,L-2,p,d] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                    while fotondetectes[S,L-2,p,d]<10:
                        noFotones = noFotones*5
                        MOPath[S,L-2,p,d],intensite[S,L-2,p,d],fotondetectes[S,L-2,p,d],photonsEnMoelle[S,L-2,p,d] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                    compter = compter+1
                    print(f'############   SIMULATION  : {compter}/{total} ##############')
    #print("\nGuardando resultados en disco...")
    #np.savez(archivo_resultados, MOPath=MOPath, photonsEnMoelle=photonsEnMoelle, intensite=intensite, fotondetectes=fotondetectes, SPO2=SPO2, Longueur=Longueur)
    #print(f"¡Resultados guardados exitosamente en '{archivo_resultados}'!\n")

else:
    MOPath = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    intensite = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    photonsEnMoelle = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    fotondetectes = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    compter = 0
    total = len(d_ER)*len(SPO2)*3*2
    Ct = 145 #g/L
    noFotones = 1e5
    for d in range(len(d_ER)):
        Ey = int(centre_y - (d_ER[d] / 2))
        Ry = int(centre_y + (d_ER[d] / 2))
        Ex = int(2/resolution)
        Rx = int(2/resolution)      
        for L in Longueur:
            for S in range(len(SPO2)):
                for p in range(2):
                    if p == 0:
                        phase = 'S'
                    else:
                        phase='D'
                    Coefficients = propietes_1Couche(phase,SPO2[S], Ct, L)
                    Emi1 = [Ex,Ey,Ez]
                    Recep1 = [Rx,Ry,Rz,tailleRx]
                    MOPath[S,L-2,p,d],intensite[S,L-2,p,d],fotondetectes[S,L-2,p,d],photonsEnMoelle[S,L-2,p,d] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                    while fotondetectes[S,L-2,p,d]<10:
                        noFotones = noFotones*5
                        MOPath[S,L-2,p,d],intensite[S,L-2,p,d],fotondetectes[S,L-2,p,d],photonsEnMoelle[S,L-2,p,d] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                    compter = compter+1
                    print(f'############   SIMULATION  : {compter}/{total} ##############')
    print("\nGuardando resultados en disco...")
    np.savez(archivo_resultados, MOPath=MOPath, photonsEnMoelle=photonsEnMoelle, intensite=intensite, fotondetectes=fotondetectes, SPO2=SPO2, Longueur=Longueur)
    print(f"¡Resultados guardados exitosamente en '{archivo_resultados}'!\n")