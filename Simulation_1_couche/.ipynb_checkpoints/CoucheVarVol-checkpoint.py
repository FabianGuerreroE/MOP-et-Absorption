# -*- coding: utf-8 -*-
"""
Created on Tue Jul 28 13:56:17 2026

@author: Fabian
"""
import numpy as np
import matplotlib.pyplot as plt
from PropietesVarVol import propietes_Volume
import os # Importado para verificar si el archivo existe
from SimulerPMCX import Simulation

plt.close('all')

resolution = 0.2 #1mm
archivo_resultados = 'SPO2_cte_Vol_var_4.npz'
volx, voly, volz = 40,40,40 #44 mm par coté
distance_ER = np.arange(10,12,1)#26,1)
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
vol[distance_carre <= (int(39/resolution)**2)] = 1 
Ez = nz//2
Rz = Ez
SPO2 = 0.9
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
    compter = 28*15*3
    total = len(d_ER)*15*3
    Ct = 145 #g/L
    noFotones = 2e6
    Coefficients = np.zeros([2,4])
    for d in np.arange(28,len(d_ER),1):
        Ey = int(centre_y - (d_ER[d] / 2))
        Ry = int(centre_y + (d_ER[d] / 2))
        Ex = int(1/resolution)
        Rx = int(1/resolution)      
        for L in Longueur:
            for V in range(15):
                volume = (5+V/5)/100
                Coefficients = propietes_Volume(volume,SPO2, Ct, L)
                Emi1 = [Ex,Ey,Ez]
                Recep1 = [Rx,Ry,Rz,tailleRx]
                MOPath[L-2,V,d],intensite[L-2,V,d],fotondetectes[L-2,V,d],photonsEnMoelle[L-2,V,d] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                while fotondetectes[L-2,V,d]<100:
                    noFotones = noFotones*5
                    MOPath[L-2,V,d],intensite[L-2,V,d],fotondetectes[L-2,V,d],photonsEnMoelle[L-2,V,d] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                compter = compter+1
                print(f'############   SIMULATION  : {compter}/{total} ##############')
    print("\nGuardando resultados en disco...")
    np.savez(archivo_resultados, MOPath=MOPath, photonsEnMoelle=photonsEnMoelle, intensite=intensite, fotondetectes=fotondetectes, SPO2=SPO2, Longueur=Longueur)
    print(f"¡Resultados guardados exitosamente en '{archivo_resultados}'!\n")

else:
    MOPath = np.zeros([len(Longueur),15,len(d_ER)])
    intensite = np.zeros([len(Longueur),15,len(d_ER)])
    photonsEnMoelle = np.zeros([len(Longueur),15,len(d_ER)])
    fotondetectes = np.zeros([len(Longueur),15,len(d_ER)])
    compter = 0
    total = len(d_ER)*3*15
    Ct = 145 #g/L
    noFotones = 1e7
    continuer = 'o'
    for d in range(len(d_ER)):
        #continuer = input('Continuer? (o : oui / n : non)')
        if continuer == 'n':
            break
        Ey = int(centre_y - (d_ER[d] / 2))
        Ry = int(centre_y + (d_ER[d] / 2))
        Ex = int(1/resolution)
        Rx = int(1/resolution)      
        for L in Longueur:
            for V in range(15):
                volume = (5+V/5)/100
                Coefficients = propietes_Volume(volume,SPO2, Ct, L)
                Emi1 = [Ex,Ey,Ez]
                Recep1 = [Rx,Ry,Rz,tailleRx]
                MOPath[L-2,V,d],intensite[L-2,V,d],fotondetectes[L-2,V,d],photonsEnMoelle[L-2,V,d] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                while fotondetectes[L-2,V,d]<100:
                    noFotones = noFotones*5
                    MOPath[L-2,V,d],intensite[L-2,V,d],fotondetectes[L-2,V,d],photonsEnMoelle[L-2,V,d] = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                compter = compter+1
                print(f'############   SIMULATION  : {compter}/{total} ##############')
    print("\nGuardando resultados en disco...")
    np.savez(archivo_resultados, MOPath=MOPath, photonsEnMoelle=photonsEnMoelle, intensite=intensite, fotondetectes=fotondetectes, SPO2=SPO2, Longueur=Longueur)
    print(f"¡Resultados guardados exitosamente en '{archivo_resultados}'!\n")