# -*- coding: utf-8 -*-
"""
Created on Tue Jun 30 10:42:13 2026

@author: Fabian
"""
import numpy as np
import pmcx
import matplotlib.pyplot as plt
from generador_volumen import crear_volumen_anatomico, calcular_posiciones_ER
from PropietesOptiques import propietes_Optiques
import os # Importado para verificar si el archivo existe
from SimulationMC import Simulation

#==============================================================================

plt.close('all')

#==============================================================================

#GENERATION DU VOLUME DE LA VERTEBRE

resolution = 0.3 # 1 voxel = 0.1 mm
volz_mm = 15     # Profondeur de 20 mm
distance_ER = np.arange(10,26,1) # Distance en mm entre Emetteur y Recepteur

# 1. Generar el volumen dinámicamente desde las imágenes PNG
vol, nx, ny, nz, centre_x, centre_y, corte_2d = crear_volumen_anatomico(resolution, volz_mm)

# 2. Calcular la posición física adaptándose a la forma de la vértebra
d_ER = distance_ER / resolution
Ex, Ey, Rx, Ry = calcular_posiciones_ER(corte_2d, centre_x, d_ER[10-10])

Ez = nz // 2
Rz = Ez
tailleRx = 0.9 / resolution # 5mm de radio para el receptor
SPO2 = np.arange(0.7,1.01,0.05)
Longueur = np.array([2,3,4])
archivo_resultados = 'Fotones_simulation_10_25_ver300um_2.npz'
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
    print("¡Datos cargados exitosamente! Procediendo a generar las gráficas...\n")
    
    compter = 14*42
    total = len(d_ER)*len(SPO2)*3*2
    Ct = 145 #g/L
    noFotones = 1e7
    for d in [10]:#range(len(d_ER)):
        Ex, Ey, Rx, Ry = calcular_posiciones_ER(corte_2d, centre_x, d_ER[d])
        for L in Longueur:
            for S in range(len(SPO2)):
                for p in range(2):
                    if p == 1:#2
                        phase = 'S'
                    else:
                        phase='D'
                    Coefficients = propietes_Optiques(phase,SPO2[S], Ct, L)
                    Emi1 = [Ex,Ey,Ez]
                    Recep1 = [Rx,Ry,Rz,tailleRx]
                    MOPath[S,L-2,p,d],intensite[S,L-2,p,d],fotondetectes = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                    while fotondetectes<20:
                        noFotones = noFotones*10
                        MOPath[S,L-2,p,d],intensite[S,L-2,p,d],fotondetectes = Simulation(noFotones,resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                    compter = compter+1
                    print(f'############   SIMULATION  : {compter}/{total} ##############')
    print("\nGuardando resultados en disco...")
    np.savez(archivo_resultados, MOPath=MOPath, intensite=intensite, SPO2=SPO2, Longueur=Longueur)
    print(f"¡Resultados guardados exitosamente en '{archivo_resultados}'!\n")
    

else:
    MOPath = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    intensite = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    photonsEnMoelle = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    fotondetectes = np.zeros([len(SPO2),len(Longueur),2,len(d_ER)])
    compter = 0
    total = len(d_ER)*len(SPO2)*3*2
    Ct = 145 #g/L
    noFotones = 1e5
    for d in [10]:# range(len(d_ER)):
        Ex, Ey, Rx, Ry = calcular_posiciones_ER(corte_2d, centre_x, d_ER[d])
        for L in [2]:#Longueur:
            for S in [0]:#range(len(SPO2)):
                for p in range(2):
                    if p == 1:#2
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
    
    print("\nGuardando resultados en disco...")
    np.savez(archivo_resultados, MOPath=MOPath, photonsEnMoelle=photonsEnMoelle, intensite=intensite, fotondetectes=fotondetectes, SPO2=SPO2, Longueur=Longueur)
    print(f"¡Resultados guardados exitosamente en '{archivo_resultados}'!\n")
    
