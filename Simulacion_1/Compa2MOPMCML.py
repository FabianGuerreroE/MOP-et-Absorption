# -*- coding: utf-8 -*-
"""
Created on Mon Jun 15 14:38:09 2026

@author: Fabian
"""

import numpy as np
import pmcx
import matplotlib.pyplot as plt

# 1. Configuración del Volumen (Vóxeles)
# Tamaño de la matriz: 100x100 en XY, y 200 en Z (para cubrir los 2 cm con dz=0.01)
nx, ny, nz = 100, 100, 200
vol = np.ones((nx, ny, nz), dtype='uint8') # Llenamos con el Medio 1 (Tejido)

# 2. Propiedades Ópticas [n, mua, mus, g]
# El Medio 0 siempre es el ambiente/aire exterior en MCX
prop = [
    [0.0,   0.0, 1.0, 1.0],  # Medio 0: Aire
    [0.11, 110.0, 0.90, 1.46]  # Medio 1: Tu tejido (mua=0.11, mus=110, g=0.9, n=1.46)
]

# 3. Configuración de la Fuente y Simulación
# Mapeo de coordenadas: Origen XY centrado en (50, 50). 
# x = -0.2 cm -> Vóxel: 50 + (-0.2 / 0.01) = 30
cfg = {
    'nphoton': 1000000,          # 1,000,000 de fotones
    'vol': vol,
    'prop': prop,
    'srctype': 'pencil',
    'srcpos': [30, 50, 0],       # Posición en vóxeles [X, Y, Z] (En Python el índice empieza en 0)
    'srcdir': [0, 0, 1],         # Dirección del haz hacia +Z
    'sizein': [0.1, 0.1, 0.1],   # Tamaño del vóxel en mm (0.01 cm de MCML = 0.1 mm)
    'tstart': 0e-9,
    'tend': 5e-9,
    'tstep': 1e-9,
    'savedetflag': 'dp'         # Guarda peso, posición y trayectoria para emular detectores
}

# 4. Configuración de los Detectores (Fotodiodos)
# R_centro=(0.2, 0.0) -> Vóxel X: 50 + (0.2/0.01) = 70. Radio de 0.5 mm (longitud ~ 1 mm)
# T_centro=(-0.2, 0.0) en Z_max -> Vóxel X=30, Z=199
cfg['detpos'] = [
    [70, 50, 0,   0.5]]#,  # Detector 1 (Reflectancia)
    #[30, 50, 199, 0.5]   # Detector 2 (Transmitancia)
#]

# Ejecutar la simulación
res = pmcx.run(cfg)
"""
# 1. Extraer los datos de los fotones detectados
# 'detphoton' tiene una fila por cada fotón que golpeó un detector
det_photons = res['detphoton']

if det_photons.shape[0] == 0:
    print("Ningún fotón llegó a los detectores. Intenta aumentar 'nphoton'.")
else:
    # 2. Constantes físicas necesarias
    c0 = 29979245800.0  # Velocidad de la luz en el vacío en cm/s (2.99e10)
    n_medio = 1.46      # Índice de refracción de tu tejido
    v_medio = c0 / n_medio  # Velocidad de la luz dentro del tejido (cm/s)

    # 3. Identificar las columnas de interés en MCX
    # Columna 0: ID del detector (1 para el primero en detpos, 2 para el segundo, etc.)
    det_ids = det_photons[:, 0]
    
    # En MCX, la última columna suele almacenar el tiempo de vuelo (en segundos)
    # o puedes usar la distancia total recorrida directamente si se configura en 'p'.
    # Con 'spw', la columna 1 suele guardar el tiempo de simulación acumulado.
    tiempos_vuelo = det_photons[:, 1]  
    
    # La penúltima columna almacena el peso final del fotón (su energía remanente)
    pesos_fotones = det_photons[:, -2] 

    # 4. Calcular el MOP para cada detector utilizando la media ponderada
    # Detector 1: Reflectancia
    idx_refl = (det_ids == 1)
    if np.any(idx_refl):
        op_refl = tiempos_vuelo[idx_refl] * v_medio  # Distancia en cm (t * v)
        w_refl = pesos_fotones[idx_refl]
        
        # Media ponderada por intensidad: Sum(w * OP) / Sum(w)
        mop_reflectancia = np.sum(w_refl * op_refl) / np.sum(w_refl)
        print(f"--- DETECTOR 1: REFLECTANCIA ---")
        print(f"Fotones detectados: {np.sum(idx_refl)}")
        print(f"MOP (L_eff): {mop_reflectancia:.4f} cm")
    else:
        print("No se detectaron fotones en el detector de Reflectancia.")

    print("-" * 30)

    # Detector 2: Transmitancia
    idx_trans = (det_ids == 2)
    if np.any(idx_trans):
        op_trans = tiempos_vuelo[idx_trans] * v_medio  # Distancia en cm
        w_trans = pesos_fotones[idx_trans]
        
        mop_transmitancia = np.sum(w_trans * op_trans) / np.sum(w_trans)
        print(f"--- DETECTOR 2: TRANSMITANCIA ---")
        print(f"Fotones detectados: {np.sum(idx_trans)}")
        print(f"MOP (L_eff): {mop_transmitancia:.4f} cm")
    else:
        print("No se detectaron fotones en el detector de Transmitancia.")
"""
if 'detp' in res:
    fotones_detectados = res['detp']

    # En esta versión de pmcx, res['detp'] puede ser un arreglo NumPy bruto
    # que necesita convertirse a un diccionario legible por pmcx.detphoton.
    if isinstance(fotones_detectados, np.ndarray):
        medianum = len(cfg['prop']) - 1
        fotones_detectados = pmcx.detphoton(
            fotones_detectados,
            medianum,
            cfg['savedetflag'],
            cfg.get('issaveref', 0),
        )

    trayectorias_parciales = fotones_detectados['ppath']

    # Sumar el camino total de cada fotón individual (OP_j)
    camino_total_por_foton = np.sum(trayectorias_parciales, axis=1)

    # El MOP es simplemente el promedio estadístico de todos esos caminos
    MOP = np.mean(camino_total_por_foton)

    print(f"El MOP calculado por MCX es: {MOP} milímetros")
else:
    print("No se guardaron datos de detector. Revisa cfg['savedetflag'].")