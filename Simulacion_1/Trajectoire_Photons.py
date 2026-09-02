# -*- coding: utf-8 -*-
"""
Created on Mon Jun  8 15:52:26 2026

@author: Fabian
"""

import numpy as np
import pmcx
import matplotlib.pyplot as plt

def Simulation(resolution, vol, Emeteur, Recepteur, Propietes, cx, cy):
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
    cfg['nphoton'] = 2e3            # 2,000 fotones es perfecto y seguro para trackear

    # Posición del fotodetector
    cfg['detpos'] = [Recepteur]
    cfg['savedetflag'] = 'dp'
    cfg['issaveref'] = 0
    cfg['unitinmm'] = resolution

    # =======================================================================
    # AGREGADO: CONFIGURACIÓN DE TRACKING DE FOTONES
    # =======================================================================
    cfg['debuglevel'] = 'MP'          # 'M' para guardar trayectorias, 'P' para progreso
    cfg['maxjumpdebug'] = 10000000    # Tamaño del buffer de colisiones en la GPU

    #------------------------------------------------------------------------
    # Ejecutar en la GPU (Quadro T1000)
    res = pmcx.run(cfg)
    trayectorias = None
    historial_trayectorias = None

    if 'detp' in res:
        fotones_detectados = res['detp']

        if isinstance(fotones_detectados, np.ndarray):
            medianum = len(cfg['prop']) - 1
            fotones_detectados = pmcx.detphoton(
                fotones_detectados,
                medianum,
                cfg['savedetflag'],
                cfg.get('issaveref', 0),
            )

        trayectorias = fotones_detectados['ppath']

        # Sumar el camino total de cada fotón individual (OP_j)
        camino_total_por_foton = np.sum(trayectorias, axis=1)
        MOP = np.mean(camino_total_por_foton)
        print(f"Le MOP calculé par MCX est: {MOP:.4f} milimetres")
        
    else:
        print("Les informations du capteur ne sont pas sauvegardés. Verifiez cfg['savedetflag'].")
        
    flujo = res['flux']
    
    # Extraemos el historial de posiciones si el simulador lo generó con éxito
    if 'traj' in res:
        historial_trayectorias = res['traj']
    
    # Ahora regresamos TRIPLE variable: flujo, ppath y las trayectorias geométricas
    return flujo, trayectorias, historial_trayectorias

# ===========================================================================
# CONFIGURACIÓN DEL ENTORNO GEOMÉTRICO
# ===========================================================================
plt.close('all')

resolution = 0.5 
volx, voly, volz = 34, 34, 44 
distance_ER = 10 
d_ER = distance_ER/resolution
tailleRx = 5/resolution 
nx, ny, nz = int(volx/resolution), int(voly/resolution), int(volz/resolution)
vol = np.zeros((nx, ny, nz), dtype=np.uint8)

# Systeme coordoné au centre
centre_x, centre_y = nx // 2, ny // 2
Y, X = np.ogrid[:ny, :nx]
distance_carre = (X - centre_x)**2 + (Y - centre_y)**2

# CREATION DES CYLINDRES
rayon_os = 16 
vol[distance_carre <= (int(rayon_os/resolution))**2] = 1 
Ey, Ex = centre_x-int(d_ER/2), centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_ER/2)**2))
Ry, Rx = centre_x+int(d_ER/2), centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_ER/2)**2))
Ez = nz//2
Rz = Ez

# Capas internas de la médula
vol[distance_carre <= (int(11/resolution))**2] = 2  # Epidural
vol[distance_carre <= (int(9/resolution))**2] = 3   # Dure-mère
vol[distance_carre <= (int(8/resolution))**2] = 4   # Méninges
vol[distance_carre <= (int(7/resolution))**2] = 5   # LCR
vol[distance_carre <= (int(6/resolution))**2] = 6   # Matière blanche
vol[distance_carre <= (int(3/resolution))**2] = 7   # Matière gris

# PROPIEDADES ÓPTICAS (E770)
E770 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.013, 15.0, 0.90, 1.550], # ID 1: Os Vertebre
    [0.003, 10.2, 0.90, 1.440], # ID 2: épidural
    [0.015, 19.5, 0.88, 1.470], # ID 3: dure-mére
    [0.018, 20.0, 0.88, 1.460], # ID 4: méninges
    [0.004, 0.30, 0.89, 1.335], # ID 5: LCR
    [0.080, 39.0, 0.85, 1.380], # ID 6: Matière blanche
    [0.020, 8.4, 0.90, 1.370]   # ID 7: Matière gris
]

# Ejecución de la simulación atrapando los tres valores devueltos
Emi1 = [Ex, Ey, Ez]
Recep1 = [Rx, Ry, Rz, tailleRx]

# =======================================================================
# LLAMADA ACTUALIZADA
# =======================================================================
flujo_4d, trayectorias_parciales1, traj_3d = Simulation(resolution, vol, Emi1, Recep1, E770, centre_x, centre_y)

#_________________________________________________________________________
# =======================================================================
# VISUALIZACIÓN TRIDIMENSIONAL DE LAS TRAYECTORIAS (TRACKING)
# =======================================================================
if traj_3d is not None and len(traj_3d) > 0:
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    # Ponemos un límite de puntos a graficar para proteger la RAM y no congelar el IDE
    max_puntos = min(len(traj_3d), 10000)
    
    # 1. Detectar el formato de la estructura de datos de MCX
    if hasattr(traj_3d, 'dtype') and traj_3d.dtype.names is not None:
        # Formato A: Arreglo estructurado de C (posee nombres de campos como 'pos')
        x = traj_3d['pos'][:max_puntos, 0]
        y = traj_3d['pos'][:max_puntos, 1]
        z = traj_3d['pos'][:max_puntos, 2]
    else:
        # Formato B: Matriz NumPy pura (N, 3) o (N, 4) donde las primeras 3 columnas son X, Y, Z
        x = traj_3d[:max_puntos, 0]
        y = traj_3d[:max_puntos, 1]
        z = traj_3d[:max_puntos, 2]
        
    # 2. Dibujar la línea continua que conecta los choques de los fotones
    # Usamos un alpha bajo para ver la densidad de las rutas superpuestas
    ax.plot(x, y, z, color='gold', alpha=0.5, linewidth=0.6, label='Rutas de colisión')
    
    # Opcional: Dibujar pequeños puntos en cada choque individual para ver dónde interactúan más
    ax.scatter(x, y, z, c=x, cmap='autumn', s=1, alpha=0.3)

    # 3. Marcar físicamente la posición de tus optodos
    ax.scatter(Emi1[0], Emi1[1], Emi1[2], color='red', s=200, marker='*', depthshade=False, label='Emisor NIRS')
    ax.scatter(Recep1[0], Recep1[1], Recep1[2], color='blue', s=200, marker='*', depthshade=False, label='Detector NIRS')

    # Configuración de la visualización geométrica
    ax.set_title(f'Tracking Geométrico de Fotones (Primeros {max_puntos} eventos)')
    ax.set_xlabel('Eje X (Profundidad)')
    ax.set_ylabel('Eje Y (Arco lateral)')
    ax.set_zlabel('Eje Z (Largo de la médula)')
    
    # Ajustamos la perspectiva inicial de la cámara de Spyder
    ax.view_init(elev=30, azim=60)
    ax.legend(loc='upper right')
    
    plt.show()
else:
    print("\n[Aviso] No hay datos geométricos en 'traj_3d' para graficar. Verifica la memoria de la GPU.")