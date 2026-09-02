# -*- coding: utf-8 -*-
"""
Created on Fri Jun  5 14:40:19 2026

@author: Fabian
"""

import numpy as np
import pmcx
import matplotlib.pyplot as plt

#plt.close('all')

resolution = 0.2 #1mm
volx, voly, volz = 34,34,44 #44 mm par coté
distance_ER = 4.4 #Distance entre Emeteur et Recepteur en mm.
d_ER = distance_ER/resolution
tailleRx = 5/resolution #5mm de rayon pour le recepteur
nx, ny, nz = int(volx/resolution),int(voly/resolution),int(volz/resolution)
vol = np.zeros((nx, ny, nz), dtype=np.uint8)

# Systeme coordoné au centre
centre_x, centre_y = nx // 2, ny // 2
Y, X = np.ogrid[:ny, :nx]
distance_carre = (X - centre_x)**2 + (Y - centre_y)**2

#==========================================
#CREATION DES CILINDRES

# Couche 1: os
rayon_os = 16 #21 mm
vol[distance_carre <= (int(rayon_os/resolution))**2] = 1 
Ey, Ex = centre_x-int(d_ER/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_ER/2)**2))
Ry, Rx = centre_x+int(d_ER/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_ER/2)**2))
Ez = int(nz/2)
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

#===========================================================================

#PROPIÉTÉS DES TISSUES par lambda

# Propietes optiques [mu_a, mu_s, g, n] par longeur d'onde

E770 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.013, 15.0, 0.90, 1.550], # ID 1: Os Vertebre
    [0.003, 10.2, 0.90, 1.440], # ID 2: épidural
    [0.015, 19.5, 0.88, 1.470], # ID 3: dure-mére
    [0.018, 20.0, 0.88, 1.460],  # ID 4: méninges : aracnoides et piamère
    [0.004, 0.30, 0.89, 1.335], # ID 5: LCR
    [0.080, 39.0, 0.85, 1.380], # ID 6: Matière blanche
    [0.020, 8.4, 0.90, 1.370]   # ID 7: Matière gris
]

#--------------------------------------------------------------------------

# Configuration du simulateur
cfg = {}
cfg['vol'] = vol
cfg['tstart'] = 0.0 # Temp de commencement
cfg['tend'] = 4e-9  # Temp de finalisation (nanosecondes)
cfg['tstep'] = 1e-10 # time step

cfg['prop'] = E770

#---------------------------------------------------------------------------

# Position de la source NIRS (x, y, z)
# La ponemos en el centro (30), un poco corrida (20) y en la superficie (0)

cfg['srcpos'] = [Rx,Ry, Rz]
cfg['srcdir'] = [np.sqrt((rayon_os/resolution)**2-(d_ER/2)**2)/(rayon_os/resolution), d_ER/(2*rayon_os/resolution), 0.0] # Apuntando directo hacia abajo (eje Z positivo)
cfg['nphoton'] = 1e7            # Lanzar 10000 fotones para prueba rápida

# Posición del fotodetector (A una distancia 'd' de la fuente)
# detectorpos tiene el formato: [x, y, z, radio_del_detector]
cfg['detpos'] = [[Ex,Ey, Ez, tailleRx]]
cfg['savedetflag'] = 'dpw'
cfg['issaveref'] = 0

cfg['unitinmm'] = resolution


#------------------------------------------------------------------------

# Ejecutar en la GPU (Quadro T1000)
res = pmcx.run(cfg)

if 'detp' in res:
    photons_bruts = res['detp']

    # 1. Convertir la matrice brute en dictionnaire contenant 'ppath'
    if isinstance(photons_bruts, np.ndarray):
        medianum = len(cfg['prop']) - 1
        photons_detectes = pmcx.detphoton(
            photons_bruts,
            medianum,
            cfg['savedetflag'],
            cfg.get('issaveref', 0),
        )
    else:
        photons_detectes = photons_bruts

    distances = photons_detectes['ppath']

    # 2. Utiliser detweight pour calculer les poids exacts basés sur mu_a et ppath
    try:
        # detweight a besoin du dictionnaire (photons_detectes) et des propriétés (cfg['prop'])
        poids_photons = pmcx.detweight(photons_detectes, prop=np.array(cfg['prop']), unitinmm=cfg['unitinmm'])
        
        # Selon la version, detweight peut retourner un dictionnaire ou directement un tableau numpy
        if isinstance(poids_photons, dict):
            poids_photons = poids_photons.get('w', poids_photons.get('w0', None))
        
        if poids_photons is not None:
            intensite_totale = np.sum(poids_photons)#/nPhotons
            print(f"Nombre de photons détectés : {len(poids_photons)}")
            print(f"Intensité réelle (Somme des poids calculée par detweight) : {intensite_totale}")
        else:
            intensite_totale = 0
            print("Attention : Impossible d'extraire les poids depuis detweight.")
            
    except Exception as e:
        intensite_totale = 0
        print(f"Erreur lors du calcul des poids avec detweight : {e}")
        
    # Addition des distances parcourues en chaque couche par photon (OP_j)
    chemin_total_par_photon = np.sum(distances, axis=1)

    # MOP = moyenne des chemins parcourus par chaque photon
    MOP = np.mean(chemin_total_par_photon)*resolution

    print(f"Le MOP calculé par MCX est: {MOP} milimetres")

#-------------------------------------------------------------------------------------------

# Extraemos la matriz de dispersión de luz (Flujo)
# Esta matriz tiene exactamente el mismo tamaño que tu mundo (60x60x60)
flujo_4d = res['flux']

# # 2. SUMAMOS todos los tiempos (eje 3) para obtener la dispersión total acumulada (3D real)

# flujo_3d = np.sum(flujo_4d, axis=3)

# # 3. Aplicamos la escala logarítmica para poder visualizar el decaimiento de la luz
# flujo_log = np.log10(flujo_3d + 1e-9)

# # Queremos ver un corte longitudinal de la médula
# # Como pusimos el emisor y receptor en Z=20, cortamos el cilindro por esa mitad
# corte_dispersion = flujo_log[:, :, Ez]

# # ==========================================
# # PLOTEAR EL RESULTADO
# # ==========================================
# plt.figure(figsize=(10, 6))

# # Al hacer .T, matplotlib ahora recibirá una matriz 2D perfecta.
# img = plt.imshow(corte_dispersion, cmap='inferno', interpolation='bilinear')

# plt.colorbar(img, label='Log10(Densidad de Fotones)')
# plt.title('Mapa de Dispersión: Migración de Fotones en la Médula Espinal')
# plt.xlabel('Eje X (Profundidad anatómica)')
# plt.ylabel('Eje Z (Separación Emisor-Detector)')

# # Opcional: Marcar dónde están tus optodos
# plt.plot(Ey, Ex,'r*', markersize=12, label='Emisor NIRS') 
# plt.plot(Ry, Rx,'b*', markersize=12, label='Detector NIRS')

# plt.legend(loc='upper right')
# plt.show()


#===============================================================================
# Posición de la fuente NIRS (x, y, z)
# La ponemos en el centro (30), un poco corrida (20) y en la superficie (0)
cfg['srcpos'] = [Ex,Ey, Ez] 
#cfg['srcpos'] = [22.0-np.sqrt(416), 15.0, 20.0] 
cfg['srcdir'] = [np.sqrt((rayon_os/resolution)**2-(d_ER/2)**2)/(rayon_os/resolution), d_ER/(2*rayon_os/resolution), 0.0] # Apuntando directo hacia abajo (eje Z positivo)
cfg['nphoton'] = 1e7            # Lanzar 10000 fotones para prueba rápida

# Posición del fotodetector (A una distancia 'd' de la fuente)
# detectorpos tiene el formato: [x, y, z, radio_del_detector]
cfg['detpos'] = [[Rx,Ry, Rz, tailleRx]]
#cfg['detpos'] = [[22.0-np.sqrt(416.0), 25.0, 20.0, 2.0]]
cfg['savedetflag'] = 'dp'
cfg['issaveref'] = 0
cfg['unitinmm'] = resolution


#------------------------------------------------------------------------

# Ejecutar en la GPU (Quadro T1000)
res2 = pmcx.run(cfg)

if 'detp' in res2:
    fotones_detectados2 = res2['detp']

    # En esta versión de pmcx, res['detp'] puede ser un arreglo NumPy bruto
    # que necesita convertirse a un diccionario legible por pmcx.detphoton.
    if isinstance(fotones_detectados2, np.ndarray):
        medianum = len(cfg['prop']) - 1
        fotones_detectados2 = pmcx.detphoton(
            fotones_detectados2,
            medianum,
            cfg['savedetflag'],
            cfg.get('issaveref', 0),
        )

    trayectorias_parciales2 = fotones_detectados2['ppath']

    # Sumar el camino total de cada fotón individual (OP_j)
    camino_total_por_foton2 = np.sum(trayectorias_parciales2, axis=1)

    # El MOP es simplemente el promedio estadístico de todos esos caminos
    MOP2 = np.mean(camino_total_por_foton2)

    print(f"Le MOP calculé par MCX est: {MOP2} milimetres")
    Gris2 = 0
    Blanche2 = 0
    Total = len(trayectorias_parciales2)
    
    for i in range(Total):
        if trayectorias_parciales2[i,6] >0:
            Gris2 = Gris2+1
        if trayectorias_parciales2[i,5] >0:
            Blanche2 = Blanche2+1
            
    print(f"Photons detectés: {Total}")
    print(f"Photons ayant traversé la matière gris: {Gris2}")
    print(f"Photons ayant traversé la matière Blanche: {Blanche2}")
else:
    print("Les informations du capteur ne sont pas sauvegardés. Verifiez cfg['savedetflag'].")

#-------------------------------------------------------------------------------------------

# Extraemos la matriz de dispersión de luz (Flujo)
# Esta matriz tiene exactamente el mismo tamaño que tu mundo (60x60x60)
flujo_4d2 = res2['flux']

# # 2. SUMAMOS todos los tiempos (eje 3) para obtener la dispersión total acumulada (3D real)
# flujo_3d2 = np.sum(flujo_4d2, axis=3)

# # 3. Aplicamos la escala logarítmica para poder visualizar el decaimiento de la luz
# flujo_log2 = np.log10(flujo_3d2 + 1e-9)


# # Queremos ver un corte longitudinal de la médula
# # Como pusimos el emisor y receptor en Z=20, cortamos el cilindro por esa mitad
# corte_dispersion2 = flujo_log2[:, :, Ez]

# # ==========================================
# # PLOTEAR EL RESULTADO
# # ==========================================
# plt.figure(figsize=(10, 6))

# # Al hacer .T, matplotlib ahora recibirá una matriz 2D perfecta.
# img = plt.imshow(corte_dispersion2, cmap='inferno', interpolation='bilinear')

# plt.colorbar(img, label='Log10(Densidad de Fotones)')
# plt.title('Mapa de Dispersión: Migración de Fotones en la Médula Espinal')
# plt.xlabel('Eje X (Profundidad anatómica)')
# plt.ylabel('Eje Z (Separación Emisor-Detector)')

# # Opcional: Marcar dónde están tus optodos
# plt.plot(Ry,Rx,'r*', markersize=12, label='Emisor NIRS') 
# plt.plot(Ry,Rx,'b*', markersize=12, label='Detector NIRS')

# plt.legend(loc='upper right')
# plt.show()

#----------------------------------------------------------------------
flujo_4d_banane = np.zeros([nx,ny,nz,40])
for i in range(40):
    for j in range(40):
        flujo_4d_banane[:,:,:,i] = flujo_4d_banane[:,:,:,i]+flujo_4d[:,:,:,i]*flujo_4d2[:,:,:,j]

flujo_3d_banane = np.sum(flujo_4d_banane,axis = 3)
flujo_3d_banane = flujo_3d_banane/np.max(flujo_3d_banane)*Total

flujo_log_banane = np.log10(flujo_3d_banane + 1e-9)


# Queremos ver un corte longitudinal de la médula
# Como pusimos el emisor y receptor en Z=20, cortamos el cilindro por esa mitad
corte_dispersion_banane = flujo_log_banane[:, :, 20]

# ==========================================
# PLOTEAR EL RESULTADO
# ==========================================
plt.figure(figsize=(10, 6))
img = plt.imshow(flujo_3d_banane[:,:,Ez],cmap = 'rainbow', interpolation='bilinear')
plt.colorbar(img, label='Densidad de Fotones')
contorno = vol[:, :,Ez]
plt.contour(np.linspace(0, nx, nx), np.linspace(0, ny , ny),
            contorno, levels=[0.5, 1.5, 2.5,3.5,4.5,5.5,6.5], colors='black', linewidths=0.8, alpha=0.6)

plt.figure(figsize=(10, 6))

# Al hacer .T, matplotlib ahora recibirá una matriz 2D perfecta.
img = plt.imshow(corte_dispersion_banane,cmap = 'rainbow',interpolation='bilinear')
plt.colorbar(img, label='Log10(Densidad de Fotones)')
contorno = vol[:, :, 20]
plt.contour(np.linspace(0, nx, nx), np.linspace(0, ny , ny),
            contorno, levels=[0.5, 1.5, 2.5,3.5,4.5,5.5,6.5], colors='black', linewidths=0.8, alpha=0.6)


# ==========================================
# CÁLCULO DE LA TRAYECTORIA MEDIA (CENTRO DE MASA)
# ==========================================
# Usamos el mapa lineal ANTES del logaritmo para que la matemática 
# de la probabilidad sea correcta. Cortamos en Z=20 como en tu gráfica.
corte_lineal = flujo_3d_banane[:, :, Ez]

# Definimos el tramo entre el emisor (Y=15) y el receptor (Y=25)
rango_y = np.arange(Ey, Ry)
trayectoria_media_x = []

for y in rango_y:
    # Extraemos la columna de profundidades (X) para este paso Y
    columna_x = corte_lineal[:, y]
    
    # Calculamos la "masa total" de probabilidad en esta columna
    masa_total = np.sum(columna_x)
    
    if masa_total > 0:
        # Arreglo con los índices (0, 1, 2, ..., 39)
        indices_x = np.arange(len(columna_x))
        
        # Fórmula del centro de masa: Suma(posición * peso) / Suma(pesos)
        centro_x = np.sum(indices_x * columna_x) / masa_total
        trayectoria_media_x.append(centro_x)
    else:
        # Si no hay luz en esa columna, guardamos un valor nulo
        trayectoria_media_x.append(np.nan)

# ==========================================
# PLOTEAR EL RESULTADO
# ==========================================
#plt.figure(figsize=(9, 8))

# Ploteamos el mapa logarítmico de fondo como lo tenías
#img = plt.imshow(corte_dispersion_banane, cmap='magma', interpolation='bilinear', origin='lower')
#plt.colorbar(img, label='Sensibilidad Log10')

# ¡DIBUJAMOS LA TRAYECTORIA MEDIA!
# La graficamos en color cian ('c') o verde ('g') para que resalte
plt.plot(rango_y, trayectoria_media_x, 'c--', linewidth=2.5, label='Trayectoria Media (Centroide)')

plt.title('Ruta Óptica con Trayectoria Media Calculada')
plt.xlabel('Eje Y (Arco de la médula)')
plt.ylabel('Eje X (Profundidad)')

# Graficamos las estrellas
plt.plot(Ey, Ex, 'r*', markersize=15, label='Emisor NIRS') 
plt.plot(Ry, Rx, 'b*', markersize=15, label='Detector NIRS')

# ==========================================
# PLOTEO 3D DEL PLÁTANO ÓPTICO (MAPA DE SENSIBILIDAD)
# ==========================================

# 1. Definir un umbral para ignorar el fondo oscuro/ruido
# Mostramos solo los vóxeles cuya intensidad supere el 5% del valor máximo
umbral = np.max(flujo_3d_banane) * 0.05 

# 2. Extraer las coordenadas exactas que superan el umbral
x_coords, y_coords, z_coords = np.where(flujo_3d_banane > umbral)

# 3. Extraer el valor de intensidad en esas coordenadas para asignarles un color
intensidades = flujo_3d_banane[x_coords, y_coords, z_coords]

# 4. Crear la figura tridimensional
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')

# 5. Graficar la nube de fotones
# s = tamaño del punto, c = color (intensidad), alpha = transparencia
scatter = ax.scatter(x_coords, y_coords, z_coords, 
                     c=intensidades, cmap='magma', s=15, alpha=0.15, edgecolors='none')

plt.colorbar(scatter, label='Intensidad de Sensibilidad', shrink=0.7)

# 6. Marcar el emisor y el receptor en el espacio 3D
# Extraemos las coordenadas de tus variables Emi2 y Recep2
ax.scatter(Ex, Ey, Ez, color='red', s=200, marker='*', label='Emisor NIRS')
ax.scatter(Rx, Ry, Rz, color='blue', s=200, marker='*', label='Detector NIRS')

# Configuración visual de los ejes
ax.set_title('Modelo 3D del Plátano Óptico en la Médula Espinal')
ax.set_xlabel('Eje X (Profundidad anatómica)')
ax.set_ylabel('Eje Y (Arco lateral)')
ax.set_zlabel('Eje Z (Largo de la médula)')

# Invertir el eje X si quieres que la superficie de la médula quede arriba
ax.invert_xaxis() 

# Ángulo de cámara inicial (Elevación y Azimuth)
ax.view_init(elev=20, azim=45)

ax.legend()
plt.show()
