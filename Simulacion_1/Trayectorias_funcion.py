# -*- coding: utf-8 -*-
"""
Created on Mon Jun  8 11:14:49 2026

@author: Fabian
"""

import numpy as np
import pmcx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LogNorm
from mpl_toolkits.mplot3d import Axes3D

def Simulation(resolution,vol,Emeteur,Recepteur,Propietes,cx,cy):
    # Configuration du simulateur
    cfg = {}
    cfg['vol'] = vol
    cfg['tstart'] = 0.0 # Temp de commencement
    cfg['tend'] = 5e-9  # Temp de finalisation (nanosecondes)
    cfg['tstep'] = 1e-10 # time step

    cfg['prop'] = Propietes
    
    magnitude_Emision = np.sqrt((cx-Emeteur[0])**2+(cy-Emeteur[1])**2)
    
    # 1. Declaramos que la fuente es gaussiana (tiene tamaño y divergencia)
    cfg['srctype'] = 'gaussian'
    
    # 2. Tamaño físico del chip emisor (Die Size)
    # El tamaño del chip interno de Marktech es de aprox 0.35 mm x 0.35 mm
    radio_chip_mm = 0.35 / 2
    sigma_espacial_voxels = radio_chip_mm / resolution
    cfg['srcparam1'] = [sigma_espacial_voxels, 0.0, 0.0, 0.0]  
    
    # 3. Apertura angular del LED (Variación angular de ±60° pasada a radianes)
    angulo_semi_intensidad_rad = 60.0 * (np.pi / 180.0) # ~1.0472 rad
    cfg['srcparam2'] = [angulo_semi_intensidad_rad, 0.0, 0.0, 0.0]

    #---------------------------------------------------------------------------
    # Position de la source NIRS (x, y, z)

    cfg['srcpos'] = Emeteur
    cfg['srcdir'] = [(cx-Emeteur[0])/magnitude_Emision, (cy-Emeteur[1])/magnitude_Emision, 0.0] # Visant le centre
    cfg['nphoton'] = 1e6 #Nombre de photons utilisés

    # Position du recepteur
    # [x, y, z, rayon_du_recepteur]
    cfg['detpos'] = [Recepteur]
    cfg['savedetflag'] = 'dp'
    cfg['issaveref'] = 0
    cfg['unitinmm'] = resolution


    #------------------------------------------------------------------------

    res = pmcx.run(cfg)
    distances = None

    if 'detp' in res:
        photons_detectes = res['detp']

        if isinstance(photons_detectes, np.ndarray):
            medianum = len(cfg['prop']) - 1
            photons_detectes = pmcx.detphoton(
                photons_detectes,
                medianum,
                cfg['savedetflag'],
                cfg.get('issaveref', 0),
            )

        distances = photons_detectes['ppath']

        # Addition des distances parcourues en chaque couche par photon (OP_j)
        chemin_total_par_photon = np.sum(distances, axis=1)

        # MOP = moyenne des chemins parcourus par chaque photon
        MOP = np.mean(chemin_total_par_photon)*resolution

        print(f"Le MOP calculé par MCX est: {MOP} milimetres")
        
    else:
        print("Les informations du capteur ne sont pas sauvegardés. Verifiez cfg['savedetflag'].")
        
    flux = res['flux']
    return flux, distances

plt.close('all')

resolution = 0.2 #1mm
volx, voly, volz = 32,32,20 #44 mm par coté
distance_ER = int(input("Quel est la distance entre Émetteur et Récepteur en mm ? : ")) #Distance entre Emeteur et Recepteur en mm.
if distance_ER>32:
    print("L'émetteur et le récepteur ne touchent pas la surface, on considerara la distance\ncomme 32 mm")
    distance_ER = 32
Longueur = int(input("Quelle est la longueur d'onde ?\n 1. 770 nm\n 2. 810 nm\n 3. 850 nm "))
d_ER = distance_ER/resolution
tailleRx = 5/resolution #5mm de rayon pour le recepteur
nx, ny, nz = int(volx/resolution),int(voly/resolution),int(volz/resolution)
vol = np.zeros((nx, ny, nz), dtype=np.uint8)

# Systeme coordoné au centre
centre_x, centre_y = nx // 2,ny // 2
Y, X = np.ogrid[:ny, :nx]
distance_carre = (X - centre_x)**2 + (Y - centre_y)**2

#==========================================
#CREATION DES CILINDRES

# Couche 1: os
rayon_os = 16 #16 mm
vol[distance_carre <= (int(rayon_os/resolution))**2] = 1 
Ey, Ex = centre_x-int(d_ER/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_ER/2)**2))
Ry, Rx = centre_x+int(d_ER/2),centre_y-int(np.sqrt((rayon_os/resolution)**2-(d_ER/2)**2))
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

# ==========================================================================
#MONTRER MODELE MÖELLE

colores_tejidos = {
    1: [0.5, 0.5, 0.5, 0.25], 2: [0.8, 0.7, 0.5, 0.35],
    3: [0.2, 0.5, 0.7, 0.45], 4: [0.7, 0.4, 0.7, 0.55],
    5: [0.4, 0.8, 1.0, 0.20], 6: [0.9, 0.9, 0.85, 0.75],
    7: [0.7, 0.1, 0.1, 1.0]
}
plt.figure()
corte_color = np.zeros([nx,ny,3])
for tejido_id, rgba in colores_tejidos.items():
    corte_color[vol[:,:,Ez] == tejido_id] = rgba[0:3]
plt.imshow(corte_color)
plt.plot(Ey,Ex,
         'w^', ms=10, label='Emeteur (Tx)', zorder=5)
plt.plot(Ry, Rx,
         'ws', ms=10, label='Recepteur (Rx)', zorder=5)
legend_elements = [
    mpatches.Patch(facecolor=colores_tejidos[1], label='Os'),
    mpatches.Patch(facecolor=colores_tejidos[2], label='Epidural'),
    mpatches.Patch(facecolor=colores_tejidos[3], label='Dure-Mère'),
    mpatches.Patch(facecolor=colores_tejidos[4], label='Meninges'),
    mpatches.Patch(facecolor=colores_tejidos[5], label='LCR'),
    mpatches.Patch(facecolor=colores_tejidos[6], label='Matière Blanche'),
    mpatches.Patch(facecolor=colores_tejidos[7], label='Matière Gris'),
]
plt.legend(handles=legend_elements, loc='upper right', fontsize=8)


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

E810 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.010, 13.3, 0.90, 1.55], # ID 1: Os Vertebre
    [0.001, 9.1, 0.90, 1.44], # ID 2: épidural
    [0.012, 17.0, 0.88, 1.47], # ID 3: dure-mére
    [0.014, 17.5, 0.88, 1.46],  # ID 4: méninges : aracnoides et piamère
    [0.003, 0.01, 0.89, 1.335], # ID 5: LCR
    [0.092, 38.0, 0.87, 1.38], # ID 6: Matière blanche
    [0.028, 7.3, 0.89, 1.37]   # ID 7: Matière gris
]

E850 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.010, 11.9, 0.90, 1.55], # ID 1: Os Vertebre
    [0.001, 8.3, 0.90, 1.44], # ID 2: épidural
    [0.014, 15.5, 0.88, 1.47], # ID 3: dure-mére
    [0.016, 16.0, 0.88, 1.46],  # ID 4: méninges : aracnoides et piamère
    [0.042, 0.01, 0.89, 1.335], # ID 5: LCR
    [0.100, 35.0, 0.87, 1.38], # ID 6: Matière blanche
    [0.033, 7.0, 0.90, 1.37]   # ID 7: Matière gris
]

if Longueur == 1:
    Coefficients = E770
elif Longueur == 2:
    Coefficients = E810
else:
    Coefficients = E850
# Emi1 = [Rx,Ry,Rz]
# Recep1 = [Ex,Ey,Ez,tailleRx]
# flujo_4d,trayectorias_parciales1 = Simulation(resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)

Emi2 = [Ex,Ey,Ez]
Recep2 = [Rx,Ry,Rz,tailleRx]
flujo_4d,trayectorias_parciales2 = Simulation(resolution,vol,Emi2,Recep2,Coefficients,centre_x,centre_y)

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

#----------------------------------------------------------------------
flujo_4d_banane = np.zeros([nx,ny,nz,50])
for i in range(50):
    for j in range(50):
        flujo_4d_banane[:,:,:,i] = flujo_4d_banane[:,:,:,i]+flujo_4d[:,:,:,i]*flujo_4d2[:,:,:,j]

flujo_3d_banane = np.sum(flujo_4d_banane,axis = 3)
flujo_3d_banane = flujo_3d_banane/np.max(flujo_3d_banane)*Total
flujo_3d_banane = flujo_3d_banane*(flujo_3d_banane>=1)
flujo_log_banane = np.log10(flujo_3d_banane + 1e-9)


# Queremos ver un corte longitudinal de la médula
# Como pusimos el emisor y receptor en Z=20, cortamos el cilindro por esa mitad
corte_dispersion_banane = flujo_log_banane[:, :, Ez]

# ==========================================
# PLOTEAR EL RESULTADO
# ==========================================
plt.figure(figsize=(10, 6))

# Al hacer .T, matplotlib ahora recibirá una matriz 2D perfecta.
img = plt.imshow(corte_dispersion_banane,cmap = 'rainbow',interpolation='bilinear')
plt.colorbar(img, label='Log10(Densité des photons)')
contorno = vol[:, :, Ez]
plt.contour(np.linspace(0, nx, nx), np.linspace(0, ny , ny),
            contorno, levels=[0.5, 1.5, 2.5,3.5,4.5,5.5,6.5], colors='black', linewidths=0.8, alpha=0.6)

plt.plot(Ey, Ex, 'g*', markersize=15, label='Emisor NIRS') 
plt.plot(Ry, Rx, 'b*', markersize=15, label='Detector NIRS')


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

plt.figure(figsize=(10, 6))
img = plt.imshow(flujo_3d_banane[:,:,Ez],cmap = 'rainbow', interpolation='bilinear')
plt.colorbar(img, label='Densité des photons')
contorno = vol[:, :,Ez]
plt.contour(np.linspace(0, nx, nx), np.linspace(0, ny , ny),
            contorno, levels=[0.5, 1.5, 2.5,3.5,4.5,5.5,6.5], colors='black', linewidths=0.8, alpha=0.6)

# ¡DIBUJAMOS LA TRAYECTORIA MEDIA!
# La graficamos en color cian ('c') o verde ('g') para que resalte
plt.plot(rango_y, trayectoria_media_x, 'c--', linewidth=2.5, label='Trayectoria Media (Centroide)')

plt.title('Trajet optique avec chemin moyen calculé')
# Graficamos las estrellas
plt.plot(Ey, Ex, 'g*', markersize=15, label='Emisor NIRS') 
plt.plot(Ry, Rx, 'b*', markersize=15, label='Detector NIRS')
