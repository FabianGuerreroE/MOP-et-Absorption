# -*- coding: utf-8 -*-
"""
Created on Tue Jun 23 13:10:17 2026

Simulation pour SpO2 entre 70 et 100 %, avec 5 longueurs d'onde et seulement une
distance

@author: Fabian
"""
import numpy as np
import pmcx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PropietesOptiques import propietes_Optiques,print_Props
import os # Importado para verificar si el archivo existe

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
    cfg['savedetflag'] = 'dpw'
    cfg['issaveref'] = 0
    cfg['unitinmm'] = resolution


    #------------------------------------------------------------------------

    res = pmcx.run(cfg)
    distances = None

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
                intensite_totale = np.sum(poids_photons)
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
        
    else:
        print("Les informations du capteur ne sont pas sauvegardés. Verifiez cfg['savedetflag'].")
        
    #flux = res['flux']
    return MOP,intensite_totale

plt.close('all')

resolution = 0.2 #1mm
volx, voly, volz = 32,32,20 #44 mm par coté
distance_ER = int(input("Quel est la distance entre Émetteur et Récepteur en mm ? : ")) #Distance entre Emeteur et Recepteur en mm.
if distance_ER>32:
    print("L'émetteur et le récepteur ne touchent pas la surface, on considerara la distance\ncomme 32 mm")
    distance_ER = 32
Longueur = np.array([1,2,3,4,5])#int(input("Quelle est la longueur d'onde ?\n1. 670 nm\n2. 770 nm\n3. 810 nm\n4. 850 nm\n5. 950 nm\n >"))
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

# colores_tejidos = {
#     1: [0.5, 0.5, 0.5, 0.25], 2: [0.8, 0.7, 0.5, 0.35],
#     3: [0.2, 0.5, 0.7, 0.45], 4: [0.7, 0.4, 0.7, 0.55],
#     5: [0.4, 0.8, 1.0, 0.20], 6: [0.9, 0.9, 0.85, 0.75],
#     7: [0.7, 0.1, 0.1, 1.0]
# }
# plt.figure()
# corte_color = np.zeros([nx,ny,3])
# for tejido_id, rgba in colores_tejidos.items():
#     corte_color[vol[:,:,Ez] == tejido_id] = rgba[0:3]
# plt.imshow(corte_color)
# plt.plot(Ey,Ex,
#          'w^', ms=10, label='Emeteur (Tx)', zorder=5)
# plt.plot(Ry, Rx,
#          'ws', ms=10, label='Recepteur (Rx)', zorder=5)
# legend_elements = [
#     mpatches.Patch(facecolor=colores_tejidos[1], label='Os'),
#     mpatches.Patch(facecolor=colores_tejidos[2], label='Epidural'),
#     mpatches.Patch(facecolor=colores_tejidos[3], label='Dure-Mère'),
#     mpatches.Patch(facecolor=colores_tejidos[4], label='Meninges'),
#     mpatches.Patch(facecolor=colores_tejidos[5], label='LCR'),
#     mpatches.Patch(facecolor=colores_tejidos[6], label='Matière Blanche'),
#     mpatches.Patch(facecolor=colores_tejidos[7], label='Matière Gris'),
# ]
# plt.legend(handles=legend_elements, loc='upper right', fontsize=8)
SPO2 = np.arange(0.7,1.01,0.05)
archivo_resultados = 'resultados_simulacion_'+str(distance_ER)+'mm.npz'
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

else:
    MOPath = np.zeros([len(SPO2),len(Longueur),2])
    intensite = np.zeros([len(SPO2),len(Longueur),2])
    #Lanalitique = np.zeros([len(SPO2),len(Longueur),2])
    compter = 0
    for L in Longueur:
        for S in range(len(SPO2)):
            for p in range(2):
                if p == 0:
                    phase = 'S'
                else:
                    phase='D'
                Ct = 145 #g/L
                
                Coefficients = propietes_Optiques(phase,SPO2[S], Ct, L)
                #print_Props(Coefficients,sO2,L)
                propmoyenne = np.mean(Coefficients,axis=0)
                #Lanalitique[S,L-1,p] = distance_ER**2*3/2*(1-propmoyenne[2])*propmoyenne[1]/(distance_ER*np.sqrt(3*propmoyenne[0]+(1-propmoyenne[2])*propmoyenne[1])+1)
                Emi1 = [Rx,Ry,Rz]
                Recep1 = [Ex,Ey,Ez,tailleRx]
                MOPath[S,L-1,p],intensite[S,L-1,p] = Simulation(resolution,vol,Emi1,Recep1,Coefficients,centre_x,centre_y)
                compter = compter+1
                print(f'############   SIMULATION  : {compter} ##############')
    print("\nGuardando resultados en disco...")
    np.savez(archivo_resultados, MOPath=MOPath, intensite=intensite, SPO2=SPO2, Longueur=Longueur)
    print(f"¡Resultados guardados exitosamente en '{archivo_resultados}'!\n")
