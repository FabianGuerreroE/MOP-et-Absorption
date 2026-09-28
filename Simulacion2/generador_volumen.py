# -*- coding: utf-8 -*-
"""
Générateur de volume 3D à partir de masques anatomiques 2D réels.
Applique l'échelle physique pour redimensionner dynamiquement les voxels.
"""
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

def crear_volumen_anatomico(resolution, volz_mm):
    """
    Charge les images PNG, les redimensionne selon la résolution souhaitée
    et les extrude en un volume 3D pour MCX.
    
    :param resolution : Taille du voxel en mm (ex. 0,2 mm)
    :param volz_mm : Profondeur du modèle 3D en mm (ex. 20 mm)
    :return : vol (matrice 3D), nx, ny, nz, centre_x, centre_y, coupe_2d
    """
    # Échelle originale de vos images
    echelle_originale = 0.13596279069767442  # mm/pixel
    
    # Mappage des identifiants vers les noms exacts de vos fichiers
    fichiers = {
        1: 'Segmentos/Os_procesada.png',      # Os cortical / Vertébral
        2: 'Segmentos/Sponge_procesada.png',  # Os spongieux
        3: 'Segmentos/epidural.png',          # Espace épidural
        4: 'Segmentos/duremere.png',          # Dure-mère / Méninges
        5: 'Segmentos/LCR.png',               # LCR
        6: 'Segmentos/Matiereblanche.png',    # Matière blanche
        7: 'Segmentos/Matieregris.png'        # Matière grise
    }
    
    # 1. Lire l'image de base pour obtenir les dimensions originales
    if not os.path.exists(fichiers[1]):
        raise FileNotFoundError(f"Image introuvable : {fichiers[1]}. Assurez-vous que les images sont dans le même dossier que le script !")
        
    img_ref = Image.open(fichiers[1]).convert('L')
    orig_w, orig_h = img_ref.size  # w -> Axe X, h -> Axe Y
    print(orig_w, orig_h)
    
    # 2. Calculer le facteur de redimensionnement
    # Si l'échelle originale est de 0.008 mm/px et que nous voulons 0.2 mm/voxel, 
    # l'image doit être rétrécie.
    facteur_echelle = echelle_originale / resolution
    nx = int(orig_w * facteur_echelle)
    ny = int(orig_h * facteur_echelle)
    nz = int(volz_mm / resolution)
    
    # Créer le "canevas" 2D vide
    coupe_2d = np.zeros((nx, ny), dtype=np.uint8)
    
    # 3. Superposer les couches (de l'extérieur vers l'intérieur)
    for tissu_id in range(1, 8):
        chemin_img = fichiers[tissu_id]
        if os.path.exists(chemin_img):
            # Charger l'image et la convertir en niveaux de gris
            img = Image.open(chemin_img).convert('L')
            # Redimensionner en utilisant NEAREST pour ne pas flouter les bords (conserver 0 ou 255)
            img_resized = img.resize((nx, ny), Image.Resampling.NEAREST)
            
            # Convertir en matrice numpy. 
            # NOTE : Nous transposons (.T) pour que les colonnes soient X et les lignes soient Y (Format MCX)
            masque = np.array(img_resized).T
            
            # Là où le masque est blanc (valeur > 128), on assigne l'ID du tissu
            coupe_2d[masque > 128] = tissu_id
        else:
            print(f"Avertissement : {chemin_img} introuvable, cette couche sera ignorée.")
            
    # 4. Extruder en 3D (Répéter la coupe 2D le long de l'axe Z)
    # coupe_2d[:, :, np.newaxis] ajoute la 3ème dimension
    vol = np.repeat(coupe_2d[:, :, np.newaxis], nz, axis=2)
    
    centre_x = nx // 2
    centre_y = ny // 2
    
    print(f"Volume généré : {nx}x{ny}x{nz} voxels. Résolution : {resolution} mm/voxel.")
    return vol, nx, ny, nz, centre_x, centre_y, coupe_2d

def calcular_posiciones_ER(coupe_2d, centre_x, d_ER_voxels):
    """
    Parcourt la matrice pour trouver la surface anatomique exacte et 
    placer l'Émetteur et le Récepteur en appui sur l'os.
    """
    nx, ny = coupe_2d.shape
    
    Ex = int(centre_x - (d_ER_voxels / 2))
    Rx = int(centre_x + (d_ER_voxels / 2))
    
    # S'assurer de ne pas dépasser les bords
    Ex = max(0, min(Ex, nx - 1))
    Rx = max(0, min(Rx, nx - 1))
    
    # Parcourir de haut en bas (Y de 0 à ny) pour trouver le premier pixel de tissu (>0)
    # np.where renvoie les indices où la condition est remplie
    Ey_candidats = np.where(coupe_2d[Ex, :] > 0)[0]
    Ry_candidats = np.where(coupe_2d[Rx, :] > 0)[0]
    
    if len(Ey_candidats) > 0 and len(Ry_candidats) > 0:
        Ey = Ey_candidats[0]  # Le premier pixel touchant la surface
        Ry = Ry_candidats[0]
    else:
        # Solution de repli au cas où la distance serait trop grande et que nous sortirions du modèle
        print("Avertissement : Émetteur/Récepteur en dehors du modèle anatomique. Utilisation du centre approximatif.")
        Ey = Ry = ny // 4 
        
    return Ex, Ey, Rx, Ry

if __name__ == '__main__':
    plt.close('all')
    vol, nx, ny, nz, centre_x, centre_y, coupe_2d = crear_volumen_anatomico(0.01, 0.08)
    couleurs_tissus = {
        1: [0.5, 0.5, 0.5, 0.25], 2: [0.8, 0.7, 0.5, 0.35],
        3: [0.8, 0.7, 0.2, 0.45], 4: [0.7, 0.4, 0.7, 0.55],
        5: [0.4, 0.8, 1.0, 0.20], 6: [0.9, 0.9, 0.85, 0.75],
        7: [0.7, 0.1, 0.1, 1.0]
    }
    
    plt.figure()
    coupe_couleur = np.zeros([nx, ny, 3])
    
    for tissu_id, rgba in couleurs_tissus.items():
        coupe_couleur[vol[:,:,0] == tissu_id] = rgba[0:3]
        
    x, y, z = coupe_couleur.shape
    image = np.zeros([y, x, z])
    image[:,:,0] = coupe_couleur[:,:,0].T
    image[:,:,1] = coupe_couleur[:,:,1].T
    image[:,:,2] = coupe_couleur[:,:,2].T
    
    plt.imshow(image)
    
    legend_elements = [
        mpatches.Patch(facecolor=couleurs_tissus[1], label='Os'),
        mpatches.Patch(facecolor=couleurs_tissus[2], label='Os spongieux'),
        mpatches.Patch(facecolor=couleurs_tissus[3], label='Épidural'),
        mpatches.Patch(facecolor=couleurs_tissus[4], label='Dure-mère'),
        mpatches.Patch(facecolor=couleurs_tissus[5], label='LCR'),
        mpatches.Patch(facecolor=couleurs_tissus[6], label='Matière Blanche'),
        mpatches.Patch(facecolor=couleurs_tissus[7], label='Matière Grise'),
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=8)
    plt.show()