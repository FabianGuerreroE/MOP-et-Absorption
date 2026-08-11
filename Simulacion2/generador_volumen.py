# -*- coding: utf-8 -*-
"""
Generador de volumen 3D a partir de máscaras anatómicas 2D reales.
Aplica la escala física para redimensionar dinámicamente los vóxeles.
"""
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import matplotlib.patches as mpatches

def crear_volumen_anatomico(resolucion, volz_mm):
    """
    Carga las imágenes PNG, las redimensiona según la resolución deseada
    y las extruye en un volumen 3D para MCX.
    
    :param resolucion: Tamaño del voxel en mm (ej. 0.2 mm)
    :param volz_mm: Profundidad del modelo 3D en mm (ej. 20 mm)
    :return: vol (matriz 3D), nx, ny, nz, centro_x, centro_y, corte_2d
    """
    # Escala original de tus imágenes
    escala_original = 0.13596279069767442  # mm/pixel
    
    # Mapeo de IDs a los nombres exactos de tus archivos
    archivos = {
        1: 'Segmentos/Os_procesada.png',      # Os cortical / Vertebral
        2: 'Segmentos/Sponge_procesada.png',  # Os spongieux
        3: 'Segmentos/epidural.png',          # Espacio epidural
        4: 'Segmentos/duremere.png',          # Dure-mère / Meninges
        5: 'Segmentos/LCR.png',               # LCR
        6: 'Segmentos/Matiereblanche.png',    # Matière blanche
        7: 'Segmentos/Matieregris.png'        # Matière grise
    }
    
    # 1. Leer la imagen base para obtener las dimensiones originales
    if not os.path.exists(archivos[1]):
        raise FileNotFoundError(f"No se encuentra la imagen: {archivos[1]}. ¡Asegúrate de que las imágenes estén en la misma carpeta que el script!")
        
    img_ref = Image.open(archivos[1]).convert('L')
    orig_w, orig_h = img_ref.size  # w -> Eje X, h -> Eje Y
    print(orig_w,orig_h)
    # 2. Calcular el factor de redimensionamiento
    # Si la escala original es 0.008 mm/px y queremos 0.2 mm/voxel, 
    # la imagen debe encogerse.
    factor_escala = escala_original / resolucion
    nx = int(orig_w * factor_escala)
    ny = int(orig_h * factor_escala)
    nz = int(volz_mm / resolucion)
    
    # Crear el "lienzo" 2D vacío
    corte_2d = np.zeros((nx, ny), dtype=np.uint8)
    
    # 3. Superponer las capas (del exterior al interior)
    for tejido_id in range(1, 8):
        ruta_img = archivos[tejido_id]
        if os.path.exists(ruta_img):
            # Cargar imagen y convertir a escala de grises
            img = Image.open(ruta_img).convert('L')
            # Redimensionar usando NEAREST para no difuminar los bordes (mantener 0 o 255)
            img_resized = img.resize((nx, ny), Image.Resampling.NEAREST)
            
            # Convertir a matriz numpy. 
            # NOTA: Transponemos (.T) para que las columnas sean X y las filas sean Y (Formato MCX)
            mask = np.array(img_resized).T
            
            # Donde la máscara sea blanca (valor > 128), asignamos el ID del tejido
            corte_2d[mask > 128] = tejido_id
        else:
            print(f"Advertencia: No se encontró {ruta_img}, se omitirá esta capa.")
            
    # 4. Extruir a 3D (Repetir el corte 2D a lo largo del eje Z)
    # corte_2d[:, :, np.newaxis] añade la 3ra dimensión
    vol = np.repeat(corte_2d[:, :, np.newaxis], nz, axis=2)
    
    centro_x = nx // 2
    centro_y = ny // 2
    
    print(f"Volumen generado: {nx}x{ny}x{nz} voxels. Resolución: {resolucion} mm/voxel.")
    return vol, nx, ny, nz, centro_x, centro_y, corte_2d

def calcular_posiciones_ER(corte_2d, centro_x, d_ER_voxels):
    """
    Escanea la matriz para encontrar la superficie anatómica exacta y 
    colocar el Emisor y Receptor apoyados sobre el hueso.
    """
    nx, ny = corte_2d.shape
    
    Ex = int(centro_x - (d_ER_voxels / 2))
    Rx = int(centro_x + (d_ER_voxels / 2))
    
    # Asegurarnos de no salirnos de los bordes
    Ex = max(0, min(Ex, nx - 1))
    Rx = max(0, min(Rx, nx - 1))
    
    # Escanear de arriba hacia abajo (Y de 0 a ny) para encontrar el primer pixel de tejido (>0)
    # np.where devuelve los índices donde se cumple la condición
    Ey_candidates = np.where(corte_2d[Ex, :] > 0)[0]
    Ry_candidates = np.where(corte_2d[Rx, :] > 0)[0]
    
    if len(Ey_candidates) > 0 and len(Ry_candidates) > 0:
        Ey = Ey_candidates[0]  # El primer pixel tocando la superficie
        Ry = Ry_candidates[0]
    else:
        # Fallback por si la distancia es muy grande y caemos fuera del modelo
        print("Advertencia: Emetteur/Récepteur fuera del modelo anatómico. Usando centro aproximado.")
        Ey = Ry = ny // 4 
        
    return Ex, Ey, Rx, Ry

if __name__ == '__main__':
    vol,nx, ny, nz, centro_x, centro_y, corte_2d = crear_volumen_anatomico(0.01,0.08)
    colores_tejidos = {
        1: [0.5, 0.5, 0.5, 0.25], 2: [0.8, 0.7, 0.5, 0.35],
        3: [0.2, 0.5, 0.7, 0.45], 4: [0.7, 0.4, 0.7, 0.55],
        5: [0.4, 0.8, 1.0, 0.20], 6: [0.9, 0.9, 0.85, 0.75],
        7: [0.7, 0.1, 0.1, 1.0]
    }
    plt.figure()
    corte_color = np.zeros([nx,ny,3])
    for tejido_id, rgba in colores_tejidos.items():
        corte_color[vol[:,:,0] == tejido_id] = rgba[0:3]
    x,y,z = corte_color.shape
    imagen = np.zeros([y,x,z])
    imagen[:,:,0] = corte_color[:,:,0].T
    imagen[:,:,1] = corte_color[:,:,1].T
    imagen[:,:,2] = corte_color[:,:,2].T
    plt.imshow(imagen)
    legend_elements = [
        mpatches.Patch(facecolor=colores_tejidos[1], label='Os'),
        mpatches.Patch(facecolor=colores_tejidos[2], label='Os-spongieux'),
        mpatches.Patch(facecolor=colores_tejidos[3], label='Épidural'),
        mpatches.Patch(facecolor=colores_tejidos[4], label='Dure-mêre'),
        mpatches.Patch(facecolor=colores_tejidos[5], label='LCR'),
        mpatches.Patch(facecolor=colores_tejidos[6], label='Matière Blanche'),
        mpatches.Patch(facecolor=colores_tejidos[7], label='Matière Gris'),
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=8)