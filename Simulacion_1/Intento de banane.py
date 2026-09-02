# -*- coding: utf-8 -*-
"""
Created on Thu Jun  4 17:07:16 2026
@author: Fabian
"""

import numpy as np
import pmcx
import matplotlib.pyplot as plt

plt.close('all')

# 1. Definir el tamaño del "mundo" (Ej. 60x60x60 vóxeles)
# Si cada vóxel representa 0.2 mm, esto es un cubo de 1.2 cm por lado.
# Mantenemos esto pequeño para cuidar la RAM de tu tarjeta gráfica.
nx, ny, nz = 40, 40, 40
vol = np.zeros((nx, ny, nz), dtype=np.uint8)

# 2. Crear un sistema de coordenadas desde el centro
centro_x, centro_y = nx // 2, ny // 2
Y, X = np.ogrid[:ny, :nx]
distancia_al_cuadrado = (X - centro_x)**2 + (Y - centro_y)**2

# 3. "Tallar" los cilindros de afuera hacia adentro
# Nota: Sobrescribimos el interior en cada paso para hacer capas concéntricas

# Capa 1: Duramadre (Radio más grande, ej. 20 vóxeles)
vol[distancia_al_cuadrado <= 20**2] = 1 

# Capa 2: LCR (Radio de 17 vóxeles)
vol[distancia_al_cuadrado <= 17**2] = 2 

# Capa 3: Sustancia Blanca (Radio de 12 vóxeles)
vol[distancia_al_cuadrado <= 12**2] = 3 

# Capa 4: Sustancia Gris (El núcleo, radio de 6 vóxeles)
vol[distancia_al_cuadrado <= 6**2] = 4



#--------------------------------------------------------------------------

# Configuración del simulador
cfg = {}
cfg['vol'] = vol
cfg['tstart'] = 0.0 # Tiempo de inicio
cfg['tend'] = 4e-9  # Tiempo de fin de simulación (5 nanosegundos)
cfg['tstep'] = 1e-10

# Propiedades ópticas [mu_a, mu_s, g, n] para una longitud de onda específica
# ¡Ojo! Estos son valores de ejemplo, deberás buscar los reales en tu etapa bibliográfica.
cfg['prop'] = [
    [0.0, 0.0, 1.0, 1.0],      # ID 0: Aire/Fondo (Sin absorción ni dispersión)
    [0.1, 15.0, 0.9, 1.4],     # ID 1: Duramadre (Alta dispersión)
    [0.01, 0.1, 0.9, 1.33],    # ID 2: LCR (Casi transparente como el agua)
    [0.05, 20.0, 0.85, 1.4],   # ID 3: Sustancia Blanca (Mielina = mucha dispersión)
    [0.2, 10.0, 0.9, 1.4]      # ID 4: Sustancia Gris (Más sangre = más absorción)
]

#---------------------------------------------------------------------------

# Posición de la fuente NIRS (x, y, z)
# La ponemos en el centro (30), un poco corrida (20) y en la superficie (0)
cfg['srcpos'] = [1, 15.0, 20.0] 
#cfg['srcpos'] = [20.0-np.sqrt(375.0), 15.0, 20.0] 
cfg['srcdir'] = [np.sqrt(375.0)/20, 5/20, 0.0] # Apuntando directo hacia abajo (eje Z positivo)
cfg['nphoton'] = 1e7            # Lanzar 10000 fotones para prueba rápida

# Posición del fotodetector (A una distancia 'd' de la fuente)
# detectorpos tiene el formato: [x, y, z, radio_del_detector]
cfg['detpos'] = [[1, 25.0, 20.0, 2.0]]
#cfg['detpos'] = [[20.0-np.sqrt(375.0), 25.0, 20.0, 2.0]]
cfg['savedetflag'] = 'dp'
cfg['issaveref'] = 0

#------------------------------------------------------------------------

# Ejecutar en la GPU (Quadro T1000)
res = pmcx.run(cfg)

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
    MOP = np.mean(camino_total_por_foton)*0.1

    print(f"El MOP calculado por MCX es: {MOP} milímetros")
else:
    print("No se guardaron datos de detector. Revisa cfg['savedetflag'].")

#-------------------------------------------------------------------------------------------

# Extraemos la matriz de dispersión de luz (Flujo)
# Esta matriz tiene exactamente el mismo tamaño que tu mundo (60x60x60)
flujo_4d = res['flux']

# 2. SUMAMOS todos los tiempos (eje 3) para obtener la dispersión total acumulada (3D real)

flujo_3d = np.sum(flujo_4d, axis=3)

# 3. Aplicamos la escala logarítmica para poder visualizar el decaimiento de la luz
flujo_log = np.log10(flujo_3d + 1e-9)

# Queremos ver un corte longitudinal de la médula
# Como pusimos el emisor y receptor en Z=20, cortamos el cilindro por esa mitad
corte_dispersion = flujo_log[:, :, 20]

# ==========================================
# PLOTEAR EL RESULTADO
# ==========================================
plt.figure(figsize=(10, 6))

# Al hacer .T, matplotlib ahora recibirá una matriz 2D perfecta.
img = plt.imshow(corte_dispersion.T, cmap='inferno', interpolation='bilinear')

plt.colorbar(img, label='Log10(Densidad de Fotones)')
plt.title('Mapa de Dispersión: Migración de Fotones en la Médula Espinal')
plt.xlabel('Eje X (Profundidad anatómica)')
plt.ylabel('Eje Z (Separación Emisor-Detector)')

# Opcional: Marcar dónde están tus optodos
plt.plot(20.0-np.sqrt(375.0), 15.0, 'r*', markersize=12, label='Emisor NIRS') 
plt.plot(20.0-np.sqrt(375.0), 25.0, 'b*', markersize=12, label='Detector NIRS')

plt.legend(loc='upper right')
plt.show()



#-----------------------------------------------------



# 1. Definir el tamaño del "mundo" (Ej. 60x60x60 vóxeles)
# Si cada vóxel representa 0.2 mm, esto es un cubo de 1.2 cm por lado.
# Mantenemos esto pequeño para cuidar la RAM de tu tarjeta gráfica.
nx, ny, nz = 40, 40, 40
vol = np.zeros((nx, ny, nz), dtype=np.uint8)

# 2. Crear un sistema de coordenadas desde el centro
centro_x, centro_y = nx // 2, ny // 2
Y, X = np.ogrid[:ny, :nx]
distancia_al_cuadrado = (X - centro_x)**2 + (Y - centro_y)**2

# 3. "Tallar" los cilindros de afuera hacia adentro
# Nota: Sobrescribimos el interior en cada paso para hacer capas concéntricas

# Capa 1: Duramadre (Radio más grande, ej. 20 vóxeles)
vol[distancia_al_cuadrado <= 20**2] = 1 

# Capa 2: LCR (Radio de 17 vóxeles)
vol[distancia_al_cuadrado <= 17**2] = 2 

# Capa 3: Sustancia Blanca (Radio de 12 vóxeles)
vol[distancia_al_cuadrado <= 12**2] = 3 

# Capa 4: Sustancia Gris (El núcleo, radio de 6 vóxeles)
vol[distancia_al_cuadrado <= 6**2] = 4



#--------------------------------------------------------------------------

# Configuración del simulador
cfg = {}
cfg['vol'] = vol
cfg['tstart'] = 0.0 # Tiempo de inicio
cfg['tend'] = 4e-9  # Tiempo de fin de simulación (5 nanosegundos)
cfg['tstep'] = 1e-10

# Propiedades ópticas [mu_a, mu_s, g, n] para una longitud de onda específica
# ¡Ojo! Estos son valores de ejemplo, deberás buscar los reales en tu etapa bibliográfica.
cfg['prop'] = [
    [0.0, 0.0, 1.0, 1.0],      # ID 0: Aire/Fondo (Sin absorción ni dispersión)
    [0.1, 15.0, 0.9, 1.4],     # ID 1: Duramadre (Alta dispersión)
    [0.01, 0.1, 0.9, 1.33],    # ID 2: LCR (Casi transparente como el agua)
    [0.05, 20.0, 0.85, 1.4],   # ID 3: Sustancia Blanca (Mielina = mucha dispersión)
    [0.2, 10.0, 0.9, 1.4]      # ID 4: Sustancia Gris (Más sangre = más absorción)
]

#---------------------------------------------------------------------------

# Posición de la fuente NIRS (x, y, z)
# La ponemos en el centro (30), un poco corrida (20) y en la superficie (0)
cfg['srcpos'] = [1, 25.0, 20.0]
#cfg['srcpos'] = [20.0-np.sqrt(375.0), 15.0, 20.0] 
cfg['srcdir'] = [np.sqrt(375.0)/20, -5/20, 0.0] # Apuntando directo hacia abajo (eje Z positivo)
cfg['nphoton'] = 1e7            # Lanzar 10000 fotones para prueba rápida

# Posición del fotodetector (A una distancia 'd' de la fuente)
# detectorpos tiene el formato: [x, y, z, radio_del_detector]
cfg['detpos'] = [[1, 15.0, 20.0, 2.0]]
#cfg['detpos'] = [[20.0-np.sqrt(375.0), 25.0, 20.0, 2.0]]
cfg['savedetflag'] = 'dp'
cfg['issaveref'] = 0
cfg['unitinmm'] = 0.1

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
    MOP2 = np.mean(camino_total_por_foton2)#*0.1

    print(f"El MOP calculado por MCX es: {MOP2} milímetros")
else:
    print("No se guardaron datos de detector. Revisa cfg['savedetflag'].")

#-------------------------------------------------------------------------------------------

# Extraemos la matriz de dispersión de luz (Flujo)
# Esta matriz tiene exactamente el mismo tamaño que tu mundo (60x60x60)
flujo_4d2 = res2['flux']

# 2. SUMAMOS todos los tiempos (eje 3) para obtener la dispersión total acumulada (3D real)
flujo_3d2 = np.sum(flujo_4d2, axis=3)

# 3. Aplicamos la escala logarítmica para poder visualizar el decaimiento de la luz
flujo_log2 = np.log10(flujo_3d2 + 1e-9)


# Queremos ver un corte longitudinal de la médula
# Como pusimos el emisor y receptor en Z=20, cortamos el cilindro por esa mitad
corte_dispersion2 = flujo_log2[:, :, 20]

# ==========================================
# PLOTEAR EL RESULTADO
# ==========================================
plt.figure(figsize=(10, 6))

# Al hacer .T, matplotlib ahora recibirá una matriz 2D perfecta.
img = plt.imshow(corte_dispersion2.T, cmap='inferno', interpolation='bilinear')

plt.colorbar(img, label='Log10(Densidad de Fotones)')
plt.title('Mapa de Dispersión: Migración de Fotones en la Médula Espinal')
plt.xlabel('Eje X (Profundidad anatómica)')
plt.ylabel('Eje Z (Separación Emisor-Detector)')

# Opcional: Marcar dónde están tus optodos
plt.plot(20.0-np.sqrt(375.0), 15.0, 'r*', markersize=12, label='Emisor NIRS') 
plt.plot(20.0-np.sqrt(375.0), 25.0, 'b*', markersize=12, label='Detector NIRS')

plt.legend(loc='upper right')
plt.show()

#----------------------------------------------------------------------
flujo_4d_banane = np.zeros([40,40,40,40])
for i in range(40):
    for j in range(40):
        flujo_4d_banane[:,:,:,i] = flujo_4d_banane[:,:,:,i]+flujo_4d[:,:,:,i]*flujo_4d2[:,:,:,j]

flujo_3d_banane = np.sum(flujo_4d_banane,axis = 3)

flujo_log_banane = np.log10(flujo_3d_banane + 1e-9)


# Queremos ver un corte longitudinal de la médula
# Como pusimos el emisor y receptor en Z=20, cortamos el cilindro por esa mitad
corte_dispersion_banane = flujo_log_banane[:, :, 20]

# ==========================================
# PLOTEAR EL RESULTADO
# ==========================================
plt.figure(figsize=(10, 6))
img = plt.imshow(flujo_3d_banane[:,:,20].T,cmap = 'rainbow', interpolation='bilinear')
plt.colorbar(img, label='Densidad de Fotones')

plt.figure(figsize=(10, 6))

# Al hacer .T, matplotlib ahora recibirá una matriz 2D perfecta.
img = plt.imshow(corte_dispersion_banane.T,cmap = 'rainbow',interpolation='bilinear')
plt.colorbar(img, label='Log10(Densidad de Fotones)')

# figsize=(ancho, alto) ajusta el tamaño total de la ventana en pulgadas
fig, axes = plt.subplots(nrows=5, ncols=8)#, figsize=(15, 6))

# 3. Aplanar la matriz de ejes
# 'axes' es originalmente una matriz 2x5. flatten() la convierte en una 
# lista unidimensional de 10 elementos, lo que facilita iterar sobre ella.
axes = axes.flatten()

# 4. Iterar y plotear
for i, ax in enumerate(axes):
    # ax.imshow() es la función encargada de renderizar la imagen
    ax.imshow(np.log10(flujo_4d_banane[:,:,20,i]+1e-9).T, cmap = 'rainbow') # Cambia el cmap según el estilo que necesites
    
    # Agregar un título individual (opcional)
    ax.set_title(f'Imagen {i+1}')
    
    # Ocultar las marcas de los ejes (números de píxeles) para un diseño más limpio
    ax.axis('off')

# 5. Ajustar el espaciado
# Esto evita que los títulos o los bordes de las imágenes se superpongan
plt.tight_layout()

# 6. Mostrar el resultado final
plt.show()

flujo_tiempo = np.zeros([40,40])
for i in range(40):
    fotones_totales = np.sum(flujo_4d_banane[:,:,20,i])
    cx = 0
    cy = 0
    for j in range(40):
        for k in range(40):
            cx = cx + j*flujo_4d_banane[j,k,20,i]
            cy = cy + k*flujo_4d_banane[j,k,20,i]
    cx_int = int(cx/fotones_totales)
    cy_int = int(cy/fotones_totales)
    flujo_tiempo[cx_int,cy_int] = 1

plt.figure()
plt.imshow(flujo_tiempo.T)