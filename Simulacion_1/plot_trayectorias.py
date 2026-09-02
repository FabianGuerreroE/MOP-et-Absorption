import numpy as np
import matplotlib.pyplot as plt
import os
import sys

FNAME = 'trayectorias_detectadas.npz'

if not os.path.exists(FNAME):
    print(f'No se encontró {FNAME}. Ejecuta la simulación primero (guardará ese archivo).')
    sys.exit(1)

data = np.load(FNAME, allow_pickle=True)
ppath = data.get('ppath', None)

if ppath is None:
    print('El archivo no contiene la clave "ppath".')
    sys.exit(1)

print('ppath tipo:', type(ppath), 'shape:', getattr(ppath, 'shape', None), 'dtype:', ppath.dtype)

# Recolectar coordenadas (esperamos arrays NxMx3 o listas de arrays)
coords_list = []

if ppath.dtype == object:
    for item in ppath:
        arr = np.asarray(item)
        if arr.size == 0:
            continue
        if arr.ndim == 2 and arr.shape[1] >= 2:
            coords_list.append(arr[:, :3])
        elif arr.ndim == 1:
            # vector de índices/valores: no sabemos cómo interpretarlo
            continue

elif hasattr(ppath, 'ndim') and ppath.ndim == 3 and ppath.shape[2] >= 2:
    # directo: (nphotons, nsteps, 3)
    coords_list = [ppath[i, :np.sum(~np.all(ppath[i]==0, axis=1)), :3] for i in range(ppath.shape[0])]

elif hasattr(ppath, 'ndim') and ppath.ndim == 2:
    # caso común: trayectorias parciales por capa (longitudes), no posiciones
    print('ppath es 2D: probablemente contiene longitudes por capa (no posiciones). No hay coordenadas para plotear.')
    sys.exit(1)

else:
    print('Formato de ppath no reconocido para extraer coordenadas.')
    sys.exit(1)

if len(coords_list) == 0:
    print('No se extrajeron coordenadas de ppath.')
    sys.exit(1)

# Concatenar todas las coordenadas para la proyección
all_coords = np.vstack(coords_list)

# Elegimos proyección X vs Z (ejes 0 y 2). Ajusta si tus datos usan otro orden.
x = all_coords[:, 0]
z = all_coords[:, 2] if all_coords.shape[1] > 2 else all_coords[:, 1]

# Crear histograma 2D (heatmap)
nbins = 200
H, xedges, yedges = np.histogram2d(x, z, bins=nbins)
H = H.T  # transponer para imshow

plt.figure(figsize=(8, 6))
plt.imshow(H, origin='lower', cmap='inferno', aspect='auto',
           extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]])
plt.colorbar(label='Conteo de pasos de fotones')
plt.xlabel('X (unidades de ppath)')
plt.ylabel('Z (unidades de ppath)')
plt.title('Heatmap de trayectorias de fotones detectados (proyección X-Z)')
plt.tight_layout()
plt.savefig('trayectorias_heatmap.png', dpi=150)
print('Heatmap guardado como trayectorias_heatmap.png')
plt.show()
