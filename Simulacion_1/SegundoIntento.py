# -*- coding: utf-8 -*-
"""
Created on Thu Jun  4 16:02:39 2026

@author: Fabian
"""

"""
===========================================================================
Simulación Monte Carlo de la médula espinal (modelo cilíndrico simplificado)
Herramienta: pmcx (Python bindings para MCX - Monte Carlo eXtreme)
Stage M2 - LIP6, Sorbonne Université

Modelo de 3 capas concéntricas (sección transversal):
  Capa 0 | Fondo (aire/exterior)
  Capa 1 | Tejido blando (músculo + tejidos superficiales)
  Capa 2 | LCR (líquido cefalorraquídeo) - casi transparente
  Capa 3 | Médula espinal (materia blanca + gris combinadas)

Objetivo: verificar que los fotones alcanzan la médula y recuperar
          sus trayectorias para estimar el MOP (Mean Optical Path)
          → base para calcular el DPF y aplicar la MBLL.
===========================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LogNorm
import pmcx

plt.close('all')
# ===========================================================================
# 1. PARÁMETROS DEL MODELO
# ===========================================================================

# Dimensiones del volumen de simulación (en mm)
VOL_X = 40   # ancho  [mm]
VOL_Y = 40   # profundidad [mm]
VOL_Z = 40   # largo (eje axial de la médula) [mm]

# Resolución: 1 vóxel = 0.5 mm (suficiente para médula de ~8-10 mm diámetro)
RESOLUCION = 0.5  # mm por vóxel
NX = int(VOL_X / RESOLUCION)   # 120 vóxeles
NY = int(VOL_Y / RESOLUCION)   # 120 vóxeles
NZ = int(VOL_Z / RESOLUCION)   # 80 vóxeles

# Centro del volumen (donde estará el cilindro medular)
cx = NX // 2   # 60
cy = NY // 2   # 60

# Radios de las capas concéntricas (en vóxeles)
# Médula espinal cervical: diámetro ~8-10 mm → radio ~9 vóxeles (4.5 mm)
R_MEDULA = int(5.0  / RESOLUCION)   # radio médula:  5.0 mm → 10 vóxeles
R_LCR    = int(7.0  / RESOLUCION)   # radio LCR:     7.0 mm → 14 vóxeles
R_TEJIDO = int(20.0 / RESOLUCION)   # radio tejido: 20.0 mm → 40 vóxeles

# Longitud de onda de simulación: 760 nm (sensible a HHb)
# Parámetros ópticos: [µa (mm⁻¹), µs (mm⁻¹), g, n]
# Índice 0 = exterior (no se propagan fotones ahí - medio vacío)
PROP = np.array([
    [0,      0,    1,    1   ],  # 0: exterior/aire (requerido por MCX)
    [0.020,  8.0,  0.90, 1.37],  # 1: tejido blando (músculo/grasa) a 760nm
    [0.0004, 0.1,  0.90, 1.33],  # 2: LCR - µs casi nulo (casi transparente)
    [0.040,  35.0, 0.90, 1.38],  # 3: médula espinal (WM+GM promedio) a 760nm
], dtype=np.float32)

# Nota: µs aquí es el coeficiente de scattering REDUCIDO µs' = µs*(1-g)
# µs_total = µs' / (1-g) = 8.0 / 0.1 = 80 mm⁻¹ para tejido blando
# MCX usa µs (total), no reducido → convertir: µs_mcx = µs' / (1-g)

# ===========================================================================
# 2. CONSTRUCCIÓN DEL VOLUMEN DE VÓXELES
# ===========================================================================

print("Construyendo volumen de vóxeles...")
vol = np.zeros((NX, NY, NZ), dtype=np.uint8)

# Crear malla de coordenadas para calcular distancias al centro
x_idx, y_idx = np.meshgrid(np.arange(NX), np.arange(NY), indexing='ij')
dist2D = np.sqrt((x_idx - cx)**2 + (y_idx - cy)**2)

# Asignar etiquetas de tejido (broadcast a lo largo de Z)
dist3D = dist2D[:, :, np.newaxis] * np.ones((1, 1, NZ))

vol[dist3D <= R_MEDULA] = 3   # médula espinal (capa más interna)
vol[(dist3D > R_MEDULA) & (dist3D <= R_LCR)]    = 2  # LCR
vol[(dist3D > R_LCR)    & (dist3D <= R_TEJIDO)]  = 1  # tejido blando
# exterior ya es 0

print(f"  Volumen: {NX}×{NY}×{NZ} vóxeles ({VOL_X}×{VOL_Y}×{VOL_Z} mm)")
print(f"  Tejido blando : {np.sum(vol==1):,} vóxeles")
print(f"  LCR           : {np.sum(vol==2):,} vóxeles")
print(f"  Médula        : {np.sum(vol==3):,} vóxeles")

# ===========================================================================
# 3. POSICIÓN DEL EMISOR Y RECEPTOR NIRS
# ===========================================================================

# Escenario intraoperatorio: sensor sobre la dura mater expuesta
# (músculo y vértebra retirados por el cirujano)
# El sensor está a z=NZ//2 (mitad axial), justo sobre la superficie del tejido

Z_SENSOR = NZ // 2   # z = 40 (centro axial)

# Emisor: sobre la superficie del tejido blando, desplazado -8mm del centro
X_EMISOR = cx - int(8.0 / RESOLUCION)   # 8 mm a la izquierda del centro
Y_EMISOR = cy - int(np.sqrt(336) / RESOLUCION)  # justo en la superficie del tejido

# Receptor: 15 mm a la derecha del emisor (distancia emisor-receptor típica NIRS)
X_RECEPTOR = X_EMISOR + int(16.0 / RESOLUCION)  # +16 mm
Y_RECEPTOR = Y_EMISOR

print(f"\nEmisor   : ({X_EMISOR}, {Y_EMISOR}, {Z_SENSOR}) vóxeles")
print(f"Receptor : ({X_RECEPTOR}, {Y_RECEPTOR}, {Z_SENSOR}) vóxeles")
print(f"Distancia emisor-receptor: 16 mm")

# ===========================================================================
# 4. CONFIGURACIÓN DE MCX Y LANZAMIENTO DE LA SIMULACIÓN
# ===========================================================================

N_FOTONES = 1e6   # 1 millón de fotones (aumentar a 1e7 para resultados finales)

cfg = {
    # --- Geometría ---
    'vol':    vol,
    'unitinmm': RESOLUCION,     # tamaño de vóxel en mm

    # --- Fuente de luz ---
    'nphoton': N_FOTONES,
    'srcpos':  [X_EMISOR, Y_EMISOR, Z_SENSOR],  # posición emisor (vóxeles)
    'srcdir':  [0, 1, 0],       # dirección: hacia abajo (eje Y, hacia la médula)
    'srctype': 'pencil',        # haz colimado (pencil beam)

    # --- Propiedades ópticas ---
    'prop': PROP,

    # --- Detector NIRS ---
    'detpos': np.array([
        [X_RECEPTOR, Y_RECEPTOR, Z_SENSOR, 2.0]  # [x, y, z, radio_mm]
    ], dtype=np.float32),

    # --- Salida ---
    'issaveexit':  1,    # guardar posición y dirección de fotones al salir
    'issavedet':   1,    # guardar fotones detectados (trayectorias)
    'issave2pt':   1,    # guardar mapa de fluencia 3D
    'savedetflag': 'dspmxvw',  # guardar: distancia, scattering, peso, MOP, vóxel, peso

    # --- Tiempo (simulación en estado estacionario) ---
    'tstart': 0,
    'tend':   5e-9,      # ventana temporal: 5 ns
    'tstep':  5e-10,

    # --- GPU ---
    'gpuid':   1,        # usar primera GPU (T1000)
    'autopilot': 1,      # MCX optimiza automáticamente hilos/bloques
    'minenergy': 1e-6,   # terminar fotones con peso < 1e-6 (ruleta rusa)
}

print(f"\nLanzando simulación MCX con {N_FOTONES:.0e} fotones...")
print("(~10-30 segundos en Quadro T1000 para 1e6 fotones)\n")

res = pmcx.run(cfg)

# ===========================================================================
# 5. ANÁLISIS DE RESULTADOS
# ===========================================================================

# --- 5a. Fotones detectados ---
det_photons = res.get('detp', None)

if det_photons is not None:
    n_detectados = det_photons.shape[0] if det_photons.ndim > 1 else 0
    print(f"Fotones detectados por el receptor: {n_detectados:,}")
    print(f"  ({100 * n_detectados / N_FOTONES:.4f}% del total emitido)\n")

    # Extraer trayectorias: MCX guarda longitud de trayecto por capa
    # Columnas de detp según savedetflag 'dspmxvw':
    # [0]      = ID del detector
    # [1:4]    = número de scattering por tejido (tejido 1, 2, 3)
    # [4:7]    = longitud de trayecto por tejido en mm (tejido 1, 2, 3)
    # [-1]     = peso final del fotón

    # Longitud de trayecto en cada tejido (columnas 4, 5, 6)
    if det_photons.shape[1] >= 7:
        tray_tejido  = det_photons[:, 4]   # trayecto en tejido blando (mm)
        tray_lcr     = det_photons[:, 5]   # trayecto en LCR (mm)
        tray_medula  = det_photons[:, 6]   # trayecto en médula (mm)

        # MOP total = suma de trayectos en todas las capas
        mop_total = tray_tejido + tray_lcr + tray_medula

        print("=== MOP (Mean Optical Path) por capa ===")
        print(f"  Tejido blando : {np.mean(tray_tejido):.2f} ± {np.std(tray_tejido):.2f} mm")
        print(f"  LCR           : {np.mean(tray_lcr):.2f} ± {np.std(tray_lcr):.2f} mm")
        print(f"  Médula        : {np.mean(tray_medula):.2f} ± {np.std(tray_medula):.2f} mm")
        print(f"  MOP total     : {np.mean(mop_total):.2f} ± {np.std(mop_total):.2f} mm")

        # DPF = MOP / distancia_emisor_receptor
        d = 15.0  # mm
        dpf = np.mean(mop_total) / d
        print(f"\n=== DPF estimado a 760 nm ===")
        print(f"  DPF = MOP / d = {np.mean(mop_total):.2f} / {d} = {dpf:.3f}")
        print(f"  (valores típicos en literatura: 3.5 – 6.0 para tejido neural)\n")

        # Fracción de fotones que tocaron la médula
        tocaron_medula = np.sum(tray_medula > 0)
        print(f"Fotones que penetraron la médula: {tocaron_medula:,} "
              f"({100*tocaron_medula/n_detectados:.1f}% de detectados)")

# ===========================================================================
# 6. VISUALIZACIÓN
# ===========================================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Moëlle épinière cilindrique avec lambda = 760 nm',
             fontsize=14, fontweight='bold')

# --- 6a. Anatomía del modelo (corte transversal XY en z=Z_SENSOR) ---
ax1 = axes[0]
cmap_anat = plt.cm.get_cmap('tab10', 4)
im1 = ax1.imshow(vol[:, :, Z_SENSOR].T,
                 origin='lower', cmap=cmap_anat, vmin=0, vmax=3,
                 extent=[0, VOL_X, 0, VOL_Y])
ax1.plot(X_EMISOR * RESOLUCION, Y_EMISOR * RESOLUCION,
         'w^', ms=10, label='Emeteur (Tx)', zorder=5)
ax1.plot(X_RECEPTOR * RESOLUCION, Y_RECEPTOR * RESOLUCION,
         'ws', ms=10, label='Recepteur (Rx)', zorder=5)
ax1.set_xlabel('X (mm)')
ax1.set_ylabel('Y (mm)')
ax1.set_title('Modele anatomique (corte XY)')
legend_elements = [
    mpatches.Patch(facecolor=cmap_anat(0), label='Exterieur'),
    mpatches.Patch(facecolor=cmap_anat(1), label='Os'),
    mpatches.Patch(facecolor=cmap_anat(2), label='LCR'),
    mpatches.Patch(facecolor=cmap_anat(3), label='Médula'),
]
ax1.legend(handles=legend_elements, loc='upper right', fontsize=8)

# --- 6b. Mapa de fluencia (suma por Z, escala logarítmica) ---
ax2 = axes[1]
fluencia = res.get('flux', None)
if fluencia is not None:
    fluencia_2d = np.sum(fluencia[:, :, :, 0], axis=2)  # proyección Z
    fluencia_2d[fluencia_2d <= 0] = np.nan
    im2 = ax2.imshow(fluencia_2d.T, origin='lower',
                     norm=LogNorm(), cmap='hot',
                     extent=[0, VOL_X, 0, VOL_Y])
    plt.colorbar(im2, ax=ax2, label='Fluencia (mm⁻²)')
    # Overlay contornos anatómicos
    contorno = vol[:, :, Z_SENSOR]
    ax2.contour(np.linspace(0, VOL_X, NX), np.linspace(0, VOL_Y, NY),
                contorno.T, levels=[0.5, 1.5, 2.5], colors='cyan', linewidths=0.8, alpha=0.6)
    ax2.plot(X_EMISOR * RESOLUCION, Y_EMISOR * RESOLUCION, 'w^', ms=10)
    ax2.plot(X_RECEPTOR * RESOLUCION, Y_RECEPTOR * RESOLUCION, 'ws', ms=10)
    ax2.set_xlabel('X (mm)')
    ax2.set_ylabel('Y (mm)')
    ax2.set_title('Mapa de fluencia (log, proyección Z)')
else:
    ax2.text(0.5, 0.5, 'flux no disponible', ha='center', va='center',
             transform=ax2.transAxes)

# --- 6c. Distribución de trayectos por capa (histograma) ---
ax3 = axes[2]
if det_photons is not None and det_photons.shape[1] >= 7:
    bins = 50
    ax3.hist(tray_tejido[tray_tejido > 0],  bins=bins, alpha=0.7,
             label=f'Tejido blando\nμ={np.mean(tray_tejido):.1f} mm',
             color='#D85A30', density=True)
    ax3.hist(tray_lcr[tray_lcr > 0],        bins=bins, alpha=0.7,
             label=f'LCR\nμ={np.mean(tray_lcr):.1f} mm',
             color='#3B7AAA', density=True)
    ax3.hist(tray_medula[tray_medula > 0],   bins=bins, alpha=0.7,
             label=f'Médula\nμ={np.mean(tray_medula):.1f} mm',
             color='#639922', density=True)
    ax3.axvline(np.mean(mop_total), color='k', linestyle='--', linewidth=1.5,
                label=f'MOP total\n= {np.mean(mop_total):.1f} mm')
    ax3.set_xlabel('Longitud de trayecto (mm)')
    ax3.set_ylabel('Densidad de probabilidad')
    ax3.set_title(f'Distribución de trayectos\n(DPF = {dpf:.3f} @ 760 nm)')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)
else:
    ax3.text(0.5, 0.5, 'Sin fotones detectados\n(ajustar posición del receptor)',
             ha='center', va='center', transform=ax3.transAxes)

plt.tight_layout()
plt.savefig('medula_simulacion_760nm.png', dpi=150, bbox_inches='tight')
print("\nFigura guardada: medula_simulacion_760nm.png")
plt.show()

# ===========================================================================
# 7. GUARDAR RESULTADOS PARA PIPELINE MBLL
# ===========================================================================

if det_photons is not None and det_photons.shape[1] >= 7:
    resultados = {
        'lambda_nm':      760,
        'n_fotones':      N_FOTONES,
        'n_detectados':   n_detectados,
        'mop_total_mm':   float(np.mean(mop_total)),
        'mop_std_mm':     float(np.std(mop_total)),
        'dpf':            float(dpf),
        'mop_tejido_mm':  float(np.mean(tray_tejido)),
        'mop_lcr_mm':     float(np.mean(tray_lcr)),
        'mop_medula_mm':  float(np.mean(tray_medula)),
        'dist_sd_mm':     d,
    }
    import json
    with open('dpf_760nm.json', 'w') as f:
        json.dump(resultados, f, indent=2)
    print("DPF guardado en: dpf_760nm.json")
    print("\n=== Listo para el pipeline MBLL ===")
    print(f"  Importar en mbll_pipeline.py:")
    print(f"  >>> import json")
    print(f"  >>> dpf = json.load(open('dpf_760nm.json'))['dpf']  # {dpf:.3f}")