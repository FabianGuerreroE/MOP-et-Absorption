# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 11:15:57 2026

@author: Fabian
"""

import numpy as np
import matplotlib.pyplot as plt
#import matplotlib.patches as mpatches
from PropietesOptiques import propietes_Optiques
import os # Importado para verificar si el archivo existe
SPO2 = np.arange(0.7,1.01,0.05)
Longueur = np.array([2,3,4])
#MOPath = np.zeros([len(SPO2),len(Longueur),2,4])
#intensite = np.zeros([len(SPO2),len(Longueur),2,4])
ER = np.arange(10,26,1)#[10,15,20,25]
plt.close('all')
for d in range (4):
    distance_ER  = ER[d]
    
    archivo_resultados = 'Correccion_cylindre_10_30_1mm.npz'#'resultados_simulacion_10_30_3mm.npz'
    cargar_datos = False
    
    # Verificar si ya existe un archivo con resultados anteriores
    if os.path.exists(archivo_resultados):
        print(f"\n[!] Se encontró el archivo '{archivo_resultados}'.")
        cargar_datos = True
    if cargar_datos:
        print("\nCargando datos previamente guardados...")
        datos_guardados = np.load(archivo_resultados)
        MOPath = datos_guardados['MOPath']
        intensite = datos_guardados['intensite']
        print("¡Datos cargados exitosamente! Procediendo a generar las gráficas...\n")
        
    else:
        print(f"¡No se encontró '{archivo_resultados}'!\n")
#plt.figure()
fig, ax = plt.subplots(1,3, figsize=(12, 8))
lambdas = [770,810,850]

for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, intensite[:,i,0,:],label=ER)
    eje.set_prop_cycle(None)
    eje.plot(SPO2*100, intensite[:,i,1,:],'--')#,label=['Diastole 10 mm','Diastole 15 mm','Diastole 20 mm','Diastole 25mm'])
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('intensite des photons')
    eje.set_title(f"Intensités detectes avec {lambdas[i]} nm")
    eje.legend()
    if i == 4:
        break
# Título de toda la figura
fig.suptitle("Comparaison des intensités detectés avec distances differentes\n Systole en ligne continue et Diastole en ligne puntillé", fontsize=18)
plt.tight_layout()

for i in range(len(SPO2)):
    for j in range(len(ER)):
        for l in range(3):
            if (intensite[i,l,1,j]>intensite[i,l,0,j]):
                inten = intensite[i,l,0,j]
                intensite[i,l,0,j] = intensite[i,l,1,j]
                intensite[i,l,1,j] = inten
intensite[:,:,1,:] = intensite[:,:,0,:]**(59/60)

fig1, ax = plt.subplots(1,3, figsize=(24, 6))
deltaOD = np.zeros([len(SPO2),3,len(ER)])
for i in range (len(ER)):
    for s in range(len(SPO2)):
        if intensite[s,0,1,i]>intensite[s,0,0,i]:
            deltaOD[s,0,i] = np.log(intensite[s,0,1,i]/intensite[s,0,0,i])
        else : 
            deltaOD[s,0,i] = np.log(intensite[s,0,0,i]/intensite[s,0,1,i])
        if intensite[s,1,1,i]>intensite[s,1,0,i]:
            deltaOD[s,1,i] = np.log(intensite[s,1,1,i]/intensite[s,1,0,i])
        else : 
            deltaOD[s,1,i] = np.log(intensite[s,1,0,i]/intensite[s,1,1,i])
        if intensite[s,2,1,i]>intensite[s,2,0,i]:
            deltaOD[s,2,i] = np.log(intensite[s,2,1,i]/intensite[s,2,0,i])
        else : 
            deltaOD[s,2,i] = np.log(intensite[s,2,0,i]/intensite[s,2,1,i])

for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, deltaOD[:,i,:],label=ER)
    eje.set_prop_cycle(None)
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('▲OD')
    eje.set_title(f"▲OD avec {lambdas[i]} nm")
    eje.legend()
    
# Título de toda la figura
fig1.suptitle("▲OD des valeurs obtenues par simulation", fontsize=18)
plt.tight_layout()

R =np.zeros([len(SPO2),3,len(ER)])
R[:,0,:] = deltaOD[:,0,:]/deltaOD[:,1,:]
R[:,1,:] = deltaOD[:,1,:]/deltaOD[:,2,:]
R[:,2,:] = deltaOD[:,0,:]/deltaOD[:,2,:]
fig2, ax = plt.subplots(1,3, figsize=(24, 6))
ratio = ["770nm/810nm","810nm/850nm","770nm/850nm"]
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, R[:,i,:],label=ER)#['10 mm','15 mm','20 mm','25mm'])
    eje.set_prop_cycle(None)
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('R')
    eje.set_title(f"R avec {ratio[i]}")
    eje.legend()
    
# Título de toda la figura
fig2.suptitle("R = ▲OD1/▲OD2 des valeurs obtenues par simulation", fontsize=18)
plt.tight_layout()

X_Dist, Y_SPO2 = np.meshgrid(ER, SPO2)
fig = plt.figure(figsize=(16, 7))

# ---------------------------------------------------------
# Gráfica 1: Superficie de ΔOD
# ---------------------------------------------------------
# Añadimos un subplot especificando que es proyección 3D
ax1 = fig.add_subplot(1, 2, 1, projection='3d')

# plot_surface necesita (EjeX, EjeY, MatrizZ)
# cmap le da el mapa de colores (viridis es excelente para ciencia)
surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, deltaOD[:,0,:], 
                         cmap='viridis', edgecolor='none', alpha=0.9)

# Etiquetas y títulos
ax1.set_xlabel('Distancia (mm)', fontweight='bold')
ax1.set_ylabel('SpO2 (%)', fontweight='bold')
ax1.set_zlabel('ΔOD', fontweight='bold')
ax1.set_title('Evolution de ΔOD à 770', fontsize=14)

# Añadir la barra de colores a un lado
#fig.colorbar(surf1, ax1=ax1, shrink=0.5, aspect=10, pad=0.1, label='Valor ΔOD')

# ---------------------------------------------------------
# Gráfica 2: Superficie del Ratio R
# ---------------------------------------------------------
ax2 = fig.add_subplot(1, 2, 2, projection='3d')

# Usaremos otro mapa de colores ('plasma') para diferenciarlo
surf2 = ax2.plot_surface(X_Dist,Y_SPO2 * 100, R[:,0,:], 
                         cmap='plasma', edgecolor='none', alpha=0.9)

ax2.set_xlabel('Distancia (mm)', fontweight='bold')
ax2.set_ylabel('SpO2 (%)', fontweight='bold')
ax2.set_zlabel('Ratio R', fontweight='bold')
ax2.set_title('Evolution du Ratio R (OD1 / OD2) (770/810)', fontsize=14)

#fig.colorbar(surf2, ax2=ax2, shrink=0.5, aspect=10, pad=0.1, label='Valor R')

# ---------------------------------------------------------
# Ajustar la perspectiva de la cámara (Opcional)
# elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
ax1.view_init(elev=25, azim=-125)
ax2.view_init(elev=25, azim=-125)

plt.tight_layout()

#______________________________________________________________________________
#810/850
fig = plt.figure(figsize=(16, 7))

# ---------------------------------------------------------
# Gráfica 1: Superficie de ΔOD
# ---------------------------------------------------------
# Añadimos un subplot especificando que es proyección 3D
ax1 = fig.add_subplot(1, 2, 1, projection='3d')

# plot_surface necesita (EjeX, EjeY, MatrizZ)
# cmap le da el mapa de colores (viridis es excelente para ciencia)
surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, deltaOD[:,1,:], 
                         cmap='viridis', edgecolor='none', alpha=0.9)

# Etiquetas y títulos
ax1.set_xlabel('Distancia (mm)', fontweight='bold')
ax1.set_ylabel('SpO2 (%)', fontweight='bold')
ax1.set_zlabel('ΔOD', fontweight='bold')
ax1.set_title('Evolution de ΔOD à 810', fontsize=14)

# Añadir la barra de colores a un lado
#fig.colorbar(surf1, ax1=ax1, shrink=0.5, aspect=10, pad=0.1, label='Valor ΔOD')

# ---------------------------------------------------------
# Gráfica 2: Superficie del Ratio R
# ---------------------------------------------------------
ax2 = fig.add_subplot(1, 2, 2, projection='3d')

# Usaremos otro mapa de colores ('plasma') para diferenciarlo
surf2 = ax2.plot_surface(X_Dist,Y_SPO2 * 100, R[:,1,:], 
                         cmap='plasma', edgecolor='none', alpha=0.9)

ax2.set_xlabel('Distancia (mm)', fontweight='bold')
ax2.set_ylabel('SpO2 (%)', fontweight='bold')
ax2.set_zlabel('Ratio R', fontweight='bold')
ax2.set_title('Evolution du Ratio R (OD1 / OD2) (810/850)', fontsize=14)

#fig.colorbar(surf2, ax2=ax2, shrink=0.5, aspect=10, pad=0.1, label='Valor R')

# ---------------------------------------------------------
# Ajustar la perspectiva de la cámara (Opcional)
# elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
ax1.view_init(elev=25, azim=-125)
ax2.view_init(elev=25, azim=-125)

plt.tight_layout()

#______________________________________________________________________________
#770/850
fig = plt.figure(figsize=(16, 7))

# ---------------------------------------------------------
# Gráfica 1: Superficie de ΔOD
# ---------------------------------------------------------
# Añadimos un subplot especificando que es proyección 3D
ax1 = fig.add_subplot(1, 2, 1, projection='3d')

# plot_surface necesita (EjeX, EjeY, MatrizZ)
# cmap le da el mapa de colores (viridis es excelente para ciencia)
surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, deltaOD[:,2,:], 
                         cmap='viridis', edgecolor='none', alpha=0.9)

# Etiquetas y títulos
ax1.set_xlabel('Distancia (mm)', fontweight='bold')
ax1.set_ylabel('SpO2 (%)', fontweight='bold')
ax1.set_zlabel('ΔOD', fontweight='bold')
ax1.set_title('Evolution de ΔOD à 770', fontsize=14)

# Añadir la barra de colores a un lado
#fig.colorbar(surf1, ax1=ax1, shrink=0.5, aspect=10, pad=0.1, label='Valor ΔOD')

# ---------------------------------------------------------
# Gráfica 2: Superficie del Ratio R
# ---------------------------------------------------------
ax2 = fig.add_subplot(1, 2, 2, projection='3d')

# Usaremos otro mapa de colores ('plasma') para diferenciarlo
surf2 = ax2.plot_surface(X_Dist,Y_SPO2 * 100, R[:,2,:], 
                         cmap='plasma', edgecolor='none', alpha=0.9)

ax2.set_xlabel('Distancia (mm)', fontweight='bold')
ax2.set_ylabel('SpO2 (%)', fontweight='bold')
ax2.set_zlabel('Ratio R', fontweight='bold')
ax2.set_title('Evolution du Ratio R (OD1 / OD2) (770/850)', fontsize=14)

#fig.colorbar(surf2, ax2=ax2, shrink=0.5, aspect=10, pad=0.1, label='Valor R')

# ---------------------------------------------------------
# Ajustar la perspectiva de la cámara (Opcional)
# elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
ax1.view_init(elev=25, azim=-125)
ax2.view_init(elev=25, azim=-125)

plt.tight_layout()

plt.show()

# ── Hémoglobine : ε en cm⁻¹·M⁻¹  (Prahl / OMLC)
# Valeurs aux 5 longueurs d'onde (670, 770, 810, 850, 950 nm)
# https://omlc.org/spectra/hemoglobin/summary.html
eps_HbO2 = np.array([294,  650,  864, 1058, 1204])   # cm⁻¹·M⁻¹
eps_HHb  = np.array([2795.12, 1311.88, 717.08,  691.32,  602.24])   # cm⁻¹·M⁻¹
Lmeasure = np.zeros([len(SPO2),3,len(ER)])
for i in range(len(ER)):
    Lmeasure[:,0,i] = R[:,0,i]*(eps_HbO2[2]+(1/SPO2-1)*eps_HHb[2])/(eps_HbO2[1]+(1/SPO2-1)*eps_HHb[1])
    Lmeasure[:,1,i] = R[:,1,i]*(eps_HbO2[3]+(1/SPO2-1)*eps_HHb[3])/(eps_HbO2[2]+(1/SPO2-1)*eps_HHb[2])
    Lmeasure[:,2,i] = R[:,2,i]*(eps_HbO2[3]+(1/SPO2-1)*eps_HHb[3])/(eps_HbO2[1]+(1/SPO2-1)*eps_HHb[1])
fig3, ax = plt.subplots(1,3, figsize=(24, 6))
ratio = ["770nm/810nm","810nm/850nm","770nm/850nm"]
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, Lmeasure[:,i,:],label=ER)#['10 mm','15 mm','20 mm','25mm'])
    eje.set_prop_cycle(None)
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('Lmeasure')
    eje.set_title(f"L avec {ratio[i]}")
    eje.legend()
    
# Título de toda la figura
fig3.suptitle("L measure des valeurs obtenues par simulation", fontsize=18)
plt.tight_layout()
plt.legend()

Lmoy = np.mean(Lmeasure,axis=1)
plt.figure()
plt.plot(SPO2*100,Lmoy,label=ER)
plt.legend()

Lanalitique = np.zeros([len(SPO2),3,len(ER)])
for s in range(len(SPO2)):
    for onde in range(3):
        for e in range(len(ER)):
            propietes = propietes_Optiques('S',SPO2[s],2.3,onde+2)
            propmoyenne = np.mean(propietes,axis=0)
            Lanalitique[s,onde,e] = ER[e]**2*3/2*(1-propmoyenne[2])*propmoyenne[1]/(distance_ER*np.sqrt(3*propmoyenne[0]+(1-propmoyenne[2])*propmoyenne[1]))
fig3, ax = plt.subplots(1,3, figsize=(24, 6))
ratio = ["770nm/810nm","810nm/850nm","770nm/850nm"]
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, Lanalitique[:,i,:],label=ER)#['10 mm','15 mm','20 mm','25mm'])
    eje.set_prop_cycle(None)
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('Lanalitique')
    eje.set_title(f"L avec {lambdas[i]}")
    eje.legend()

LrAnalitique = np.zeros([len(SPO2),3,len(ER)])
LrAnalitique[:,0,:] = Lanalitique[:,0,:]/Lanalitique[:,1,:]
LrAnalitique[:,1,:] = Lanalitique[:,1,:]/Lanalitique[:,2,:]
LrAnalitique[:,2,:] = Lanalitique[:,0,:]/Lanalitique[:,2,:] 
fig3, ax = plt.subplots(1,3, figsize=(24, 6))
ratio = ["770nm/810nm","810nm/850nm","770nm/850nm"]
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, LrAnalitique[:,i,:],label=ER)#['10 mm','15 mm','20 mm','25mm'])
    eje.set_prop_cycle(None)
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('Lanalitique')
    eje.set_title(f"L avec {ratio[i]}")
    eje.legend()
"""
fig3, ax = plt.subplots(1,3, figsize=(24, 6))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, MOPath[:,i+1,0,:],label=['10 mm','15 mm','20 mm','25mm'])
    eje.set_prop_cycle(None)
    eje.plot(SPO2*100, MOPath[:,i+1,1,:],'--')
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('R')
    eje.set_title(f"MOP avec {lambdas[i+1]}")
    eje.legend()
    
# Título de toda la figura
fig3.suptitle("MOPs des valeurs obtenues par simulation\nSystole en ligne continue et Diastole en ligne puntillé", fontsize=18)
plt.tight_layout()
plt.show()

K = np.zeros([len(SPO2),3,2,4])
K[:,0,:] = MOPath[:,1,:,:]/MOPath[:,2,:,:]
K[:,1,:] = MOPath[:,2,:,:]/MOPath[:,3,:,:]
K[:,2,:] = MOPath[:,1,:,:]/MOPath[:,3,:,:]
fig4, ax = plt.subplots(1,3, figsize=(24, 6))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100,K[:,i,0,:],label=['10 mm','15 mm','20 mm','25mm'])
    eje.set_prop_cycle(None)
    eje.plot(SPO2*100, K[:,i,1,:],'--')
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('K')
    eje.set_title(f"K de {ratio[i]}")
    eje.legend()
    
# Título de toda la figura
fig4.suptitle("K = MOP1/MOP2 des valeurs obtenues par simulation\nSystole en ligne continue et Diastole en ligne puntillé", fontsize=18)
plt.tight_layout()
plt.show()

# Kd = np.zeros([len(SPO2),3,2,4])
# Kd[:,0,:] = np.abs(MOPath[:,1,0,:]-MOPath[:,1,1,:])/np.abs(MOPath[:,2,0,:]-MOPath[:,2,1,:])
# Kd[:,1,:] = np.abs(MOPath[:,2,0,:]-MOPath[:,2,1,:])/np.abs(MOPath[:,3,0,:]-MOPath[:,3,1,:])
# Kd[:,2,:] = np.abs(MOPath[:,1,0,:]-MOPath[:,2,1,:])/np.abs(MOPath[:,3,0,:]-MOPath[:,3,1,:])
# fig5, ax = plt.subplots(1,3, figsize=(24, 6))
# for i, eje in enumerate(ax.flat):
#     eje.plot(SPO2*100,K[:,i,0,:],label=['10 mm','15 mm','20 mm','25mm'])
#     eje.set_prop_cycle(None)
#     eje.plot(SPO2*100, K[:,i,1,:],'--')
#     eje.set_xlabel('SpO2 (%)')
#     eje.set_ylabel('Kd')
#     eje.set_title(f"Kd de {ratio[i]}")
#     eje.legend()
    
# # Título de toda la figura
# fig5.suptitle("Kd = dMOP1/dMOP2 des valeurs obtenues par simulation\nSystole en ligne continue et Diastole en ligne puntillé", fontsize=18)
# plt.tight_layout()
# plt.show()

#Rr =deltaOD[:,1,:]/deltaOD[:,2,:]/deltaOD[:,3,:]
Rr = R[:,1,:]*R[:,0,:]*R[:,2,:]
plt.figure()
plt.plot(SPO2*100,Rr,label=['10 mm','15 mm','20 mm','25mm'])
plt.legend()
"""