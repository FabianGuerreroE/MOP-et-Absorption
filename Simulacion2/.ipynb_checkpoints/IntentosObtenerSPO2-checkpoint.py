# -*- coding: utf-8 -*-
"""
Created on Thu Jul  2 16:06:26 2026

@author: Fabian
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
#import matplotlib.patches as mpatches
#from PropietesOptiques import propietes_Optiques
import os # Importado para verificar si el archivo existe

def Obtention_MOPetIntensite(NomFichier):
    cargar_datos = False

    # Verificar si ya existe un archivo con resultados anteriores
    if os.path.exists(NomFichier):
        print(f"\n[!] Le fichier '{NomFichier}' a été trouvé.")
        cargar_datos = True
    if cargar_datos:
        print("\nSauvegardant les données...")
        datos = np.load(NomFichier)
        MOPath = datos['MOPath']
        intensite = datos['intensite']
        
        print("Données chargées! En génerant les desins...\n")
        
    else:
        print(f"Le fichier '{NomFichier}' n'a pas été trouvé!\n")
    return MOPath[:,:,:,0:16],intensite[:,:,:,0:16]

#==============================================================================
#  OBTENTION DES INTENSITÉS ET MOP    
SPO2 = np.arange(0.7,1.01,0.05)
eps_810 = 864*SPO2+717.08*(1-SPO2)
Longueur = np.array([2,3,4])
#MOPath = np.zeros([len(SPO2),len(Longueur),2,4])
#intensite = np.zeros([len(SPO2),len(Longueur),2,4])
ER = np.arange(10,26,1)#[10,15,20,25]
plt.close('all')
    
Fichier = 'Une_couche_100um.npz'#'resultat_simulation_10_25_ver150nm.npz'#'Correccion_simulation_10_25_ver100um.npz'#Fotones_simulation_10_25_ver100um_2.npz'#'correccion_simulation_10_25_ver100um_3.npz'#'resultat_simulation_10_25_ver150nm.npz'#'resultat_simulation_10_25_vertebre.npz'#'resultat_simulation_10_25_vertebre2.npz'
MOPathV,intensiteV = Obtention_MOPetIntensite(Fichier)
Fichier = 'resultat_simulation_10_25_vertebre2.npz'#'Correccion_simulation_10_25_ver100um_2.npz'#'resultat_simulation_10_25_vertebre2.npz'#'resultados_simulacion_10_30_3mm.npz'#'resultados_simulacion_10_30_2mm.npz'#
MOPathC,intensiteC = Obtention_MOPetIntensite(Fichier)
#  MOPath contiens les valeurs de MOP dans un matrice qui varient en function de
# [SPO2,longueur d'onde,systole et diastole,distance entre emmetteur et recepteur]
#  intensite contiens les valeurs de intensie des photons dans un matrice qui 
# varient en function de:
# [SPO2,longueur d'onde,systole et diastole,distance entre emmetteur et recepteur]
#==============================================================================
#  GRAFIQUES DES INTENSITÉS
fig, ax = plt.subplots(2,3,figsize=(24,16))
lambdas = [770,810,850]
for i, eje in enumerate(ax.flat):
    if i<3:
        eje.plot(SPO2*100, intensiteV[:,i,0,:],label=ER[:])
        eje.set_prop_cycle(None)
        eje.plot(SPO2*100, intensiteV[:,i,1,:],'--')
        eje.set_title(f"Intensités en vertebre detectes avec {lambdas[i]} nm")
    else:
        eje.plot(SPO2*100, intensiteC[:,i-3,0,:],label=ER[:])
        eje.set_prop_cycle(None)
        eje.plot(SPO2*100, intensiteC[:,i-3,1,:],'--')
        eje.set_title(f"Intensités en cilindre detectes avec {lambdas[i-3]} nm")
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('intensite des photons')
    eje.legend()
# Título de toda la figura
fig.suptitle("Comparaison des intensités detectés avec distances differentes\nSystole en ligne continue et Diastole en ligne puntillé", fontsize=18)
plt.tight_layout()

#==============================================================================
#Reacomodo de la intensidad máxima en la primera posición y la mínima en la
#segunda con la idea de simplificar el cálculo y ser más realista, ya que el
#sensor no sabe si la intensidad es de sístole o díastole, solo sabe cuál es 
#IAC y cuál es IDC
for i in range(len(SPO2)):
    for j in range(len(ER)):
        for l in range(3):
            if (intensiteC[i,l,1,j]>intensiteC[i,l,0,j]):
                intensite = intensiteC[i,l,0,j]
                intensiteC[i,l,0,j] = intensiteC[i,l,1,j]
                intensiteC[i,l,1,j] = intensite
            if (intensiteV[i,l,1,j]>intensiteV[i,l,0,j]):
                intensite = intensiteV[i,l,0,j]
                intensiteV[i,l,0,j] = intensiteV[i,l,1,j]
                intensiteV[i,l,1,j] = intensite
lambdas = [770,810,850]
#intensiteV[:,:,1,:] = intensiteV[:,:,0,:]**(59/60)
#  GRAFIQUES DES INTENSITÉS

fig, ax = plt.subplots(2,3,figsize=(24,16))

for i, eje in enumerate(ax.flat):
    if i<3:
        eje.plot(SPO2*100, np.log(intensiteV[:,i,0,10:16]),label=ER[10:16])
        eje.set_prop_cycle(None)
        eje.plot(SPO2*100, np.log(intensiteV[:,i,1,10:16]),'--',label=ER[10:16])
        eje.set_title(f"Intensités en vertebre detectes avec {lambdas[i]} nm")
    else:
        eje.plot(SPO2*100, np.log(intensiteC[:,i-3,0,10:16]),label=ER[10:16])
        eje.set_prop_cycle(None)
        eje.plot(SPO2*100, np.log(intensiteC[:,i-3,1,10:16]),'--',label=ER[10:16])
        eje.set_title(f"Intensités en cilindre detectes avec {lambdas[i-3]} nm")
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('intensite des photons')
    eje.legend()
# Título de toda la figura
fig.suptitle("Comparaison des intensités detectés avec distances differentes\nI maximale en ligne continue et I minimale en ligne puntillé", fontsize=18)
plt.tight_layout()

#==============================================================================
X_Dist, Y_SPO2 = np.meshgrid(ER, SPO2)
for j in range(3):
    fig = plt.figure(figsize=(16, 7))
    
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, np.log(intensiteV[:,j,0,:]), 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, np.log(intensiteV[:,j,1,:]), 
                             cmap='plasma', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('Intensité', fontweight='bold')
    ax1.set_title(f'Evolution de l\'intensité à {lambdas[j]} nm dans vertebre\néchelle logarithmique', fontsize=14)
    
    # ---------------------------------------------------------
    # Gráfica 2: Superficie de l'intensité cilindrique
    # ---------------------------------------------------------
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    
    # Usaremos otro mapa de colores ('plasma') para diferenciarlo
    surf1 = ax2.plot_surface(X_Dist,Y_SPO2 * 100, np.log(intensiteC[:,j,0,:]), 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    surf1 = ax2.plot_surface(X_Dist,Y_SPO2 * 100, np.log(intensiteC[:,j,1,:]), 
                             cmap='plasma', edgecolor='none', alpha=0.9)
    
    ax2.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax2.set_ylabel('SpO2 (%)', fontweight='bold')
    ax2.set_zlabel('Intensité', fontweight='bold')
    ax2.set_title(f'Evolution de l\'intensité {lambdas[j]} nm dans cylindre\néchelle logarithmique', fontsize=14)
    
    # ---------------------------------------------------------
    # Ajustar la perspectiva de la cámara (Opcional)
    # elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
    ax1.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125
    ax2.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125
    
    plt.tight_layout()

for j in range(3):
    fig = plt.figure(figsize=(16, 7))
    
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, MOPathV[:,j,0,:], 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    #surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, np.log(intensiteV[:,j,1,:]), 
    #                         cmap='plasma', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('Intensité', fontweight='bold')
    ax1.set_title(f'Evolution du MOP à {lambdas[j]} nm dans vertebre\néchelle logarithmique', fontsize=14)
    
    # ---------------------------------------------------------
    # Gráfica 2: Superficie de l'intensité cilindrique
    # ---------------------------------------------------------
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    
    # Usaremos otro mapa de colores ('plasma') para diferenciarlo
    surf1 = ax2.plot_surface(X_Dist,Y_SPO2 * 100, MOPathC[:,j,0,:], 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    #surf1 = ax2.plot_surface(X_Dist,Y_SPO2 * 100, np.log(intensiteC[:,j,1,:]), 
    #                         cmap='plasma', edgecolor='none', alpha=0.9)
    
    ax2.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax2.set_ylabel('SpO2 (%)', fontweight='bold')
    ax2.set_zlabel('Intensité', fontweight='bold')
    ax2.set_title(f'Evolution de l\'intensité {lambdas[j]} nm dans cylindre\néchelle logarithmique', fontsize=14)
    
    # ---------------------------------------------------------
    # Ajustar la perspectiva de la cámara (Opcional)
    # elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
    ax1.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125
    ax2.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125
    
    plt.tight_layout()

#==============================================================================
#Obtention des equations de absorption
p = np.zeros([len(SPO2),3,6])
for i in range(len(SPO2)):
    for j in range(3):
        p[i,:,2*j] = np.polyfit(ER,np.log(intensiteV[i,j,0,:]),2)
        p[i,:,2*j+1] = np.polyfit(ER,np.log(intensiteV[i,j,1,:]),2)
    
pspo = np.zeros([3,2,6])
for i in range(6):
    pspo[0,:,i] = np.polyfit(SPO2,p[:,0,i],1)
    pspo[1,:,i] = np.polyfit(SPO2,p[:,1,i],1)
    pspo[2,:,i] = np.polyfit(SPO2,p[:,2,i],1)

funcion = np.zeros([len(SPO2),len(ER),6])
E = np.array([ER**2,ER,np.ones(len(ER))])
S = np.array([SPO2,np.ones(len(SPO2))])
for j in range(6):
    funcion[:,:,j] = np.exp(np.matmul(E.T,np.matmul(pspo[:,:,j],S)).T)
"""
for i in range(len(ER)):
    for j in range(6):
        #funcion[:,i] = np.exp(pspo[0,0]*SPO2*ER[i]+pspo[0,1]*ER[i]+pspo[1,0]*SPO2+pspo[1,1])
        funcion[:,i,j] = np.exp(pspo[0,0,j]*SPO2*ER[i]**2+pspo[0,1,j]*ER[i]**2+pspo[1,0,j]*SPO2*ER[i]+
                              pspo[1,1,j]*ER[i]+pspo[2,0,j]*SPO2+pspo[2,1,j])
"""

X_Dist, Y_SPO2 = np.meshgrid(ER, SPO2)
for i in range(3):
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    fig, ax1 = plt.subplots(subplot_kw={"projection": "3d"})
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, np.log(funcion[:,:,i*2]), 
                             cmap='viridis', edgecolor='none', alpha=0.9)
    #surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, np.log(intensiteV[:,i,0,:]), 
    #                         cmap='plasma', edgecolor='none', alpha=0.9)
    #surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, np.log(funcion[:,:,i*2+1]), 
    #                         cmap='plasma', edgecolor='none', alpha=0.9)
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('Intensité', fontweight='bold')
    ax1.set_title(f'Evolution d\'équation de l\'intensité à {lambdas[i]} dans vertebre\néchelle logarithmique', fontsize=14)
   

    #plt.figure()
    #plt.plot(SPO2,np.log(funcion[:,10:16,i]))

#==============================================================================
#OBTENTION DES DELTA FUNCTION
deltaFunc = np.zeros([len(SPO2),3,len(ER)])
for i in range (len(ER)):
    for s in range(len(SPO2)):
        for j in range(3):
            deltaFunc[s,j,i] = np.log(funcion[s,i,j*2]/funcion[s,i,j*2+1])

#==============================================================================

#GRAFIQUE DES DELTA OD
fig1, ax = plt.subplots(2,3,figsize=(24,16))
deltaOD = np.zeros([len(SPO2),6,len(ER)])
for i in range (len(ER)):
    for s in range(len(SPO2)):
        for j in range(3):
            deltaOD[s,j,i] = np.log(intensiteV[s,j,0,i]/intensiteV[s,j,1,i])
            deltaOD[s,j+3,i] = np.log(intensiteC[s,j,0,i]/intensiteC[s,j,1,i])

for i, eje in enumerate(ax.flat):
    if i<3:
        eje.plot(SPO2*100, deltaOD[:,i,:],label=ER)
        eje.set_prop_cycle(None)
        eje.set_title(f"▲OD en vertebre avec {lambdas[i]} nm")
    else:
        eje.plot(SPO2*100, deltaFunc[:,i-3,:],label=ER)
        eje.set_prop_cycle(None)
        eje.set_title(f"▲OD en cilindre avec {lambdas[i-3]} nm")
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('▲OD')
    
        
    eje.legend()

X_Dist, Y_SPO2 = np.meshgrid(ER, SPO2)
for i in range(3):
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    fig, ax1 = plt.subplots(subplot_kw={"projection": "3d"})
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, deltaOD[:,i,:], 
                             cmap='viridis', edgecolor='none', alpha=0.9)
    #surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, np.log(intensiteV[:,i,0,:]), 
    #                         cmap='plasma', edgecolor='none', alpha=0.9)
    #surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, np.log(funcion[:,:,i*2+1]), 
    #                         cmap='plasma', edgecolor='none', alpha=0.9)
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('▲OD', fontweight='bold')
    ax1.set_title(f'Evolution d\'équation de l\'intensité à {lambdas[i]} dans vertebre\néchelle logarithmique', fontsize=14)
   

"""    
# Título de toda la figura
fig1.suptitle("▲OD des valeurs obtenues par simulation", fontsize=18)
plt.tight_layout()
distER = np.arange(18,30,0.1)
SPO2_calculemax = np.zeros([7,len(distER),3])#SpO2,distance E-R, longueur d'onde
SPO2_calculemin = np.zeros([7,len(distER),3])#SpO2,distance E-R, longueur d'onde
for i in range(len(distER)):
    for j in range(3):
        #SPO2_calculemax[:,i,j] = (np.log(funcion[:,15,j])-(pspo[0,1,2*j]*distER[i]**2+pspo[1,1,2*j]*distER[i]+pspo[2,1,2*j]))/(pspo[0,0,2*j]*distER[i]**2+pspo[1,0,2*j]*distER[i]+pspo[2,0,2*j])
        #SPO2_calculemin[:,i,j] = (np.log(funcion[:,15,j])-(pspo[0,1,2*j+1]*distER[i]**2+pspo[1,1,2*j+1]*distER[i]+pspo[2,1,2*j+1]))/(pspo[0,0,2*j+1]*distER[i]**2+pspo[1,0,2*j+1]*distER[i]+pspo[2,0,2*j+1])
        SPO2_calculemax[:,i,j] = ((np.log(intensiteC[:,j,0,15])-(pspo[0,1,2*j]*distER[i]**2+pspo[1,1,2*j]*distER[i]+pspo[2,1,2*j]))/(pspo[0,0,2*j]*distER[i]**2+pspo[1,0,2*j]*distER[i]+pspo[2,0,2*j]))
        SPO2_calculemin[:,i,j] = ((np.log(intensiteC[:,j,1,15])-(pspo[0,1,2*j+1]*distER[i]**2+pspo[1,1,2*j+1]*distER[i]+pspo[2,1,2*j+1]))/(pspo[0,0,2*j+1]*distER[i]**2+pspo[1,0,2*j+1]*distER[i]+pspo[2,0,2*j+1]))

X_DistER, Y_SPO2 = np.meshgrid(distER, SPO2)
fig, ax1 = plt.subplots(subplot_kw={"projection": "3d"})
surf1 = ax1.plot_surface(X_DistER,Y_SPO2 * 100, SPO2_calculemax[:,:,0], 
                         cmap='viridis', edgecolor='none', alpha=0.9)
surf1 = ax1.plot_surface(X_DistER,Y_SPO2 * 100, SPO2_calculemin[:,:,0], 
                         cmap='plasma', edgecolor='none', alpha=0.9)
surf1 = ax1.plot_surface(X_DistER,Y_SPO2 * 100, SPO2_calculemax[:,:,1], 
                         cmap='viridis', edgecolor='none', alpha=0.9)
surf1 = ax1.plot_surface(X_DistER,Y_SPO2 * 100, SPO2_calculemin[:,:,1], 
                         cmap='plasma', edgecolor='none', alpha=0.9)
surf1 = ax1.plot_surface(X_DistER,Y_SPO2 * 100, SPO2_calculemax[:,:,2], 
                         cmap='viridis', edgecolor='none', alpha=0.9)
surf1 = ax1.plot_surface(X_DistER,Y_SPO2 * 100, SPO2_calculemin[:,:,2], 
                         cmap='plasma', edgecolor='none', alpha=0.9)

ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
ax1.set_ylabel('SpO2 (%)', fontweight='bold')
ax1.set_zlabel('SpO2 calcule (%)', fontweight='bold')
ax1.set_title(f'Evolution d\'équation de l\'intensité à {lambdas[0]} dans vertebre', fontsize=14)

Erreur = np.zeros(len(distER))
for i in range(len(distER)):
    Erreur[i] = np.sum((SPO2_calculemax[:,i,:]-SPO2_calculemin[:,i,:])**2)

minim = np.argmin(Erreur)
plt.figure()

plt.plot(SPO2*100, SPO2_calculemax[:,minim,0]*100,label='maximale')
plt.plot(SPO2*100, SPO2_calculemin[:,minim,0]*100,label='minimale')
plt.title(f"SPO2 calcule avec {lambdas[1]} nm")

plt.xlabel('SpO2 (%)')
plt.ylabel('SpO2 calcule (%)')
plt.legend()

SPO2_moyenne = (SPO2_calculemax+SPO2_calculemin)/2

erreurCal = np.zeros([len(SPO2),len(distER),3])
for Spo in range(len(SPO2)):
    for i in range(len(distER)):
        erreurCal[Spo,i,0] = (SPO2_moyenne[Spo,i,0]-SPO2_moyenne[Spo,i,1])**2
        erreurCal[Spo,i,1] = (SPO2_moyenne[Spo,i,0]-SPO2_moyenne[Spo,i,2])**2
        erreurCal[Spo,i,2] = (SPO2_moyenne[Spo,i,1]-SPO2_moyenne[Spo,i,2])**2

fig1, ax = plt.subplots(2,3,figsize=(24,16))
for SpO, eje in enumerate(ax.flat):
    for i in range(3):
        eje.plot(distER, SPO2_calculemax[SpO,:,i],label=lambdas[i])
        eje.plot(distER, SPO2_calculemin[SpO,:,i],label=lambdas[i])
        eje.plot(distER, SPO2_moyenne[SpO,:,i],'--',label=lambdas[i])
    eje.plot(distER,Y_SPO2[SpO,:])

    eje.set_xlabel('distance émetteur - récepteur (mm)')
    eje.set_ylabel('SpO2 calcule')
    #eje.set_xlim(23,24.7)
    eje.set_ylim(-0.5,2)
    eje.grid('on')
    eje.set_title(f'Saturation Reelle = {int(SPO2[SpO]*100)} %')
    eje.legend()


archivo_resultados ='CoeficientesFuncion.npz'
np.savez(archivo_resultados, Coeficientes = pspo)
print(f"¡Resultados guardados exitosamente en '{archivo_resultados}'!\n")

imagen = np.zeros([len(SPO2),len(ER),3])
gray = np.zeros([len(SPO2),len(ER)])
for i in range(len(SPO2)):
    for j in range(len(ER)):
        imagen[i,j,0] = (intensiteC[i,0,0,j]/intensiteC[i,1,0,j])#-np.min(intensiteV[i,:,0,j]))/(np.max(intensiteV[i,:,0,j])-np.min(intensiteV[i,:,0,j]))
        imagen[i,j,1] = (intensiteC[i,1,0,j]/intensiteC[i,1,0,j])#-np.min(intensiteV[i,:,0,j]))/(np.max(intensiteV[i,:,0,j])-np.min(intensiteV[i,:,0,j]))
        imagen[i,j,2] = (intensiteC[i,2,0,j]/intensiteC[i,1,0,j])#-np.min(intensiteV[i,:,0,j]))/(np.max(intensiteV[i,:,0,j])-np.min(intensiteV[i,:,0,j]))
        gray[i,j] = np.mean(imagen[i,j,:])
plt.figure()
plt.imshow(imagen)
plt.figure()
plt.imshow(gray,cmap='gray')

imagen3 = np.zeros([len(SPO2)*3,len(ER)*4])
for i in range(len(SPO2)):
    for j in range(len(ER)):
        imagen3[3*i,4*j:4*j+3] = intensiteC[i,:,0,j]/np.max(intensiteC[i,:,0,j])
        imagen3[3*i+1,4*j:4*j+3] = intensiteC[i,:,1,j]/np.max(intensiteC[i,:,1,j])
plt.figure()
plt.imshow(imagen3,cmap = 'gray')
"""