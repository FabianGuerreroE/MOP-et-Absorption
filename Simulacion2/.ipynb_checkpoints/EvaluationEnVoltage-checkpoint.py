# -*- coding: utf-8 -*-
"""
Created on Thu Jul  9 10:28:35 2026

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
        
        try:
            photonsEnMoelle = datos['photonsEnMoelle']
            fotondetectes = datos['fotondetectes']
        except:
            photonsEnMoelle = None
            fotondetectes = None
        
        print("Données chargées! En génerant les desins...\n")
        
    else:
        print(f"Le fichier '{NomFichier}' n'a pas été trouvé!\n")
    return MOPath[:,:,:,0:16],intensite[:,:,:,0:16],photonsEnMoelle,fotondetectes

#==============================================================================
#DEFINITION DES CHARACTÉRISTIQUES DU DIODE ÉMETTEUR ET RÉCEPTEUR
PowerEmission = np.array([6.3,5.2,4.7])#Puissance luminose en mW, l'ordre est 
#[770nm,810nm,850nm]
ReponseVoltage = 248 #mV/(uW/cm**2)
SpectralReponse = np.array([1,0.97,0.93])#Reponse luminose normalisée, l'ordre est 
#[770nm,810nm,850nm]
Aire = np.pi*(0.09)**2#Aire en cm**2 du capteur
#==============================================================================
#  DEFINITION DES CONSTANTES ET SPACES   
SPO2 = np.arange(0.7,1.01,0.05)
eps_810 = 864*SPO2+717.08*(1-SPO2)
Longueur = np.array([2,3,4])
#MOPath = np.zeros([len(SPO2),len(Longueur),2,4])
#intensite = np.zeros([len(SPO2),len(Longueur),2,4])
ER = np.arange(10,26,1)#[10,15,20,25]
lambdas = [770,810,850]
plt.close('all')
#==============================================================================
#  OBTENTION DES INTENSITÉS ET MOP
Fichier = 'Une_couche_100um.npz'#'Fotones_simulation_10_25_ver100um_2.npz'#'resultat_simulation_10_25_ver150nm.npz'#'resultat_simulation_10_25_vertebre.npz'#'resultat_simulation_10_25_vertebre2.npz'
MOPathV,intensiteV,photonsMoelleV,photDetectV = Obtention_MOPetIntensite(Fichier)
Fichier = 'Correccion_cylindre_10_30_1mm.npz'#'Correccion_simulation_10_25_ver100um_2.npz'#'resultat_simulation_10_25_vertebre2.npz'#'resultados_simulacion_10_30_3mm.npz'#'resultados_simulacion_10_30_2mm.npz'#
MOPathC,intensiteC,photonsMoelleC,photDetectC = Obtention_MOPetIntensite(Fichier)
#  MOPath contiens les valeurs de MOP dans un matrice qui varient en function de
# [SPO2,longueur d'onde,systole et diastole,distance entre emmetteur et recepteur]
#  intensite contiens les valeurs de intensie des photons dans un matrice qui 
# varient en function de:
# [SPO2,longueur d'onde,systole et diastole,distance entre emmetteur et recepteur]
Fichier = 'CoeficientesFuncion.npz'
cargar_datos = False
SPO = 
# Verificar si ya existe un archivo con resultados anteriores
if os.path.exists(Fichier):
    print(f"\n[!] Le fichier '{Fichier}' a été trouvé.")
    cargar_datos = True
if cargar_datos:
    print("\nSauvegardant les données...")
    datos = np.load(Fichier)
    CoefExponent =  datos['Coeficientes']
    
    print("Données chargées! En génerant les desins...\n")
    
else:
    print(f"Le fichier '{Fichier}' n'a pas été trouvé!\n")
#==============================================================================
#Graphique photons traversant la moëlle
X_Dist, Y_SPO2 = np.meshgrid(ER, SPO2)
fig = plt.figure(figsize=(16, 7))
for j in range(3):
    
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    ax1 = fig.add_subplot(1, 3, j+1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, photonsMoelleV[:,j,0,:]/photDetectV[:,j,0,:]*100, 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('Percentage des photons (%)', fontweight='bold')
    ax1.set_title(f'Percentage des photons traversant la moëlle\nà {lambdas[j]} nm', fontsize=14)
    
    # ---------------------------------------------------------
    # Ajustar la perspectiva de la cámara (Opcional)
    # elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
    ax1.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125
fig.suptitle('Percentage des photons detectés traversant la moëlle', fontsize=18)
plt.tight_layout()

plt.figure()
plt.plot(ER,np.mean(np.mean(photonsMoelleV[:,:,0,:]/photDetectV[:,:,0,:],axis=0),axis=0)*100)
plt.xlabel('Distance entre émetteur et recepteur (mm)')
plt.ylabel('Percentage des photons (%)')
plt.grid('on')
plt.title('Percentage des photons detectés traversant la moëlle', fontsize=18)

#==============================================================================
#Graphique des MOPs
X_Dist, Y_SPO2 = np.meshgrid(ER, SPO2)
fig = plt.figure(figsize=(16, 7))
for j in range(3):
    
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    ax1 = fig.add_subplot(1, 3, j+1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, (MOPathV[:,j,0,:]+MOPathC[:,j,0,:])/2,
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, MOPathC[:,j,0,:],
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('MOP (mm)', fontweight='bold')
    ax1.set_title(f'MOP à {lambdas[j]} nm', fontsize=14)
    
    # ---------------------------------------------------------
    # Ajustar la perspectiva de la cámara (Opcional)
    # elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
    ax1.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125
fig.suptitle('MOP', fontsize=18)
plt.tight_layout()

plt.figure()
plt.plot(ER,np.mean(np.mean(photonsMoelleV[:,:,0,:]/photDetectV[:,:,0,:],axis=0),axis=0)*100)
plt.xlabel('Distance entre émetteur et recepteur (mm)')
plt.ylabel('Percentage des photons (%)')
plt.grid('on')
plt.title('Percentage des photons detectés traversant la moëlle', fontsize=18)

#==============================================================================
#CALCUL DE LA PUISSANCE DETECTÉ ET LE VOLTAGE GENERÉ
powerDetectV = np.zeros([len(SPO2),3,2,len(ER)])
for i in range(3):
    powerDetectV[:,i,:,:] = intensiteV[:,i,:,:]*PowerEmission[i] # Puissance detectée en
    # mW

VoltageRepV = np.zeros([len(SPO2),3,2,len(ER)])
for i in range(3):
    VoltageRepV[:,i,:,:] = powerDetectV[:,i,:,:]*1e3*SpectralReponse[i]*ReponseVoltage/Aire #Voltage du diode
    #en mV

#VoltageRepV[VoltageRepV>5000]=5000 #Saturation a 5 V.
#==============================================================================
#  GRAFIQUES DES VOLTAGES
fig, ax = plt.subplots(1,3,figsize=(24,16))

for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, VoltageRepV[:,i,1,4:16],label=ER[4:16])
    eje.set_prop_cycle(None)
    eje.plot(SPO2*100, VoltageRepV[:,i,0,4:16],'--')
    eje.set_title(f"Tension en vertebre avec {lambdas[i]} nm")
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('Tension (mV)')
    eje.legend()
# Título de toda la figura
fig.suptitle("Comparaison des voltages detectés avec distances differentes\nSystole en ligne continue et Diastole en ligne puntillé", fontsize=18)
plt.tight_layout()

X_Dist, Y_SPO2 = np.meshgrid(ER, SPO2)
fig = plt.figure(figsize=(16, 7))
for j in range(3):
    ax1 = fig.add_subplot(1, 3, j+1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, np.max(VoltageRepV[:,j,:,:],axis=1), 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('Voltage (mV)', fontweight='bold')
    ax1.set_title(f'Evolution du voltage maximale à {lambdas[j]} nm', fontsize=14)
    
    ax1.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125

plt.tight_layout()
#==============================================================================
# OBTENTION DES VOLTAGES MAXIMAL ET MINIMALE EN ORDRE (MAXIMALE en 0 et MINIMALE
# en 1) Cette procedure est poursimuler d'un meilleur façon ce que l'on peut voir
#dans les données provenant du capteur, car dans les données on ne connaît pas
# si les valeurs ont été acquis pendent la systole ou la diastole.
#==============================================================================
for i in range(len(SPO2)):
    for j in range(len(ER)):
        for l in range(3):
            if (VoltageRepV[i,l,1,j]>VoltageRepV[i,l,0,j]):
                intensite = VoltageRepV[i,l,0,j]
                VoltageRepV[i,l,0,j] = VoltageRepV[i,l,1,j]
                VoltageRepV[i,l,1,j] = intensite
VoltageRepV[:,:,1,:] = VoltageRepV[:,:,0,:]**(59/60)#*0.04)
#==============================================================================
#Obtention des equations de absorption
p = np.zeros([len(SPO2),3,6])
for i in range(len(SPO2)):
    for j in range(3):
        p[i,:,2*j] = np.polyfit(ER[5:16],np.log(VoltageRepV[i,j,0,5:16]),2)
        p[i,:,2*j+1] = np.polyfit(ER[5:16],np.log(VoltageRepV[i,j,1,5:16]),2)
    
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


for i in range(3):
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    fig, ax1 = plt.subplots(subplot_kw={"projection": "3d"})
    surf1 = ax1.plot_surface(X_Dist[:,5:16],Y_SPO2[:,5:16] * 100, funcion[:,5:16,i*2], 
                             cmap='viridis', edgecolor='none', alpha=0.9)
    surf1 = ax1.plot_surface(X_Dist[:,5:16],Y_SPO2[:,5:16] * 100, VoltageRepV[:,i,0,5:16], 
                             cmap='plasma', edgecolor='none', alpha=0.9)
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('Intensité', fontweight='bold')
    ax1.set_title(f'Evolution d\'équation de l\'intensité à {lambdas[i]} dans vertebre\néchelle logarithmique', fontsize=14)
    ax1.view_init(elev=25, azim=55)
#============================================================================== 
#Voltage DC

VoltageDC = (VoltageRepV[:,:,0,:]+VoltageRepV[:,:,1,:])/2
fig = plt.figure(figsize=(16, 7))
for j in range(3):
    
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    ax1 = fig.add_subplot(1, 3, j+1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, VoltageDC[:,j,:], 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('Voltage (mV)', fontweight='bold')
    ax1.set_title(f'Evolution du voltage DC à {lambdas[j]} nm dans vertebre', fontsize=14)
    
    # ---------------------------------------------------------
    # Ajustar la perspectiva de la cámara (Opcional)
    # elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
    ax1.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125

plt.tight_layout()


#  GRAFIQUES DU VOLTAGE DC
fig, ax = plt.subplots(1,3,figsize=(24,16))
lambdas = [770,810,850]
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, VoltageDC[:,i,4:16],label=ER[4:16])
    eje.set_title(f"Tension en vertebre avec {lambdas[i]} nm")
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('Tension (mV)')
    eje.legend()
# Título de toda la figura
fig.suptitle("Comparaison des voltages detectés avec distances differentes", fontsize=18)
plt.tight_layout()

#==============================================================================
#  DELTA OD
# =============================================================================
deltaOD = np.log((VoltageRepV[:,:,0,:])/VoltageDC)
fig = plt.figure(figsize=(16, 7))
for j in range(3):
    
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    ax1 = fig.add_subplot(1, 3, j+1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, deltaOD[:,j,:], 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('Vac/Vdc', fontweight='bold')
    ax1.set_title(f'Evolution du Delta à {lambdas[j]} nm dans vertebre', fontsize=14)
    
    # ---------------------------------------------------------
    # Ajustar la perspectiva de la cámara (Opcional)
    # elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
    ax1.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125

plt.tight_layout()

EpsdHb

R = np.zeros([len(SPO2),3,len(ER)])
R[:,0,:] = deltaOD[:,0,:]/deltaOD[:,1,:]
R[:,1,:] = deltaOD[:,2,:]/deltaOD[:,1,:]
R[:,2,:] = deltaOD[:,2,:]/deltaOD[:,0,:]
Radio = ['Δ770nm/Δ810nm','Δ850nm/Δ810nm','Δ850nm/Δ770nm']
fig = plt.figure(figsize=(16, 7))
for j in range(3):
    
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    ax1 = fig.add_subplot(1, 3, j+1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, R[:,j,:], 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('R', fontweight='bold')
    ax1.set_title(f'Evolution du R du {Radio[j]} dans vertebre', fontsize=14)
    
    # ---------------------------------------------------------
    # Ajustar la perspectiva de la cámara (Opcional)
    # elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
    ax1.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125

fig, ax = plt.subplots(1,3,figsize=(24,16))
lambdas = [770,810,850]
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, R[:,i,:],label=ER)
    eje.set_title(f"R")
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('R')
    eje.legend()
# Título de toda la figura
#fig.suptitle("Comparaison des voltages detectés avec distances differentes", fontsize=18)
plt.tight_layout()
plt.tight_layout()

Rdc = np.zeros([len(SPO2),3,len(ER)])
Rdc[:,0,5:16] = VoltageDC[:,0,5:16]/VoltageDC[:,1,5:16]
Rdc[:,1,5:16] = VoltageDC[:,2,5:16]/VoltageDC[:,1,5:16]
Rdc[:,2,5:16] = Rdc[:,0,5:16]/Rdc[:,1,5:16]
#Rdc[:,2,5:16] = VoltageDC[:,2,5:16]/VoltageDC[:,0,5:16]
fig = plt.figure(figsize=(16, 7))
Radio = ['770nm/810nm','850nm/810nm','850nm/770nm']
for j in range(3):
    
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    ax1 = fig.add_subplot(1, 3, j+1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist[:,5:16],Y_SPO2[:,5:16] * 100, Rdc[:,j,5:16], 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('Vdc1/Vdc2', fontweight='bold')
    ax1.set_title(f'Ratio entre voltages {Radio[j]}', fontsize=14)
    
    # ---------------------------------------------------------
    # Ajustar la perspectiva de la cámara (Opcional)
    # elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
    ax1.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125
fig.suptitle('Evolution du Ratio entre voltages')
plt.tight_layout()

plt.figure()
plt.plot(SPO2,Rdc[:,2,5:16])
"""
Normalise = np.zeros([len(SPO2),3,2,len(ER)])
Normalise[:,0,:,:] = VoltageRepV[:,0,:,:]/VoltageRepV[:,1,:,:]
Normalise[:,1,:,:] = VoltageRepV[:,1,:,:]/VoltageRepV[:,1,:,:]
Normalise[:,2,:,:] = VoltageRepV[:,2,:,:]/VoltageRepV[:,1,:,:]
fig = plt.figure(figsize=(16, 7))
Radio = ['770nm/810nm','810nm/810nm','850nm/810nm']
for j in range(3):
    
    # ---------------------------------------------------------
    # Gráfica 1: Superficie de l'intensité vertebrale
    # ---------------------------------------------------------
    # Añadimos un subplot especificando que es proyección 3D
    ax1 = fig.add_subplot(1, 3, j+1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist[:,5:16],Y_SPO2[:,5:16] * 100, Normalise[:,j,0,5:16], 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('Distance émetteur -récepteur (mm)', fontweight='bold')
    ax1.set_ylabel('SpO2 (%)', fontweight='bold')
    ax1.set_zlabel('V/V(810)', fontweight='bold')
    ax1.set_title(f'Normalisation du voltage de {Radio[j]}', fontsize=14)
    
    # ---------------------------------------------------------
    # Ajustar la perspectiva de la cámara (Opcional)
    # elev = ángulo de elevación (arriba/abajo), azim = rotación horizontal
    ax1.view_init(elev=25, azim=55)#(elev=0, azim=-90)#elev=25, azim=-125
fig.suptitle('Voltage normalisé avec le voltage de 810 nm')
plt.tight_layout()

image = np.zeros([len(SPO2)*2,len(ER)*2])
for i in range(len(SPO2)):
    for j in range(len(ER)):
        image[2*i,2*j] = Normalise[i,0,0,j]/2
        image[2*i+1,2*j] = Normalise[i,2,0,j]/2
        image[2*i,2*j+1] = Normalise[i,0,1,j]/2
        image[2*i+1,2*j+1] = Normalise[i,2,1,j]/2
plt.figure()
plt.imshow(image,cmap='gray')
"""