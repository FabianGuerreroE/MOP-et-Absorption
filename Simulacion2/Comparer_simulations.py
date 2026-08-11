# -*- coding: utf-8 -*-
"""
Created on Tue Jun 30 14:11:35 2026

@author: Segula
"""

import numpy as np
import matplotlib.pyplot as plt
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
    
Fichier = 'resultados_simulacion_10_30_3mm.npz'#'resultat_simulation_10_25_ver150nm.npz'#'resultat_simulation_10_25_vertebre.npz'#'resultat_simulation_10_25_vertebre2.npz'
MOPathV,intensiteV = Obtention_MOPetIntensite(Fichier)
Fichier = 'resultados_simulacion_10_30_2mm.npz'#'resultat_simulation_10_25_ver100um.npz'
MOPathC,intensiteC = Obtention_MOPetIntensite(Fichier)

#==============================================================================
#  GRAFIQUES DES INTENSITÉS
fig, ax = plt.subplots(2,3,figsize=(24,16))
lambdas = [770,810,850]

for i, eje in enumerate(ax.flat):
    if i<3:
        eje.plot(SPO2*100, intensiteV[:,i,0,:],label=ER)
        eje.set_prop_cycle(None)
        eje.plot(SPO2*100, intensiteV[:,i,1,:],'--')
        eje.set_title(f"Intensités en vertebre detectes avec {lambdas[i]} nm")
    else:
        eje.plot(SPO2*100, intensiteC[:,i-3,0,:],label=ER)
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
#GRAFIQUE DES DELTA OD
fig1, ax = plt.subplots(2,3,figsize=(24,16))
deltaOD = np.zeros([len(SPO2),6,len(ER)])
for i in range (len(ER)):
    for s in range(len(SPO2)):
        for j in range(6):
            if j<3:
                if intensiteV[s,j,1,i]>intensiteV[s,j,0,i]:
                    deltaOD[s,j,i] = np.log(intensiteV[s,j,1,i]/intensiteV[s,j,0,i])
                else : 
                    deltaOD[s,j,i] = np.log(intensiteV[s,j,0,i]/intensiteV[s,j,1,i])
            else:
                if intensiteC[s,j-3,1,i]>intensiteC[s,j-3,0,i]:
                    deltaOD[s,j,i] = np.log(intensiteC[s,j-3,1,i]/intensiteC[s,j-3,0,i])
                else : 
                    deltaOD[s,j,i] = np.log(intensiteC[s,j-3,0,i]/intensiteC[s,j-3,1,i])

for i, eje in enumerate(ax.flat):
    if i<3:
        eje.plot(SPO2*100, deltaOD[:,i,10:16],label=ER[10:16])
        eje.set_prop_cycle(None)
        eje.set_title(f"▲OD en vertebre avec {lambdas[i]} nm")
    else:
        eje.plot(SPO2*100, deltaOD[:,i,10:16],label=ER[10:16])
        eje.set_prop_cycle(None)
        eje.set_title(f"▲OD en cilindre avec {lambdas[i-3]} nm")
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('▲OD')
    
        
    eje.legend()
    
# Título de toda la figura
fig1.suptitle("▲OD des valeurs obtenues par simulation", fontsize=18)
plt.tight_layout()

#==============================================================================
#GRAFIQUE DES MOP
fig2, ax = plt.subplots(2,3, figsize=(24, 16))
for i, eje in enumerate(ax.flat):
    if i<3:
        eje.plot(SPO2*100,MOPathV[:,i,0,10:16],label=ER[10:16])
        eje.set_prop_cycle(None)
        eje.plot(SPO2*100, MOPathV[:,i,1,10:16],'--')
        eje.set_xlabel('SpO2 (%)')
        eje.set_ylabel('MOP (mm)')
        eje.set_title(f"MOP avec {lambdas[i]} nm")
    else:
        eje.plot(SPO2*100,MOPathC[:,i-3,0,10:16],label=ER[10:16])
        eje.set_prop_cycle(None)
        eje.plot(SPO2*100, MOPathC[:,i-3,1,10:16],'--')
        eje.set_xlabel('SpO2 (%)')
        eje.set_ylabel('MOP (mm)')
        eje.set_title(f"MOP avec {lambdas[i-3]} nm")
    eje.legend()
    
K = np.zeros([len(SPO2),2,2,len(ER)])
K[:,0,:,:] = MOPathV[:,1,:,:]/MOPathV[:,2,:,:]
K[:,1,:,:] = MOPathC[:,1,:,:]/MOPathC[:,2,:,:]
fig4, ax = plt.subplots(1,2, figsize=(24, 16))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100,K[:,i,0,10:16],label=ER[10:16])
    eje.set_prop_cycle(None)
    eje.plot(SPO2*100, K[:,i,1,10:16],'--')
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('K')
    eje.set_title("K")
    eje.legend()

#==============================================================================
R = np.zeros([len(SPO2),2,len(ER)])
R[:,0,:] = deltaOD[:,0,:]/deltaOD[:,2,:]
R[:,1,:] = deltaOD[:,3,:]/deltaOD[:,5,:]
fig5, ax = plt.subplots(1,2, figsize=(24, 16))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100,R[:,i,10:16],label=ER[10:16])
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('R')
    eje.set_title("R = OD770/OD850")
    eje.legend()

#==============================================================================
#OBTENTION DE K MOYENNE
Km = np.zeros([len(SPO2),2,len(ER)])
Km[:,0,:] = (K[:,0,0,:]+K[:,0,1,:])/2
Km[:,1,:] = (K[:,1,0,:]+K[:,1,1,:])/2
fig5, ax = plt.subplots(1,2, figsize=(24, 16))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100,Km[:,i,10:16],label=ER[10:16])
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('K')
    eje.set_title("K")
    eje.legend()

#==============================================================================
#OBTENTION DE SPO2 en utilissant Km et R. Equation en page 23
# ── Hémoglobine : ε en cm⁻¹·M⁻¹  (Prahl / OMLC)
# Valeurs aux 5 longueurs d'onde (770, 810, 850 nm)
# https://omlc.org/spectra/hemoglobin/summary.html
eps_HbO2 = np.array([650,  864, 1058])   # cm⁻¹·M⁻¹
eps_HHb  = np.array([1311.88, 717.08,  691.32])   # cm⁻¹·M⁻¹
SPO2calcule = np.zeros([len(SPO2),2,len(ER)])
SPO2calcule[:,0,:] = (eps_HHb[0]+eps_HHb[2]*R[:,0,:]/Km[:,0,:])/(R[:,0,:]/Km[:,0,:]*(eps_HbO2[2]-eps_HHb[2])+(eps_HHb[0]-eps_HbO2[0]))
SPO2calcule[:,1,:] = (eps_HHb[0]+eps_HHb[2]*R[:,1,:]/Km[:,1,:])/(R[:,1,:]/Km[:,1,:]*(eps_HbO2[2]-eps_HHb[2])+(eps_HHb[0]-eps_HbO2[0]))
fig6, ax = plt.subplots(1,2, figsize=(24, 16))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100,SPO2calcule[:,i,10:16]*100,label=ER[10:16])
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('SpO2 calculé (%)')
    eje.set_title("SpO2")
    eje.legend()
    
#==============================================================================
#OBTENTION DE SPO2 en utilissant ▲P et R. Equation en page 24
#Nous supossons que ▲P est variable avec la saturation d'oxigene et la distance
dP = np.zeros([len(SPO2),6,len(ER)])
alfa = 59/60
for i in range (len(ER)):
    for s in range(len(SPO2)):
        for j in range(6):
            if j<3:
                if intensiteV[s,j,1,i]>intensiteV[s,j,0,i]:
                    dP[s,j,i] = MOPathV[s,j,1,i]-alfa*MOPathV[s,j,0,i]
                else: 
                    dP[s,j,i] = MOPathV[s,j,0,i]-alfa*MOPathV[s,j,1,i]
            else:
                if intensiteC[s,j-3,1,i]>intensiteC[s,j-3,0,i]:
                    dP[s,j,i] = MOPathC[s,j-3,1,i]-alfa*MOPathC[s,j-3,0,i]
                else : 
                    dP[s,j,i] = MOPathC[s,j-3,0,i]-alfa*MOPathC[s,j-3,1,i]
fig7, ax = plt.subplots(2,3, figsize=(24, 16))
for i, eje in enumerate(ax.flat):
    if i<3:
        eje.plot(SPO2*100, dP[:,i,10:16],label=ER[10:16])
        eje.set_prop_cycle(None)
        eje.set_title(f"▲P en vertebre avec {lambdas[i]} nm")
    else:
        eje.plot(SPO2*100, dP[:,i,10:16],label=ER[10:16])
        eje.set_prop_cycle(None)
        eje.set_title(f"▲P en cilindre avec {lambdas[i-3]} nm")
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('▲P')
    eje.legend()
    
Km = np.zeros([len(SPO2),2,len(ER)])
Km[:,0,:] = dP[:,0,:]/dP[:,2,:]
Km[:,1,:] = dP[:,3,:]/dP[:,5,:]
fig8, ax = plt.subplots(1,2, figsize=(24, 16))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100,Km[:,i,10:16],label=ER[10:16])
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('K▲P')
    eje.set_title("K▲P")
    eje.legend()
    
SPO2calcule[:,0,:] = (eps_HHb[0]+eps_HHb[2]*R[:,0,:]/Km[:,0,:])/(R[:,0,:]/Km[:,0,:]*(eps_HbO2[2]-eps_HHb[2])+(eps_HHb[0]-eps_HbO2[0]))
SPO2calcule[:,1,:] = (eps_HHb[0]+eps_HHb[2]*R[:,1,:]/Km[:,1,:])/(R[:,1,:]/Km[:,1,:]*(eps_HbO2[2]-eps_HHb[2])+(eps_HHb[0]-eps_HbO2[0]))
fig9, ax = plt.subplots(1,2, figsize=(24, 16))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100,SPO2calcule[:,i,10:16]*100,label=ER[10:16])
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('SpO2 calculé (%)')
    eje.set_title("SpO2")
    eje.legend()

variabilite = np.zeros([len(ER),6])
for i in range(len(ER)):
    for j in range(6):
        variabilite[i,j] = np.average(deltaOD[:,j,i])#np.max(deltaOD[:,j,i])-np.min(deltaOD[:,j,i])
        
fig9, ax = plt.subplots(1,2, figsize=(24, 16))
for i, eje in enumerate(ax.flat):
    eje.plot(ER,variabilite[:,i*3:i*3+3],label = ['770 ','810','850 '])
    eje.set_xlabel('Distance emmetteur-Recepteur (mm)')
    eje.set_ylabel('Variation de ▲OD')
    #eje.set_title("SpO2")
    eje.legend()

#==============================================================================
#CALCUL DE LA RELATION DE DELTA OD (770 OU 850) AVEC DELTA od (810)
R810 = np.zeros([len(SPO2),4,len(ER)])
R810[:,0,:] = deltaOD[:,0,:]/deltaOD[:,1,:]
R810[:,1,:] = deltaOD[:,2,:]/deltaOD[:,1,:]
R810[:,2,:] = deltaOD[:,3,:]/deltaOD[:,4,:]
R810[:,3,:] = deltaOD[:,5,:]/deltaOD[:,4,:]
fig10, ax = plt.subplots(2,2, figsize=(24, 16))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100,R810[:,i,11:15],label=ER[11:15])
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('R810')
    eje.set_title("Relation entre deltaOD et 810 mm")
    eje.legend()

#==============================================================================
#REVISION DES MUA = EPS*CONCENTRATION, EN CONSIDERANT DES DIFERENTS MOP ET DELTA
#ABSORPTIONS LE COEFICIENT MUA DEVRAIT ÊTRE CONSTANT POUR CHAQUE SPO2

mua = np.log(deltaOD[:,3:6,:])*2/(MOPathC[:,:,0,:]+MOPathC[:,:,1,:])
fig11, ax = plt.subplots(1,3, figsize=(24, 16))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100,mua[:,i,10:16],label=ER[10:16])
    eje.set_prop_cycle(None)
    #eje.plot(SPO2*100, mua[:,i,1,10:16],'--')
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('mu_a (1/cm)')
    eje.set_title(f"Mu_a avec {lambdas[i]} nm")
    eje.legend()