# -*- coding: utf-8 -*-
"""
Created on Fri Jun 26 11:40:28 2026
Desin des gabarits a differents distances en chargent chaque document avec les 
informations de MOP et intensité
@author: Fabian
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PropietesOptiques import propietes_Optiques,print_Props
import os # Importado para verificar si el archivo existe
SPO2 = np.arange(0.7,1.01,0.05)
Longueur = np.array([1,2,3,4,5])
MOPath = np.zeros([len(SPO2),len(Longueur),2,5])
intensite = np.zeros([len(SPO2),len(Longueur),2,5])
ER = [10,15,20,25,28]
plt.close('all')
for d in range (5):
    distance_ER  = ER[d]
    archivo_resultados = 'resultados_simulacion_'+str(distance_ER)+'mm.npz'
    cargar_datos = False
    
    # Verificar si ya existe un archivo con resultados anteriores
    if os.path.exists(archivo_resultados):
        print(f"\n[!] Se encontró el archivo '{archivo_resultados}'.")
        cargar_datos = True
    if cargar_datos:
        print("\nCargando datos previamente guardados...")
        datos_guardados = np.load(archivo_resultados)
        MOPath[:,:,:,d] = datos_guardados['MOPath']
        intensite[:,:,:,d] = datos_guardados['intensite']
        print("¡Datos cargados exitosamente! Procediendo a generar las gráficas...\n")
        
        """
        # ── Hémoglobine : ε en cm⁻¹·M⁻¹  (Prahl / OMLC)
        # Valeurs aux 5 longueurs d'onde (670, 770, 810, 850, 950 nm)
        # https://omlc.org/spectra/hemoglobin/summary.html
        eps_HbO2 = np.array([294,  650,  864, 1058, 1204])   # cm⁻¹·M⁻¹
        eps_HHb  = np.array([2795.12, 1311.88, 717.08,  691.32,  602.24])   # cm⁻¹·M⁻¹
        Lmeasure = np.zeros([len(SPO2),3])
        Lmeasure[:,0] = R[:,0]*(eps_HbO2[2]+(1/SPO2-1)*eps_HHb[2])/(eps_HbO2[1]+(1/SPO2-1)*eps_HHb[1])
        Lmeasure[:,1] = R[:,1]*(eps_HbO2[3]+(1/SPO2-1)*eps_HHb[3])/(eps_HbO2[2]+(1/SPO2-1)*eps_HHb[2])
        Lmeasure[:,2] = R[:,2]*(eps_HbO2[3]+(1/SPO2-1)*eps_HHb[3])/(eps_HbO2[1]+(1/SPO2-1)*eps_HHb[1])
        plt.figure()
        plt.plot(SPO2*100,Lmeasure[:,0],'b',label='770 nm/810 nm')
        plt.plot(SPO2*100,Lmeasure[:,1],'g',label='810 nm/850 nm')
        plt.plot(SPO2*100,Lmeasure[:,2],'r',label='770 nm/850 nm')
        plt.xlabel('SpO2 (%)')
        plt.ylabel('Ratio Lmeasure')
        plt.title('Ratio L measuré= Lmeasuré1/Lmeasuré2 des valeurs\nobtenues par simulation')
        plt.legend()
        
        plt.figure()
        plt.plot(SPO2*100,MOPath[:,1,0],'b',label='Systole 770 nm')
        plt.plot(SPO2*100,MOPath[:,2,0],'g',label='Systole 810 nm')
        plt.plot(SPO2*100,MOPath[:,3,0],'r',label='Systole 850 nm')
        plt.plot(SPO2*100,MOPath[:,1,1],'--b',label='Diastole 770 nm')
        plt.plot(SPO2*100,MOPath[:,2,1],'--g',label='Diastole 810 nm')
        plt.plot(SPO2*100,MOPath[:,3,1],'--r',label='Diastole 850 nm')
        plt.xlabel('SpO2 (%)')
        plt.ylabel('MOP (mm)')
        plt.title('Distances parcourues para la lumiére durant la \nsystole et la diastole')
        plt.legend()
        
        
        ratioMOP = (MOPath[:,:,0]/MOPath[:,:,1])
        
        plt.figure()
        #plt.plot(SPO2*100,ratioMOP[:,0],'m',label='670 nm')
        plt.plot(SPO2*100,ratioMOP[:,1],'b',label='770 nm')
        plt.plot(SPO2*100,ratioMOP[:,2],'g',label='810 nm')
        plt.plot(SPO2*100,ratioMOP[:,3],'r',label='850 nm')
        #plt.plot(SPO2*100,ratioMOP[:,4],'c',label='950 nm')
        plt.xlabel('SpO2 (%)')
        plt.ylabel('MOP(Systole)/MOP(diastole)')
        plt.title('Ratio entre les distances parcourues para la lumiére durant la \nsystole et la diastole')
        plt.legend()
        
        MOPmed = (MOPath[:,:,0]+MOPath[:,:,1])/2
        plt.figure()
        #plt.plot(SPO2*100,MOPmed[:,0],'m',label='670 nm')
        plt.plot(SPO2*100,MOPmed[:,1],'b',label='770 nm')
        plt.plot(SPO2*100,MOPmed[:,2],'g',label='810 nm')
        plt.plot(SPO2*100,MOPmed[:,3],'r',label='850 nm')
        #plt.plot(SPO2*100,MOPmed[:,4],'c',label='950 nm')
        plt.xlabel('SpO2 (%)')
        plt.ylabel('MOP moyenne (mm)')
        plt.title('Distance moyenne parcourue par la lumiére\n(MOP(Systole)+MOP(diastole))/2')
        plt.legend()
        
        K=np.zeros([len(SPO2),3])
        Km=np.zeros(3)
        K[:,0] = MOPmed[:,1]/MOPmed[:,2]
        K[:,1] = MOPmed[:,2]/MOPmed[:,3]
        K[:,2] = MOPmed[:,1]/MOPmed[:,3]
        Km = np.mean(K,axis=0)
        plt.figure()
        plt.plot(SPO2*100,K[:,0],'b',label='770 nm/810 nm')
        plt.plot(SPO2*100,K[:,1],'g',label='810 nm/850 nm')
        plt.plot(SPO2*100,K[:,2],'r',label='770 nm/850 nm')
        plt.xlabel('SpO2 (%)')
        plt.ylabel('K = MOP(╗1)/MOP(╗2)')
        plt.title('Ratio des distances moyenne parcourues par la lumiére,\nvaleurs obtenues par simulation')
        plt.legend()
        
        SpO2calcule = np.zeros([len(SPO2),3])
        SpO2calcule[:,0] = (Km[0]*eps_HHb[1]-R[:,0]*eps_HHb[2])/(R[:,0]*(eps_HbO2[2]-eps_HHb[2])-Km[0]*(eps_HbO2[1]-eps_HHb[1]))
        SpO2calcule[:,1] = (Km[1]*eps_HHb[2]-R[:,1]*eps_HHb[3])#/(R[:,1]*(eps_HbO2[3]-eps_HHb[3])-Km[1]*(eps_HbO2[2]-eps_HHb[2]))
        SpO2calcule[:,2] = (Km[2]*eps_HHb[1]-R[:,2]*eps_HHb[3])#/(R[:,2]*(eps_HbO2[3]-eps_HHb[3])-Km[2]*(eps_HbO2[1]-eps_HHb[1]))
        plt.figure()
        plt.plot(SPO2*100,SpO2calcule[:,0]*100,'b',label='770 nm/810 nm')
        plt.plot(SPO2*100,SpO2calcule[:,1]*100,'g',label='810 nm/850 nm')
        plt.plot(SPO2*100,SpO2calcule[:,2]*100,'r',label='770 nm/850 nm')
        plt.xlabel('SpO2 (%)')
        plt.ylabel('SpO2 calcule (%)')
        plt.title('Valeurs calculés de SPO2 en utilisant les relations entre 2 longueurs d\'onde')
        plt.legend()
        """
    else:
        print(f"¡No se encontró '{archivo_resultados}'!\n")
#plt.figure()
fig, ax = plt.subplots(2, 3, figsize=(12, 8))
lambdas = [670,770,810,850,950]

for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, intensite[:,i,0,:],label=['10 mm','15 mm','20 mm','25mm','28 mm'])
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


fig1, ax = plt.subplots(1,3, figsize=(24, 6))
deltaOD = np.zeros([len(SPO2),5,5])
for i in range (5):
    if intensite[0,1,1,i]>intensite[0,1,0,i]:
        deltaOD[:,1,i] = np.log(intensite[:,1,1,i]/intensite[:,1,0,i])
    else : 
        deltaOD[:,1,i] = np.log(intensite[:,1,0,i]/intensite[:,1,1,i])
    if intensite[0,2,1,i]>intensite[0,2,0,i]:
        deltaOD[:,2,i] = np.log(intensite[:,2,1,i]/intensite[:,2,0,i])
    else : 
        deltaOD[:,2,i] = np.log(intensite[:,2,0,i]/intensite[:,2,1,i])
    if intensite[0,3,1,i]>intensite[0,3,0,i]:
        deltaOD[:,3,i] = np.log(intensite[:,3,1,i]/intensite[:,3,0,i])
    else : 
        deltaOD[:,3,i] = np.log(intensite[:,3,0,i]/intensite[:,3,1,i])

for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, deltaOD[:,i+1,:],label=['10 mm','15 mm','20 mm','25mm','28 mm'])
    eje.set_prop_cycle(None)
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('▲OD')
    eje.set_title(f"▲OD avec {lambdas[i+1]} nm")
    eje.legend()
    
# Título de toda la figura
fig1.suptitle("▲OD des valeurs obtenues par simulation", fontsize=18)
plt.tight_layout()

R =np.zeros([len(SPO2),3,5])
R[:,0,:] = deltaOD[:,1,:]/deltaOD[:,2,:]
R[:,1,:] = deltaOD[:,2,:]/deltaOD[:,3,:]
R[:,2,:] = deltaOD[:,1,:]/deltaOD[:,3,:]
fig2, ax = plt.subplots(1,3, figsize=(24, 6))
ratio = ["770nm/810nm","810nm/850nm","770nm/850nm"]
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, R[:,i,:]-np.min(R[:,i,:],axis=0),label=['10 mm','15 mm','20 mm','25mm','28 mm'])
    eje.set_prop_cycle(None)
    eje.set_xlabel('SpO2 (%)')
    eje.set_ylabel('R')
    eje.set_title(f"R avec {ratio[i]}")
    eje.legend()
    
# Título de toda la figura
fig2.suptitle("R = ▲OD1/▲OD2 des valeurs obtenues par simulation", fontsize=18)
plt.tight_layout()

fig3, ax = plt.subplots(1,3, figsize=(24, 6))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100, MOPath[:,i+1,0,:],label=['10 mm','15 mm','20 mm','25mm','28 mm'])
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

K = np.zeros([len(SPO2),3,2,5])
K[:,0,:] = MOPath[:,1,:,:]/MOPath[:,2,:,:]
K[:,1,:] = MOPath[:,2,:,:]/MOPath[:,3,:,:]
K[:,2,:] = MOPath[:,1,:,:]/MOPath[:,3,:,:]
fig4, ax = plt.subplots(1,3, figsize=(24, 6))
for i, eje in enumerate(ax.flat):
    eje.plot(SPO2*100,K[:,i,0,:],label=['10 mm','15 mm','20 mm','25mm','28 mm'])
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
plt.plot(SPO2*100,Rr,label=['10 mm','15 mm','20 mm','25mm','28 mm'])
plt.legend()