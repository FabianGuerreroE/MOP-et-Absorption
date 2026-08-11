# -*- coding: utf-8 -*-
"""
Created on Thu Jun 25 13:17:58 2026
Obtention des gabarits qui montrent les valeurs de MOP, intensité, R, pour une seule 
distance entre Emetteur et recepteur
@author: Fabian
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PropietesOptiques import propietes_Optiques,print_Props
import os # Importado para verificar si el archivo existe

distance_ER = 20

SPO2 = np.arange(0.7,1.01,0.05)
archivo_resultados = 'resultados_simulacion_'+str(distance_ER)+'mm.npz'
cargar_datos = False
Longueur = np.array([1,2,3,4,5])

# Verificar si ya existe un archivo con resultados anteriores
if os.path.exists(archivo_resultados):
    print(f"\n[!] Se encontró el archivo '{archivo_resultados}'.")
    cargar_datos = True
if cargar_datos:
    print("\nCargando datos previamente guardados...")
    datos_guardados = np.load(archivo_resultados)
    MOPath = datos_guardados['MOPath']
    intensite = datos_guardados['intensite']/1e6
    print("¡Datos cargados exitosamente! Procediendo a generar las gráficas...\n")
    Lanalitique = np.zeros([len(SPO2),len(Longueur),2])
    for L in Longueur:
        for S in range(len(SPO2)):
            for p in range(2):
                if p == 0:
                    phase = 'S'
                else:
                    phase='D'
                Ct = 145 #g/L
                
                Coefficients = propietes_Optiques(phase,SPO2[S], Ct, L)
                #print_Props(Coefficients,sO2,L)
                propmoyenne = np.mean(Coefficients,axis=0)
                Lanalitique[S,L-1,p] = distance_ER**2*3/2*(1-propmoyenne[2])*propmoyenne[1]/(distance_ER*np.sqrt(3*propmoyenne[0]+(1-propmoyenne[2])*propmoyenne[1])+1)
    
    plt.close('all')
    plt.figure()
    plt.plot(SPO2*100,intensite[:,1,0],'b',label='systole 770nm')
    plt.plot(SPO2*100,intensite[:,1,1],'--b',label='diastole 770nm')
    plt.plot(SPO2*100,intensite[:,2,0],'g',label='systole 810nm')
    plt.plot(SPO2*100,intensite[:,2,1],'--g',label='diastole 810nm')
    plt.plot(SPO2*100,intensite[:,3,0],'r',label='systole 850nm')
    plt.plot(SPO2*100,intensite[:,3,1],'--r',label='diastole 850nm')
    plt.xlabel('SpO2 (%)')
    plt.ylabel('intensité')
    plt.title('intensité des fotons')
    plt.legend()
    
    deltaOD = np.zeros([len(SPO2),5])
    if intensite[0,1,1]>intensite[0,1,0]:
        deltaOD[:,1] = np.log(intensite[:,1,1]/intensite[:,1,0])
    else : 
        deltaOD[:,1] = np.log(intensite[:,1,0]/intensite[:,1,1])
    if intensite[0,2,1]>intensite[0,2,0]:
        deltaOD[:,2] = np.log(intensite[:,2,1]/intensite[:,2,0])
    else : 
        deltaOD[:,2] = np.log(intensite[:,2,0]/intensite[:,2,1])
    if intensite[0,3,1]>intensite[0,3,0]:
        deltaOD[:,3] = np.log(intensite[:,3,1]/intensite[:,3,0])
    else : 
        deltaOD[:,3] = np.log(intensite[:,3,0]/intensite[:,3,1])
    plt.figure()
    plt.plot(SPO2*100,deltaOD[:,1],'b',label='770 nm')
    plt.plot(SPO2*100,deltaOD[:,2],'g',label='810 nm')
    plt.plot(SPO2*100,deltaOD[:,3],'r',label='850 nm')
    plt.xlabel('SpO2 (%)')
    plt.ylabel('▲OD')
    plt.title('▲OD des valeurs obtenues par simulation')
    plt.legend()
    
    R =np.zeros([len(SPO2),3])
    R[:,0] = deltaOD[:,1]/deltaOD[:,2]
    R[:,1] = deltaOD[:,2]/deltaOD[:,3]
    R[:,2] = deltaOD[:,1]/deltaOD[:,3]
    Rprom = np.zeros(len(SPO2))
    for i in range(len(SPO2)):
        Rprom[i] = (np.max(R[i,:])/np.min(R[i,:]))*np.mean(R[i,:])
    plt.figure()
    plt.plot(SPO2*100,R[:,0],'b',label='770 nm/810 nm')
    plt.plot(SPO2*100,R[:,1],'g',label='810 nm/850 nm')
    plt.plot(SPO2*100,R[:,2],'r',label='770 nm/850 nm')
    plt.plot(SPO2*100,Rprom,'m',label='Moyenne')
    plt.xlabel('SpO2 (%)')
    plt.ylabel('R')
    plt.title('R = ▲OD1/▲OD2 des valeurs obtenues par simulation')
    plt.legend()
    
    Lmoy = np.zeros([len(SPO2),3])
    Lmoy[:,0] = Lanalitique[:,1,1]/Lanalitique[:,2,1]
    Lmoy[:,1] = Lanalitique[:,2,1]/Lanalitique[:,3,1]
    Lmoy[:,2] = Lanalitique[:,1,1]/Lanalitique[:,3,1]
    plt.figure()
    plt.plot(SPO2*100,Lmoy[:,0],'b',label='770 nm/810 nm')
    plt.plot(SPO2*100,Lmoy[:,1],'g',label='810 nm/850 nm')
    plt.plot(SPO2*100,Lmoy[:,2],'r',label='770 nm/850 nm')
    plt.xlabel('SpO2 (%)')
    plt.ylabel('Ratio L')
    plt.title('Ratio L= Lanalitique1/Lanalitique2 des valeurs\nobtenues par simulation')
    plt.legend()
    
    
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
    
    erreur = np.zeros([len(SPO2),len(SPO2)])
    for i in range(len(SPO2)):
        for j in range(len(SPO2)):
            er = 0
            for k in range(3):
                er = er + (Lmeasure[i,k]-Lmoy[j,k])**2
            erreur[i,j] = er
    
    argSPO2 = np.argmin(erreur,axis=1)
    SPOcalcule = SPO2[argSPO2]
    plt.figure()
    plt.plot(SPO2*100,SPOcalcule*100,'b')
    
    plt.figure()
    plt.plot(SPO2*100,MOPath[:,1,0],'b',label='Systole 770 nm')
    plt.plot(SPO2*100,MOPath[:,2,0],'g',label='Systole 810 nm')
    plt.plot(SPO2*100,MOPath[:,3,0],'r',label='Systole 850 nm')
    plt.plot(SPO2*100,MOPath[:,1,1],'--b',label='Diastole 770 nm')
    plt.plot(SPO2*100,MOPath[:,2,1],'--g',label='Diastole 810 nm')
    plt.plot(SPO2*100,MOPath[:,3,1],'--r',label='Diastole 850 nm')
    #plt.plot(SPO2*100,ratioMOP[:,4],'c',label='950 nm')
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
    SpO2calcule[:,1] = (Km[1]*eps_HHb[2]-R[:,1]*eps_HHb[3])/(R[:,1]*(eps_HbO2[3]-eps_HHb[3])-Km[1]*(eps_HbO2[2]-eps_HHb[2]))
    SpO2calcule[:,2] = (Km[2]*eps_HHb[1]-R[:,2]*eps_HHb[3])/(R[:,2]*(eps_HbO2[3]-eps_HHb[3])-Km[2]*(eps_HbO2[1]-eps_HHb[1]))
    plt.figure()
    plt.plot(SPO2*100,SpO2calcule[:,0]*100,'b',label='770 nm/810 nm')
    plt.plot(SPO2*100,SpO2calcule[:,1]*100,'g',label='810 nm/850 nm')
    plt.plot(SPO2*100,SpO2calcule[:,2]*100,'r',label='770 nm/850 nm')
    plt.xlabel('SpO2 (%)')
    plt.ylabel('SpO2 calcule (%)')
    plt.title('Valeurs calculés de SPO2 en utilisant les relations entre 2 longueurs d\'onde')
    plt.legend()
else:
    print(f"¡No se encontró '{archivo_resultados}'!\n")