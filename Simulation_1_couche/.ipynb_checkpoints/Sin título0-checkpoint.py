# -*- coding: utf-8 -*-
"""
Created on Tue Aug 25 14:16:33 2026

@author: Segula
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
#import matplotlib.patches as mpatches
#from PropietesOptiques import propietes_Optiques
import os
def Obtention_MOPetIntensite(NomFichier):
    cargar_datos = False
    if os.path.exists(NomFichier):
        cargar_datos = True
    if cargar_datos:
        datos = np.load(NomFichier)
        MOPath = datos['MOPath']
        intensite = datos['intensite']
        
        try:
            photonsEnMoelle = datos['photonsEnMoelle']
            fotondetectes = datos['fotondetectes']
        except:
            photonsEnMoelle = None
            fotondetectes = None
    else:
        print(f"Le fichier '{NomFichier}' n'a pas été trouvé!\n")
    return MOPath,intensite,photonsEnMoelle,fotondetectes
#==============================================================================
#  DEFINITION DES CONSTANTES ET SPACES
Longueur = np.array([2,3,4])#étiquettes pour les longueurs d'onde utilisées, 2->770 nm, 3->810nm et 4->850 nm
d_ER = np.arange(10,26,0.5)#Distances entre l'émetteur et récepteur en mm
lambdas = [770,810,850]#Longueur d'onde en nm
plt.close('all')
# Propietes optiques [mu_a, mu_s, g, n] par longeur d'onde :
PO = np.array([
    [ 0.02114286,15.05714286,0.88571429,1.43214286],#770nm
    [0.02228571,13.74428571,0.88714286,1.43214286],#810nm
    [0.03,12.60142857,0.88857143,1.43214286]#850nm
    ])
#==============================================================================
#  OBTENTION DES INTENSITÉS ET MOP
Fichier = 'Sans_Sang_50um_1.npz'#'Sans_Sang_200um_1.npz'#Nom du fichier contenant la simulation
MOPath,intensite,photonsMoelle,photDetect = Obtention_MOPetIntensite(Fichier)
#  MOPath contiens les valeurs de MOP dans un matrice qui varient en function de
# [longueur d'onde,distance entre emmetteur et recepteur]
#  intensite contiens les valeurs de intensie des photons dans un matrice qui 
# varient en function de:
# [longueur d'onde,distance entre emmetteur et recepteur]
plt.figure()
colors = ['royalblue','darkorange','green']
for i in range(3):
    plt.plot(d_ER,MOPath[i,:],colors[i], label=lambdas[i])

coeffER = np.zeros([2,3]) #Coefficients de la régression lineaire
MOPapproch = np.zeros([3,len(d_ER)])
for i in range(3):
    coeffER[:,i] = np.polyfit(d_ER,MOPath[i],1) #Régression lineaire
    MOPapproch[i,:] = coeffER[0,i]*d_ER+coeffER[1,i]
for i in range(3):
    plt.plot(d_ER,MOPapproch[i,:],'--',color = colors[i])
plt.xlabel('$d_{ER}$ (mm)')
plt.ylabel('MOP (mm)')
plt.title('Evolution de MOP en fonction de la distance\nentre l\'émetteur et le récepteur')
plt.legend()
#=========================================================================================
plt.figure()
for i in range(3):
    plt.plot(d_ER,intensite[i,:],label=lambdas[i])
plt.legend()
plt.xlabel('$d_{ER}$ (mm)')
plt.ylabel('Intensité normalisée ($I_{sortie} / I_{émise}$)')
plt.title('Évolution de l\'intensité en fonction de la distance\nentre l\'émetteur et le récepteur')
plt.figure()
for i in range(3):
    plt.plot(d_ER[12:33],intensite[i,12:33],label=lambdas[i])
plt.legend()
plt.xlabel('$d_{ER}$ (mm)')
plt.ylabel('Intensité normalisée ($I_{sortie} / I_{émise}$)')
plt.title('Évolution de l\'intensité en fonction de la distance\nentre l\'émetteur et le récepteur')

#PO est la matrice qui contient les propiétés optiques [mu_a,mu_s,g,n]
mu_t_attendue = PO[:,0]+(1-PO[:,2])*PO[:,1]
print(f'Les valeurs de µt sont: \n{mu_t_attendue}')
mueff_attendue = np.sqrt(3*PO[:,0]*(PO[:,0]+(1-PO[:,2])*PO[:,1]))
print(f'Les valeurs de µeff sont: \n{mueff_attendue}')

#PO est la matrice qui contient les propiétés optiques [mu_a,mu_s,g,n]
a = PO[:,1]/(PO[:,1]*(1-PO[:,2])+PO[:,0])#
z0 = 1/(PO[:,1])#*(1-PO[:,2]))#np.zeros(3)#
Reff = -1.440*PO[:,3]**(-2)+0.710*PO[:,3]**(-1)+0.668+0.0636*PO[:,3]
print(Reff)
R_i = 1#(1+Reff)/(1-Reff)
z_b = 2*R_i/(3*(PO[:,1]*(1-PO[:,2])))#+PO[:,0]))
r1 = np.zeros([len(d_ER),3])
r2 = np.zeros([len(d_ER),3])
Rcw = np.zeros([len(d_ER),3])
I_attendue = np.zeros([len(d_ER),3])
for i in range(3):
    r1[:,i] = np.sqrt(z0[i]**2+d_ER**2)
    r2[:,i] = np.sqrt(d_ER**2+(z0[i]+2*z_b[i])**2)
    Rcw[:,i] = a[i]/(4*np.pi)*(z0[i]*(mueff_attendue[i]+1/r1[:,i])*np.exp(-r1[:,i]*mueff_attendue[i])/(r1[:,i]**2)+(2*z_b[i]+z0[i])*(mueff_attendue[i]+1/r2[:,i])*(np.exp(-r2[:,i]*mueff_attendue[i])/(r2[:,i]**2)))
    I_attendue[:,i] = np.exp(-mu_t_attendue[i]*(d_ER))
fig = plt.figure(figsize=(16,7))
legende = ['Simulation 770nm','Simulation 810nm','Simulation 850nm','Équation 4 770nm','Équation 4 810nm','Équation 4 850nm','Beer-Lambert 770nm','Beer-Lambert 810nm','Beer-Lambert 850nm']
ax1 = fig.add_subplot(1, 2, 1)
for i in range(3):
    ax1.plot(d_ER,intensite[i,:],color = colors[i],label=legende[i])
    ax1.plot(d_ER,Rcw[:,i],'--',color = colors[i],label=legende[i+3])
    ax1.plot(d_ER,I_attendue[:,i],'-.',color = colors[i],label=legende[i+6])
ax1.set_xlabel('$d_{ER}$ (mm)')
ax1.set_ylabel('I (Isortie/Iemisée)')
ax1.set_title('Evolution de l\'intensité en fonction la distance\nentre l\'émetteur et le récepteur')
ax1.legend()
ax1 = fig.add_subplot(1, 2, 2)
for i in range(3):
    ax1.plot(d_ER,intensite[i,:],color = colors[i],label=legende[i])
    ax1.plot(d_ER,Rcw[:,i],'--',color = colors[i],label=legende[i+3])
    ax1.plot(d_ER,I_attendue[:,i],'-.',color = colors[i],label=legende[i+6])
ax1.set_xlabel('$d_{ER}$ (mm)')
ax1.set_ylabel('I (Isortie/Iemisée)')
ax1.set_ylim(0,6e-7)
ax1.set_title('Evolution de l\'intensité calculée par\n la loi de Beer Lambert en fonction la distance\nentre l\'émetteur et le récepteur')
ax1.legend()

MuTot =  np.ones([len(d_ER),3])*mu_t_attendue#µt de Beer Lambert
MuEff = np.ones([len(d_ER),3])*mueff_attendue#µeff de Beer Lambert
Mu_t_R = np.zeros([len(d_ER),3])#µt équation de réflectance
Mu_eff_R = np.zeros([len(d_ER),3])#µeff équation de réflectance
A = -np.log(intensite)
for i in range(3):
    Mu_t_R[:,i] = -np.log(Rcw[:,i])/MOPath[i,:] #Mu_t du valeur de reflectivité obtenue à partir de l'équation 4
    Mu_eff_R[:,i] = -np.log(Rcw[:,i])/d_ER #Mu_eff du valeur de reflectivité obtenue à partir de l'équation 4

mu_t = A/MOPath
fig = plt.figure(figsize=(16,7))
ax1 = fig.add_subplot(1, 2, 1)
for i in range(3):
    ax1.plot(d_ER,mu_t[i,:],color=colors[i], label=legende[i])
    ax1.plot(d_ER,Mu_t_R[:,i],'--',color=colors[i], label=legende[i+3])
    ax1.plot(d_ER,MuTot[:,i],'-.',color=colors[i], label=legende[i+6])
    
ax1.set_xlabel('$d_{ER}$[mm]')
ax1.set_ylabel('$µ_t$ [1/mm]')
ax1.set_title('Evolution du coefficient d\'attenuation totale contre la distance\nentre émetteur et récepteur')
ax1.legend()

ax1 = fig.add_subplot(1, 2, 2)
for i in range(3):
    ax1.plot(d_ER,mu_t[i,:],color=colors[i], label=legende[i])
    ax1.plot(d_ER,Mu_t_R[:,i],'--',color=colors[i], label=legende[i+3])
ax1.set_xlabel('$d_{ER}$[mm]')
ax1.set_ylabel('$µ_t$ [1/mm]')
ax1.set_title('Evolution du coefficient d\'attenuation totale contre la distance\nentre émetteur et récepteur')
ax1.legend()

mu_eff = A/d_ER
plt.figure()
for i in range(3):
    plt.plot(d_ER,mu_eff[i,:],color=colors[i], label=legende[i])
    plt.plot(d_ER,MuEff[:,i],'-.',color=colors[i], label=legende[i+6])
    plt.plot(d_ER,Mu_eff_R[:,i],'--',color=colors[i], label=legende[i+3])
plt.xlabel('$d_{ER}$[mm]')
plt.ylabel('$µ_{eff}$ [1/mm]')
plt.title('Evolution du coefficient d\'attenuation effective contre la distance\nentre émetteur et récepteur')
plt.legend()

#==============================================================================

#Premièrement on va obtenir les µa
from PropietesCouche import propietes_1Couche
mu_a_t = np.zeros([7,3])
mu_s_t = PO[:,1]
Saturation = np.arange(0.7,1,0.05)
Ct = 145
for i in range(7):
    for j in range(3):
        Coefficients = propietes_1Couche('S',Saturation[i], Ct, j+2)
        mu_a_t[i,j] = Coefficients[1,0]
longueur = ['770 nm','810 nm','850 nm']
plt.figure()
plt.plot(Saturation*100,mu_a_t,label = longueur)
plt.xlabel('SpO2 (%)')
plt.ylabel('$µ_a$ (1/mm)')
plt.title('Variation du coefficient d\'absorption\nen fonction de la SPO2')
plt.grid(True)
plt.legend()

mu_eff_t = np.sqrt(3*mu_a_t*(mu_a_t+(1-PO[:,2])*mu_s_t))
a_sms = mu_s_t/(mu_s_t*(1-PO[:,2])+mu_a_t)#
z0_sms = 1/mu_s_t#np.zeros(3)#
Reff = -1.440*PO[:,3]**(-2)+0.710*PO[:,3]**(-1)+0.668+0.0636*PO[:,3]
R_i = 1#(1+Reff)/(1-Reff)
z_b_sms = 2*R_i/(3*(mu_s_t*(1-PO[:,2])+mu_a_t))
r1_sms = np.zeros([len(d_ER),len(Saturation),3])
r2_sms = np.zeros([len(d_ER),len(Saturation),3])
Rcw_sms = np.zeros([len(Saturation),3,len(d_ER)])

for i in range(3):
    for j in range(len(Saturation)):
        r1_sms[:,j,i] = np.sqrt(z0_sms[i]**2+d_ER**2)
        r2_sms[:,j,i] = np.sqrt(d_ER**2+(z0_sms[i]+2*z_b_sms[j,i])**2)
        Rcw_sms[j,i,:] = a_sms[j,i]/(4*np.pi)*(z0_sms[i]*(mu_eff_t[j,i]+1/r1_sms[:,j,i])*np.exp(-r1_sms[:,j,i]*mu_eff_t[j,i])/(r1_sms[:,j,i]**2)
                                           +(2*z_b_sms[j,i]+z0_sms[i])*(mu_eff_t[j,i]+1/r2_sms[:,j,i])*(np.exp(-r2_sms[:,j,i]*mu_eff_t[j,i])/(r2_sms[:,j,i]**2)))

X_Dist, Y_SPO2 = np.meshgrid(d_ER, Saturation)
fig = plt.figure(figsize=(16,6))
for j in range(3):
    ax1 = fig.add_subplot(1, 3, j+1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, Rcw_sms[:,j,:], 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('$d_{ER}$ (mm)')
    ax1.set_ylabel('SpO2 (%)')
    ax1.set_zlabel('$R_{CW}$')
    ax1.set_title(f'Réflectance de {lambdas[j]}', fontsize=14)
    ax1.view_init(elev=25, azim=-55)
plt.subplots_adjust(bottom=0.1, left=0.1, right=0.9, wspace=0.2)
plt.show()

#==============================================================================
#  OBTENTION DES INTENSITÉS ET MOP
Fichier = 'SPO2_sansPulsation_NOmuS_50um_1.npz'#'SPO2_sansPulsation_NOmuS_200um_1.npz'
MOPathSms,intensiteSms,photonsMoelleSms,photDetectSms = Obtention_MOPetIntensite(Fichier)
A_s_sms = -np.log(intensiteSms)#Absorption sans mu_s
A_R_sms = -np.log(Rcw_sms)

X_Dist, Y_SPO2 = np.meshgrid(d_ER, Saturation)
fig = plt.figure(figsize=(16, 9))
for j in range(3):
    ax1 = fig.add_subplot(1, 3, j+1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, A_s_sms[:,j,:], 
                             color = 'skyblue', edgecolor='none', alpha=0.7, label='Simulation')#
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, A_R_sms[:,j,:], 
                             color = 'coral', edgecolor='none', alpha=0.7, label='Équation 4')#
    
    ax1.set_xlabel('$d_{ER}$ (mm)')
    ax1.set_ylabel('SpO2 (%)')
    ax1.set_zlabel('Absorption')
    ax1.set_title(f'Absorption de {lambdas[j]}', fontsize=14)
    ax1.view_init(elev=15, azim=-115)
    ax1.legend()
plt.subplots_adjust(bottom=0.1, left=0.1, right=0.9, wspace=0.2)
plt.show()

#===========================================
# Pearson
#===========================================
from scipy.stats import pearsonr
As_plana = A_s_sms.flatten()
Ar_plana = A_R_sms.flatten()

coef_pearson, p_valor = pearsonr(As_plana, Ar_plana)

print("--- CORRELATION DE PEARSON ---")
print(f"Coefficient de Pearson: {coef_pearson:.4f}")
print("*(1.0 es identique, 0.0 il n\’y a pas de rélation, -1.0 ils sont oppossésn")

# ==========================================
# Cross Corr
# ==========================================
from scipy import signal
# normalisation des absorpcions
As_norm = np.zeros([len(Saturation),3,len(d_ER)])
Ar_norm = np.zeros([len(Saturation),3,len(d_ER)])
for i in range(3):
    As_norm[:,i,:] = (A_s_sms[:,i,:] - np.mean(A_s_sms[:,i,:])) / np.std(A_s_sms[:,i,:])
    Ar_norm[:,i,:] = (A_R_sms[:,i,:] - np.mean(A_R_sms[:,i,:])) / np.std(A_R_sms[:,i,:])

cross_corr = signal.correlate2d(As_norm[:,i,:], Ar_norm[:,i,:], mode='same')

similitude = np.max(cross_corr) / Ar_norm.size

# Encontrar las coordenadas del pico de máxima similitud (desfase)
y_pico, x_pico = np.unravel_index(np.argmax(cross_corr), cross_corr.shape)
centro_y, centro_x = A_R_sms.shape[0] // 2, A_R_sms.shape[1] // 2
desfase_y = y_pico - centro_y
desfase_x = x_pico - centro_x

print("--- CORRELACIÓN CRUZADA 2D ---")
print(f"Similitud máxima (Normalizada): {similitude:.4f}")
print(f"Desfase detectado (Y, X): ({desfase_y}, {desfase_x}) píxeles")
print("*(Si el desfase es 0,0, las superficies están perfectamente alineadas en su punto de mayor similitud)*")

mu_eff_t = np.sqrt(3*mu_a_t*(mu_a_t+(1-PO[:,2])*mu_s_t))
a_sms = mu_s_t/(mu_s_t*(1-PO[:,2])+mu_a_t)#
z0_sms = 1/mu_s_t#np.zeros(3)#
Reff = -1.440*PO[:,3]**(-2)+0.710*PO[:,3]**(-1)+0.668+0.0636*PO[:,3]
R_i = 1#(1+Reff)/(1-Reff)
z_b_sms = 2*R_i/(3*(mu_s_t*(1-PO[:,2])+mu_a_t))
r1_sms = np.zeros([len(d_ER),len(Saturation),3])
r2_sms = np.zeros([len(d_ER),len(Saturation),3])
Rcw_sms = np.zeros([len(Saturation),3,len(d_ER)])

for i in range(3):
    for j in range(len(Saturation)):
        r1_sms[:,j,i] = np.sqrt(z0_sms[i]**2+d_ER**2)
        r2_sms[:,j,i] = np.sqrt(d_ER**2+(z0_sms[i]+2*z_b_sms[j,i])**2)
        Rcw_sms[j,i,:] = a_sms[j,i]/(4*np.pi)*(z0_sms[i]*(mu_eff_t[j,i]+1/r1_sms[:,j,i])*np.exp(-r1_sms[:,j,i]*mu_eff_t[j,i])/(r1_sms[:,j,i]**2)
                                           +(2*z_b_sms[j,i]+z0_sms[i])*(mu_eff_t[j,i]+1/r2_sms[:,j,i])*(np.exp(-r2_sms[:,j,i]*mu_eff_t[j,i])/(r2_sms[:,j,i]**2)))

X_Dist, Y_SPO2 = np.meshgrid(d_ER, Saturation)
fig = plt.figure(figsize=(16, 9))
for j in range(3):
    ax1 = fig.add_subplot(1, 3, j+1, projection='3d')
    surf1 = ax1.plot_surface(X_Dist,Y_SPO2 * 100, Rcw_sms[:,j,:], 
                             cmap='viridis', edgecolor='none', alpha=0.9)#
    
    ax1.set_xlabel('$d_{ER}$ (mm)')
    ax1.set_ylabel('SpO2 (%)')
    ax1.set_zlabel('$R_{CW}$')
    ax1.set_title(f'Réflectance de {lambdas[j]}', fontsize=14)
    ax1.view_init(elev=25, azim=-55)
plt.subplots_adjust(bottom=0.1, left=0.1, right=0.9, wspace=0.2)
plt.show()