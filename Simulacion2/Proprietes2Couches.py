# -*- coding: utf-8 -*-
"""
Created on Wed Sep  9 14:36:24 2026
Création des propiétés optiques des tissus en fonction
de la saturation en oxygène (SpO2) et de la concentration totale
d'hémoglobine (Ct, en mM).

Approche :
  1. μa,base(lambda) = summe( V_chrom * μa,chrom(lambda)      — chromophores de base (sans sang))
  2. μa,sang(lambda) = StO2*μa_HbO2(lambda) + (1-StO2)*μa_HHb(lambda)
  3. μa,total(lambda) = (1-Vf)*μa,base(lambda) + Vf*μa,sang(lambda)
  4. μs,total(lambda) = (1-Vf)*μs,tissu(lambda) + Vf*μs,sang(lambda)  [MG et os spongieux]
  5. g, n  →  fixes par tissu

Toutes les valeurs sont en base e, unités mm⁻¹.
@author: Fabian
"""
import numpy as np
import copy

LAMBDAS = np.array([670, 770, 810, 850, 950])   # nm

LN10 = np.log(10)   # Similaire à 2.3026

# ── Hémoglobine : ε en cm⁻¹·M⁻¹  (Prahl / OMLC)
# Valeurs aux 5 longueurs d'onde (670, 770, 810, 850, 950 nm)
# https://omlc.org/spectra/hemoglobin/summary.html
eps_HbO2 = np.array([294,  650,  864, 1058, 1204])   # cm⁻¹·M⁻¹
eps_HHb  = np.array([2795.12, 1311.88, 717.08,  691.32,  602.24])   # cm⁻¹·M⁻¹

#______________________________________________________________________________
# Propietes optiques [mu_a, mu_s, g, n] par longeur d'onde

E670 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.018, 16.5, 0.90, 1.501800928], # ID 1: Couverture
    [0.018, 14, 0.88, 1.376996124], # ID 2: Os Spongieux
]

E770 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.012049452, 13.44474905, 0.890462885, 1.501800928], # ID 1: Couverture
    [0.061976744, 29.80813953, 0.86501938, 1.376996124], # ID 2: Os Spongieux
]

E810 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.009196752, 11.89145825,0.890462885, 1.501800928], # ID 1: Couverture
    [0.072775194, 28.77810078,0.876007752, 1.376996124], # ID 2: Os Spongieux
]

E850 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.010838148,10.74986187,0.890462885, 1.501800928], # ID 1: Couverture
    [0.079874031, 26.58914729,0.879011628, 1.376996124], # ID 2: Os Spongieux
]

E950 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.021, 10.5, 0.90, 1.501800928], # ID 1: Couverture
    [0.021, 9.5, 0.88, 1.376996124], # ID 2: Os Vertebre
]


# ── Sang total : μs [mm⁻¹]  (valeur fixe NIR, faiblement dépendante de λ)
mus_sang = np.array([75.0, 72.0, 70.0, 68.0, 62.0])*0.1   # mm⁻¹

def propietes_Optiques (VolumeP,SpO2,ConcentrationTotal,V_fs,onde_idx : int) -> list:
    "phase = S for systole, D for diastole"
    if onde_idx == 1:
        propietesBase = copy.deepcopy(E670)
    elif onde_idx == 2:
        propietesBase = copy.deepcopy(E770)
    elif onde_idx == 3:
        propietesBase = copy.deepcopy(E810)
    elif onde_idx == 4:
        propietesBase = copy.deepcopy(E850)
    elif onde_idx == 5:
        propietesBase = copy.deepcopy(E950)
    
    
    V_f = (0.84+VolumeP)*V_fs
        
    """
    ε [cm⁻¹·M⁻¹] * c [mM] → μa [mm⁻¹, base e]
    ConcentrationTotal : concentration en grammes/littre
    """
    c_M = ConcentrationTotal /64500          # g/L->mole/littre
    muaHbo2 = eps_HbO2[onde_idx-1] * c_M * LN10 * 0.1
    muaHHb = eps_HHb[onde_idx-1] * c_M * LN10 * 0.1
    #__________________________________________________________________________
    # Modification de MUa pour ajouter la sang
    mua_sang = SpO2*muaHbo2+(1-SpO2)*muaHHb
    for i in range(3):
        propietesBase[i][0] = V_f[i]*mua_sang+(1-V_f[i])*propietesBase[i][0]#mua actualisée
    
    #__________________________________________________________________________
    #Modification de MUg avec sang
    propietesBase[2][1] = V_f[2]*mus_sang[onde_idx-1]+(1-V_f[2])*propietesBase[2][1]
    
    return propietesBase

def print_Props(Propietes,SpO2,V,onde_idx):
    noms = ['Air','Os cortical','Os spongieux','Épidural',
            'Dure-mère','LCR','Matière blanche','Matière grise']
    print(f'Propiétés de chaque tissu avec lumiére de longueur d\'onde {LAMBDAS[onde_idx-1]} nm')
    print(f'Volume = {V} et SpO2 = {SpO2}')
    print(f"{'─'*72}")
    print(f"  {'Tissu':<18}  {'μa (mm⁻¹)':>12}  {'μs (mm⁻¹)':>12}  {'g':>6}  {'n':>6}")
    print(f"{'─'*72}")
    for nom, p in zip(noms, Propietes):
        print(f"  {nom:<18}  {p[0]:>12.6f}  {p[1]:>12.4f}  {p[2]:>6.3f}  {p[3]:>6.3f}")
    print(f"{'─'*72}\n")

# ─────────────────────────────────────────────────────────────────────────────
# TEST RAPIDE (exécution directe)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    V_fs = np.array([
        0.0,    # ID 0: Air 
        0.0,   # ID 1: Couverture 
        0.024011628   # Moelle
    ])
    # =
    Proprietes = np.zeros([3,4,7,9])
    SPO = np.arange(0.7,1.01,0.05)
    Vol = np.arange(0.00,0.165,0.02)
    for nm in [2,3,4]:
        for S in range(len(SPO)):
            for V in range(len(Vol)):
                Proprietes[:,:,S,V]   = propietes_Optiques(Vol[V],SPO[S], 145, V_fs, nm)
                print_Props(Proprietes[:,:,S,V],SPO[S],Vol[V], nm)
    np.savez('Proprietes.npz',proprietes = Proprietes)
    
