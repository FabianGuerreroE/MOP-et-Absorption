# -*- coding: utf-8 -*-
"""
Created on Mon Jun 22 12:27:54 2026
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
import matplotlib.pyplot as plt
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
    [0.018, 16.5, 0.90, 1.55], # ID 1: Os Vertebre
    [0.018, 14, 0.88, 1.48], # ID 2: Os Spongieux
    [0.005, 11.5, 0.90, 1.44], # ID 3: épidural
    [0.020, 22.0, 0.87, 1.47], # ID 4: dure-mére
    [0.004, 0.35, 0.89, 1.335], # ID 5: LCR
    [0.070, 40.1, 0.85, 1.38], # ID 6: Matière blanche
    [0.020, 8.4, 0.90, 1.37]   # ID 7: Matière gris
]

E770 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.013, 15.0, 0.90, 1.550], # ID 1: Os Vertebre
    [0.013, 13.0, 0.88, 1.48], # ID 2: Os Spongieux
    [0.003, 10.2, 0.90, 1.440], # ID 3: épidural
    [0.015, 19.5, 0.88, 1.470],  # ID 4: dure-mére
    [0.004, 0.30, 0.89, 1.335], # ID 5: LCR
    [0.080, 39.0, 0.85, 1.380], # ID 6: Matière blanche
    [0.020, 8.4, 0.90, 1.370]   # ID 7: Matière gris
]

E810 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.010, 13.3, 0.90, 1.55], # ID 1: Os Vertebre
    [0.010, 11.5, 0.88, 1.48], # ID 2: Os Spongieux
    [0.001, 9.1, 0.90, 1.44], # ID 3: épidural
    [0.012, 17.0, 0.88, 1.47],  # ID 4: dure-mére
    [0.003, 0.01, 0.89, 1.335], # ID 5: LCR
    [0.092, 38.0, 0.87, 1.38], # ID 6: Matière blanche
    [0.028, 7.3, 0.89, 1.37]   # ID 7: Matière gris
]

E850 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.010, 11.9, 0.90, 1.55], # ID 1: Os Vertebre
    [0.010, 10.5, 0.88, 1.48], # ID 2: Os Spongieux
    [0.001, 8.3, 0.90, 1.44], # ID 3: épidural
    [0.014, 15.5, 0.88, 1.47],  # ID 4: dure-mére
    [0.042, 0.01, 0.89, 1.335], # ID 5: LCR
    [0.100, 35.0, 0.87, 1.38], # ID 6: Matière blanche
    [0.033, 7.0, 0.90, 1.37]   # ID 7: Matière gris
]

E950 = [
    [0.0, 0.0, 1.0, 1.0],       # ID 0: Air
    [0.021, 10.5, 0.90, 1.55], # ID 1: Os Vertebre
    [0.021, 9.5, 0.88, 1.48], # ID 2: Os Vertebre
    [0.006, 9.3, 0.90, 1.44], # ID 3: épidural
    [0.018, 13.0, 0.88, 1.47], # ID 4: dure-mére
    [0.050, 0.01, 0.89, 1.335], # ID 5: LCR
    [0.110, 32.5, 0.87, 1.38], # ID 6: Matière blanche
    [0.045, 6.0, 0.90, 1.37]   # ID 7: Matière gris
]

# _____________________________________________________________________________
#   FRACTIONS VASCULAIRES Vf PAR TISSU  (fraction de volume occupée par sang)

V_fs = np.array([
    0.0,    # ID 0: Air 
    0.001,   # ID 1: Os Vertebral 
    0.04,   # ID 2: Os spongieux( ~ 4%)
    0.01,   # ID 3: epidural (~ 1%)
    0.01,   # ID 4: Duremere (~ 1%)
    0.0,    # ID 5: LCR 
    0.015,  # ID 6: Matière blanche (~ 1.5%)
    0.045   # ID 7: Matière gris (~ 4.5%)
])

# ── Sang total : μs [mm⁻¹]  (valeur fixe NIR, faiblement dépendante de λ)
mus_sang = np.array([75.0, 72.0, 70.0, 68.0, 62.0])   # mm⁻¹

def propietes_Optiques (phase,SpO2,ConcentrationTotal,onde_idx : int) -> list:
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
    
    
    if phase == 'S':
        #Sistole
        V_f = V_fs
    else : 
        #Diastole
        V_f = 59/60*V_fs# Le flux sanguin est de 1/12 l/pulsation cardiaque, avec
        #un volume totale de 5l.
        print(V_f)
        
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
    for i in range(8):
        propietesBase[i][0] = V_f[i]*mua_sang+(1-V_f[i])*propietesBase[i][0]#mua actualisée
    
    #__________________________________________________________________________
    #Modification de MUg avec sang
    propietesBase[2][1] = V_f[2]*mus_sang[onde_idx-1]+(1-V_f[2])*propietesBase[2][1]
    propietesBase[7][1] = V_f[7]*mus_sang[onde_idx-1]+(1-V_f[7])*propietesBase[7][1]
    
    return propietesBase

def print_Props(Propietes,SpO2,onde_idx):
    noms = ['Air','Os cortical','Os spongieux','Épidural',
            'Dure-mère','LCR','Matière blanche','Matière grise']
    print(f'Propiétés de chaque tissu avec lumiére de longueur d\'onde {LAMBDAS[onde_idx-1]} nm')
    print(f'et SpO2 = {SpO2}')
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
    for nm in [2,3,4]:
        for S in np.arange(0.7,1.01,0.05):
            Propietes   = propietes_Optiques('S',S, 145, nm)
            print_Props(Propietes,S, nm)
    
    
        
        
        