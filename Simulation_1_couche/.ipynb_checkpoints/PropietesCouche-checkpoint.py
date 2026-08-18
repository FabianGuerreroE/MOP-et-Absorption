# -*- coding: utf-8 -*-
"""
Created on Mon Jun 22 12:27:54 2026
Création des propiétés optiques d'une couche simple en fonction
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

E670 = np.array([
    [0.0, 0.0, 1.0, 1.0],
    [0.02214286,16.12142857,0.88428571, 1.43214286]
    ])

E770 = np.array([
    [0.0, 0.0, 1.0, 1.0],
    [ 0.02114286,15.05714286,0.88571429,1.43214286]
    ])

E810 = np.array([
    [0.0, 0.0, 1.0, 1.0],
    [0.02228571,13.74428571,0.88714286,1.43214286]
    ])

E850 = np.array([
    [0.0, 0.0, 1.0, 1.0],
    [0.03,12.60142857,0.88857143,1.43214286]
    ])

E950 = np.array([
    [0.0, 0.0, 1.0, 1.0],
    [0.03871429,11.54428571,0.88857143,1.43214286]
    ])

# _____________________________________________________________________________
#   FRACTIONS VASCULAIRES Vf PAR TISSU  (fraction de volume occupée par sang)

V_fs = np.array([0.0,0.017285714285714286])

# ── Sang total : μs [mm⁻¹]  (valeur fixe NIR, faiblement dépendante de λ)
mus_sang = np.array([75.0, 72.0, 70.0, 68.0, 62.0])   # mm⁻¹

def propietes_1Couche (phase,SpO2,ConcentrationTotal,onde_idx : int) -> list:
    "phase = S for systole, D for diastole, N for none"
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
    
    if phase != 'N': 
        if phase == 'S':
            #Sistole
            V_f = V_fs
        elif phase == 'D' : 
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
        for i in range(2):
            propietesBase[i,0] = V_f[i]*mua_sang+(1-V_f[i])*propietesBase[i,0]#mua actualisée
        
        #__________________________________________________________________________
        #Modification de MUs avec sang
        propietesBase[1,1] = V_f[1]*mus_sang[onde_idx-1]+(1-V_f[1])*propietesBase[1,1]
        #propietesBase[7][1] = V_f[7]*mus_sang[onde_idx-1]+(1-V_f[7])*propietesBase[7][1]
        
    
    return propietesBase

def print_Props(Propietes,SpO2,onde_idx):
    noms = ['Air','Couche']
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
    for nm in [1,2,3,4,5]:
        for p in ['S','D','N']:
            print(p)
            props   = propietes_1Couche(p,0.90, 2.3, nm)
            print_Props(props,0.90, nm)