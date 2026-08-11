# Simulation de l'absorption lumineuse dans la vértebre en utilisant MCX #
Ce git a pour objetif de garder les codes utilisés pour la simulation du MOP (Mean Optical Path), et absorption lumineuse. Les simulations ont été réalisées en utilissant python avec la librerie PMCX (Python MonteCarlo Xtreme) (https://github.com/fangq/mcx).
Les fichiers ont été organisés dans 3 folders:
* Le premièr est "Simulación 1" qui contient quelques codes pour obtenir le MOP et permettent de comprendre le fonctionnement de MCX, et aussi d'obtenir la distribution des photons á l'interieur d'un modéle volumétrique.
* Le déuxième folder est Simulacion2, dans cette folder on trouve les codes pour simuler une cylindre avec plusieurs couches (VarierSpO2etVolume.py pour une seule distance, et VarierSPO2_Volume_dER.py pour distances multiples), une vertebre (SimulerVertebre.py), et l'analyse des résultats sur chaque modèle.
* Le troisième folder est Simulation_1_couche, il y a tous les simulations faites sur une couche de 40 mm x 40 mm x 40 mm en reflection et transmission sans/avec variation de SpO2, sans/avec variation de volume.
