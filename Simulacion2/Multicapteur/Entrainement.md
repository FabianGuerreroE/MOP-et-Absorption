```mermaid
flowchart TD
    subgraph G ["<b>Phase 1 : Préparation des Données (MCX)</b>"]
        G1("Simulations Monte Carlo eXtreme<br/>Modèle cylindrique à deux couches") --> G2("Extraction des signaux bruts :<br/>Valeurs AC et DC à 770, 810, 850 nm")
        G2 --> G3("Formation des vecteurs d'entrée<br/>6 caractéristiques par échantillon")
    end

    subgraph T ["<b>Phase 2 : Entraînement (720 Échantillons)</b>"]
        T1("Entrée des 720 données d'entraînement") --> T2("Propagation Avant<br/><i>Forward Pass</i>")
        T2 --> T3("Calcul de l'Erreur<br/><i>MSE - Mean Squared Error</i>")
        T3 --> T4("Rétropropagation<br/><i>Backward Pass / Gradients</i>")
        T4 --> T5("Mise à jour des poids du réseau<br/><i>Optimiseur Adam</i>")
        T5 -. "Boucle d'apprentissage itérative<br/>Époques successives" .-> T1
    end

    subgraph E ["<b>Phase 3 : Test et Évaluation (24 Échantillons)</b>"]
        E1("Entrée des 24 nouvelles données<br/>jamais vues par le réseau") --> E2("Passage dans le Modèle Entraîné<br/><i>Poids figés, mode évaluation</i>")
        E2 --> E3("Prédiction du SpO2<br/>Couverture et Moelle")
        E3 --> E4("Calcul de la précision finale<br/>Comparaison avec le vrai SpO2 simulé")
    end

    G3 -->|"Séparation de 720 échantillons<br/>pour ajuster les poids"| T1
    G3 -->|"Séparation de 24 échantillons<br/>pour valider le modèle"| E1

    style G fill:#f3e5f5,stroke:#8e24aa,stroke-width:2px
    style T fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style E fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
```
