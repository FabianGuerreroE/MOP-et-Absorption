```mermaid
flowchart TD
    A["<b>Étape 1 : Initialisation</b><br/>Création d'une population initiale de 10 individus aléatoires.<br/>Chaque individu possède des gènes : n1, n2, n3 et lr"] --> B["<b>Étape 2 : Évaluation (Fitness)</b><br/>Entraînement rapide de 100 époques sur les 720 données d'entraînement.<br/>Mesure de la perte finale MSE de chaque architecture"]
    B --> C["<b>Étape 3 : Sélection (Élitisme)</b><br/>Classement des individus selon leur MSE.<br/>Sélection des 50% meilleurs parents (Élitisme)"]
    C --> D["<b>Étape 4 : Reproduction (Croisement)</b><br/>Mélange des gènes des parents sélectionnés<br/>pour créer de nouveaux enfants"]
    D --> E["<b>Étape 5 : Mutation</b><br/>Modification aléatoire de certains gènes (taux de 20%)<br/>pour maintenir la diversité et explorer"]
    
    E -.->|"Génération Suivante (Boucle de 5 Générations)"| B
    E --> F["<b>Étape 6 : Résultat Final</b><br/>Identification de l'architecture optimale<br/>offrant le plus bas MSE pour l'entraînement final"]
    
    style A fill:#e1f5fe,stroke:#0277bd,stroke-width:2px
    style B fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style C fill:#ffebee,stroke:#c62828,stroke-width:2px
    style D fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style E fill:#f3e5f5,stroke:#8e24aa,stroke-width:2px
    style F fill:#e8f5e9,stroke:#2e7d32,stroke-width:3px
```
