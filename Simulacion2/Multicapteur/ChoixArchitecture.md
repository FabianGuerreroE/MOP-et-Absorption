```mermaid
flowchart TD
    A["<b>Étape 1 : Analyse des Entrées</b><br/>6 variables d'entrée : valeurs AC et DC<br/>pour 3 longueurs d'onde 770, 810, 850 nm"] --> B["<b>Étape 2 : Expansion Dimensionnelle</b><br/>Couche 1 : 64 Neurones<br/><i>Objectif : Créer un espace mathématique large pour<br/>modéliser le cross-talk complexe de la lumière</i>"]
    B --> C["<b>Étape 3 : Compression Progressive</b><br/>Couche 2 : 32 Neurones<br/><i>Objectif : Filtrer le bruit inhérent aux<br/>simulations Monte Carlo eXtreme (MCX)</i>"]
    C --> D["<b>Étape 4 : Distillation de l'Information</b><br/>Couche 3 : 16 Neurones<br/><i>Objectif : Conserver uniquement les relations<br/>physiques essentielles à l'atténuation</i>"]
    D --> E["<b>Étape 5 : Couche de Sortie</b><br/>2 Neurones<br/><i>Objectif : Délivrer les prédictions finales :<br/>SpO2 Couverture et SpO2 Moelle</i>"]
    
    style A fill:#e1f5fe,stroke:#0277bd,stroke-width:2px
    style B fill:#fff9c4,stroke:#fbc02d,stroke-width:2px
    style C fill:#fff9c4,stroke:#fbc02d,stroke-width:2px
    style D fill:#fff9c4,stroke:#fbc02d,stroke-width:2px
    style E fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
```
