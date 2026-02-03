# 🤖 Mini-Framework Machine Learning en Java

Un framework minimaliste de Machine Learning développé en Java, inspiré de **Scikit-Learn**. Ce projet implémente les algorithmes fondamentaux de ML avec une architecture orientée objet propre et modulaire.

## 🎯 Objectif du Projet
Ce projet académique vise à :
- Comprendre les mécanismes internes des algorithmes de Machine Learning
- Appliquer les principes de la Programmation Orientée Objet (POO) en Java
- Créer un pipeline d'apprentissage complet (prétraitement → entraînement → évaluation)

## 📦 Fonctionnalités Implémentées

### Algorithmes de Régression
- **Régression Linéaire** : Implémentation avec descente de gradient (learning rate, epochs configurables)
- **KNN Régression** : K plus proches voisins pour la régression

### Algorithmes de Classification
- **KNN Classification** : K plus proches voisins pour la classification

### Prétraitement des Données
- **StandardScaler** : Normalisation (moyenne=0, écart-type=1)
- **MinMaxScaler** : Mise à l'échelle [0, 1]

### Utilitaires
- **DataUtils** : Split train/test avec seed pour reproductibilité
- **Metrics** : Calcul du R² (régression) et Accuracy (classification)

## 📂 Structure du Projet

```
code/
├── app/
│   └── Main.java           # Point d'entrée et démonstrations
├── core/
│   └── MLModel.java        # Classe abstraite de base pour tous les modèles
├── knn/
│   ├── KNNClassification.java
│   └── KNNRegression.java
├── linear/
│   └── LinearRegression.java
├── metrics/
│   └── Metrics.java
├── model_selection/
│   └── DataUtils.java      # Train/Test Split
└── preprocessing/
    ├── Preprocessor.java   # Interface de prétraitement
    ├── MinMaxScaler.java
    └── StandardScaler.java
```

## 🚀 Utilisation

```java
// 1. Préparer les données
SplitResult split = DataUtils.trainTestSplit(data, 0.2, 42);

// 2. Prétraitement
MinMaxScaler scaler = new MinMaxScaler();
double[][] trainScaled = scaler.fitTransform(split.trainSet);
double[][] testScaled = scaler.transform(split.testSet);

// 3. Entraînement
LinearRegression model = new LinearRegression(0.01, 1000);
model.train(trainScaled);

// 4. Évaluation
double r2 = model.score(testScaled);
System.out.println("R² = " + r2);
```

## 📊 Rapport
Le fichier `Rapport_Mini_projet.pdf` contient une documentation détaillée du projet, incluant les choix de conception et les résultats des expérimentations.

## 🛠 Technologies
- **Langage** : Java
- **Paradigme** : Programmation Orientée Objet
- **Concepts** : Héritage, Polymorphisme, Interfaces
