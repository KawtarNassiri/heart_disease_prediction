# ❤️ Prédiction des maladies cardiaques

Classification binaire : prédire la présence d’une maladie cardiaque à partir de données cliniques (UCI Heart Disease).

> ⚠️ Projet d’apprentissage, à ne pas utiliser pour un diagnostic médical.

## Données
920 patients de quatre centres (Cleveland, Hungary, Switzerland, VA Long Beach). Source : [Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data).
La colonne `num` va de 0 (pas de maladie) à 4 ; pour la classification binaire, 0 signifie « sain » (411 patients) et 1 à 4 « malade » (509 patients).

Principales variables : âge, sexe, type de douleur thoracique, tension au repos, cholestérol, glycémie à jeun, ECG au repos, fréquence cardiaque maximale, angine à l’effort, dépression ST, pente ST, nombre de vaisseaux, thalassémie.

## Démarche
1. Analyse exploratoire
2. Imputation des valeurs manquantes (forêts aléatoires)
3. Encodage des variables et séparation train/test (80/20, stratifiée)
4. Comparaison de modèles et recherche d’hyperparamètres
5. Interprétation avec SHAP

## Exploration
### Répartition de l’âge
![Âge](images/age.png)

### Type de douleur thoracique et maladie
Les patients asymptomatiques sont les plus nombreux parmi les malades.

![Douleur thoracique](images/douleur_thoracique.png)

### Thalassémie et maladie
Un résultat « normal » est surtout associé à l’absence de maladie.

![Thalassémie](images/thalassemie.png)

## Résultats (jeu de test, 184 patients)
| Modèle | Rappel | F1 | ROC-AUC | Exactitude |
|---|---|---|---|---|
| Régression logistique | 0,82 | 0,86 | 0,91 | 0,85 |
| Forêt aléatoire | 0,87 | 0,87 | 0,95 | 0,85 |
| SVM (sans normalisation) | 0,69 | 0,72 | 0,77 | 0,71 |
| **XGBoost** | **0,90** | **0,88** | 0,94 | **0,86** |

## Interprétation (SHAP, XGBoost)
![Importance des variables](images/shap_importance.png)
![Détail SHAP](images/shap_detail.png)

## Limites
- L’imputation utilise la cible `num` et précède la séparation train/test : les scores sont probablement trop optimistes.
- Le nombre de vaisseaux (66 % manquant) et la thalassémie (53 %) sont largement imputés, alors qu’ils dominent l’importance SHAP.
- Certaines valeurs de cholestérol et de tension valent 0, ce qui correspond probablement à des données manquantes.

## Exécution
```bash
pip install -r requirements.txt
jupyter notebook
```
Ouvrez `heart_disease_prediction.ipynb` (le CSV doit être dans le même dossier) et sautez la première cellule (téléchargement Kaggle).

## Améliorations possibles
Corriger la fuite de données avec un `Pipeline` scikit-learn, normaliser les variables pour le SVM et évaluer par validation croisée.
