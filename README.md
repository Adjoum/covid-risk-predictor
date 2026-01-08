# 🏥 COVID-19 Risk Predictor

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.29+-red.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

> **Système intelligent de prédiction du risque COVID-19 basé sur l'apprentissage automatique**  
> Projet de compétition Data Science - Master Big Data Analytics UVCI 2026

![App Screenshot](assets/screenshot.png)

---

## 📋 Table des Matières

- [À Propos](#-à-propos)
- [Fonctionnalités](#-fonctionnalités)
- [Technologies](#-technologies)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Architecture](#-architecture)
- [Performances](#-performances)
- [Méthodologie](#-méthodologie)
- [Déploiement](#-déploiement)
- [Contributeurs](#-contributeurs)
- [Licence](#-licence)

---

## 🎯 À Propos

### Contexte

Ce projet a été développé dans le cadre d'une compétition de Data Science organisée par l'**Institut National Polytechnique Houphouët-Boigny (INP-HB)** en collaboration avec l'**Université Virtuelle de Côte d'Ivoire (INPHB)**.

### Objectif

Développer un système de Machine Learning capable de **prédire le risque de complications graves** chez les patients COVID-19, nécessitant :
- Une hospitalisation en soins intensifs (ICU)
- Une intubation
- Une prise en charge médicale urgente

### Dataset

- **Source** : Données mexicaines de patients COVID-19
- **Taille** : 1,048,575 patients
- **Features** : 22 variables (démographiques, comorbidités, symptômes)
- **Période** : 2020-2021

---

## ✨ Fonctionnalités

### 🔮 Prédiction en Temps Réel
- Interface intuitive pour saisie des données patient
- Prédiction instantanée du niveau de risque
- Probabilités détaillées (Faible Risque / Haut Risque)
- Recommandations cliniques personnalisées

### 📊 Analyse des Données
- Statistiques descriptives du dataset
- Visualisations interactives (Plotly)
- Distribution des comorbidités
- Matrices de corrélation
- Analyse par groupes d'âge et sexe

### 📈 Performances du Modèle
- Comparaison de 4 algorithmes ML
- Métriques détaillées (Accuracy, Precision, Recall, F1-Score)
- Courbes ROC et AUC
- Matrices de confusion
- Feature importance

### 💻 Interface Moderne
- Design responsive et élégant
- Navigation intuitive (4 pages)
- Animations CSS fluides
- Thème professionnel gradient
- Compatibilité mobile

---

## 🛠️ Technologies

### Machine Learning
- **Scikit-learn** 1.3.2 - Modèles ML
- **Imbalanced-learn** 0.11.0 - Gestion du déséquilibre (SMOTE)
- **Joblib** 1.3.2 - Sérialisation des modèles

### Data Science
- **Pandas** 2.1.4 - Manipulation de données
- **NumPy** 1.26.2 - Calculs numériques

### Visualisation
- **Plotly** 5.18.0 - Graphiques interactifs
- **Matplotlib** - Visualisations statiques
- **Seaborn** - Graphiques statistiques

### Interface
- **Streamlit** 1.29.0 - Application web
- **Pillow** 10.1.0 - Traitement d'images

### Modèles Testés
1. **SVM** (Support Vector Machine) - ⭐ Meilleur modèle
2. **Logistic Regression**
3. **Random Forest**
4. **Naive Bayes**

---

## 🚀 Installation

### Prérequis

- Python 3.10 ou supérieur
- pip (gestionnaire de paquets Python)
- Git

### Étapes d'Installation

#### 1. Cloner le Repository
```bash
git clone https://github.com/votre-username/covid-risk-predictor.git
cd covid-risk-predictor
```

#### 2. Créer un Environnement Virtuel (Recommandé)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

#### 3. Installer les Dépendances
```bash
pip install -r requirements.txt
```

#### 4. Vérifier la Structure
```bash
covid-risk-predictor/
├── app.py                      # Application principale
├── utils.py                    # Fonctions utilitaires
├── requirements.txt            # Dépendances
├── model/
│   ├── best_model_SVM.pkl     # Modèle entraîné
│   └── scaler.pkl             # Scaler pour normalisation
├── data/
│   └── covid_data_cleaned.csv # Dataset (optionnel)
└── assets/
    └── style.css              # CSS personnalisé
```

#### 5. Télécharger les Modèles

Les fichiers du modèle sont volumineux et hébergés séparément :
```bash
# Télécharger depuis Google Drive (remplacer VOTRE_LIEN)
# OU entraîner le modèle vous-même (voir section Entraînement)
```

---

## 💻 Utilisation

### Lancer l'Application
```bash
streamlit run app.py
```

L'application s'ouvrira automatiquement dans votre navigateur à l'adresse :
```
http://localhost:8501
```

### Navigation

#### 🏠 Page Accueil
- Vue d'ensemble du projet
- Comparaison des performances des modèles
- Métriques clés du SVM

#### 🔮 Page Prédiction
1. Remplir les informations du patient :
   - Données démographiques (âge, sexe)
   - État respiratoire (pneumonie, COPD, asthme)
   - Comorbidités (diabète, obésité, hypertension, etc.)
2. Cliquer sur **"PRÉDIRE LE RISQUE"**
3. Obtenir :
   - Niveau de risque (Faible / Haut)
   - Probabilité détaillée
   - Recommandations cliniques
   - Profil du patient

#### 📊 Page Analyse des Données
- Statistiques générales du dataset
- Distribution de l'âge
- Prévalence des comorbidités
- Matrices de corrélation
- Analyse par niveau de risque

#### ℹ️ Page À Propos
- Contexte académique
- Méthodologie détaillée
- Performances du modèle
- Limites et améliorations futures

---

## 🏗️ Architecture

### Structure du Projet
```
covid-risk-predictor/
│
├── app.py                      # Application Streamlit principale
│   ├── Configuration page
│   ├── Chargement CSS/modèles
│   ├── Navigation (4 pages)
│   └── Footer
│
├── utils.py                    # Fonctions utilitaires
│   ├── load_model()           # Chargement modèle/scaler
│   ├── load_dataset()         # Chargement données
│   ├── calculate_derived_features()  # Feature engineering
│   ├── predict_risk()         # Prédiction
│   └── create_*_chart()       # Visualisations
│
├── model/
│   ├── best_model_SVM.pkl     # Modèle SVM calibré
│   │   └── CalibratedClassifierCV(LinearSVC)
│   └── scaler.pkl             # StandardScaler
│
├── data/
│   └── covid_data_cleaned.csv # Dataset nettoyé (optionnel)
│
├── assets/
│   ├── style.css              # Styles personnalisés
│   └── logo.png               # Logo (optionnel)
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb      # Nettoyage des données
│   ├── 02_eda.ipynb                # Analyse exploratoire
│   ├── 03_feature_engineering.ipynb # Création features
│   └── 04_model_training.ipynb     # Entraînement modèles
│
├── requirements.txt           # Dépendances Python
├── README.md                  # Documentation
├── .gitignore                 # Fichiers à ignorer
└── LICENSE                    # Licence MIT
```

### Pipeline de Prédiction
```mermaid
graph LR
    A[Données Patient] --> B[Calcul Features Dérivées]
    B --> C[Normalisation StandardScaler]
    C --> D[Modèle SVM]
    D --> E[Probabilités]
    E --> F[Décision Seuil]
    F --> G[Prédiction + Recommandations]
```

### Features Utilisées (22 variables)

#### Variables Brutes (14)
- `SEX` : Sexe (0=Femme, 1=Homme)
- `AGE` : Âge en années
- `PREGNANT` : Grossesse (0=Non, 1=Oui)
- `PNEUMONIA` : Pneumonie (0=Non, 1=Oui)
- `DIABETES` : Diabète (0=Non, 1=Oui)
- `COPD` : Maladie pulmonaire obstructive (0=Non, 1=Oui)
- `ASTHMA` : Asthme (0=Non, 1=Oui)
- `INMSUPR` : Immunosuppression (0=Non, 1=Oui)
- `HIPERTENSION` : Hypertension (0=Non, 1=Oui)
- `OTHER_DISEASE` : Autres maladies (0=Non, 1=Oui)
- `CARDIOVASCULAR` : Maladies cardiovasculaires (0=Non, 1=Oui)
- `OBESITY` : Obésité (0=Non, 1=Oui)
- `RENAL_CHRONIC` : Insuffisance rénale chronique (0=Non, 1=Oui)
- `TOBACCO` : Tabagisme (0=Non, 1=Oui)

#### Features Dérivées (8)
- `CLASIFFICATION_FINAL` : Classification finale
- `nb_comorbidites` : Nombre total de comorbidités
- `perso_vulnerable` : Patient vulnérable (âge > 60 OU comorbidités > 2)
- `diabetes_obesity` : Diabète ET obésité
- `cardio_diabetes` : Cardiovasculaire ET diabète
- `respiratory_issues` : Nombre de problèmes respiratoires
- `severe_respiratory` : Problèmes respiratoires sévères (≥2)

---

## 📊 Performances

### Résultats Comparatifs

| Modèle                | F1-Score | Recall | Precision | Accuracy |
|----------------------|----------|--------|-----------|----------|
| **SVM** ⭐           | **70.80%** | **75.08%** | 66.98%    | 63.67%   |
| Logistic Regression  | 67.57%   | 65.01% | 70.33%    | 63.40%   |
| Naive Bayes          | 66.08%   | 63.97% | 68.33%    | 61.48%   |
| Random Forest        | 64.73%   | 58.25% | 72.84%    | 62.78%   |

### Meilleur Modèle : SVM

#### Matrice de Confusion
```
                 Prédiction
              Faible    Haut
Réel Faible   9,291     10,271    (47.5% / 52.5%)
     Haut     6,913     20,831    (24.9% / 75.1%)
```

#### Métriques Détaillées

- **Recall : 75.08%** ⭐ (Détection de 3/4 des vrais cas)
- **Precision : 66.98%** (2/3 des alertes justifiées)
- **F1-Score : 70.80%** (Meilleur équilibre)
- **AUC-ROC : 67.28%** (Bonne discrimination)

#### Interprétation Métier

✅ **Points Forts :**
- 20,831 patients à haut risque correctement identifiés
- Recall élevé minimise les faux négatifs critiques
- Trade-off optimal pour usage médical

⚠️ **Points d'Attention :**
- 6,913 faux négatifs (patients à risque non détectés)
- 10,271 faux positifs (examens supplémentaires)

### Innovation Technique

**CalibratedClassifierCV wrapping LinearSVC** :
- Conserve la rapidité de LinearSVC
- Ajoute des probabilités calibrées
- Améliore significativement le recall (+14.5%)

---

## 🔬 Méthodologie

### 1. Préparation des Données

#### Nettoyage
- Remplacement des codes spéciaux (97, 99, 98) par NaN
- Imputation des valeurs manquantes (médiane pour AGE, mode pour variables binaires)
- Suppression des valeurs aberrantes (AGE > 120)
- Filtrage : conservation uniquement des patients COVID+ confirmés

#### Encodage
- Variables binaires : 2 → 0 (NON), 1 → 1 (OUI)
- SEX : 1 → 0 (Femme), 2 → 1 (Homme)
- PATIENT_TYPE : 1 → 1 (Hospitalisé), 2 → 0 (Ambulatoire)

#### Feature Engineering
- Création de 15+ features dérivées
- Interactions entre comorbidités
- Groupes d'âge
- Scores de risque composites

### 2. Modélisation

#### Séparation Train/Test
- Split : 80% train / 20% test
- Stratification sur la variable cible
- Random state : 42 (reproductibilité)

#### Gestion du Déséquilibre
- Application de SMOTE sur le set d'entraînement
- class_weight='balanced' dans les modèles

#### Normalisation
- StandardScaler (fit sur train uniquement)
- Obligatoire pour SVM et Logistic Regression

#### Validation
- Cross-validation 3-fold pour calibration
- Évaluation sur test set non vu

### 3. Évaluation

#### Métriques Prioritaires
1. **Recall** (minimiser faux négatifs)
2. **F1-Score** (équilibre global)
3. **Precision** (fiabilité des alertes)
4. **Accuracy** (performance globale)

#### Visualisations
- Matrices de confusion
- Courbes ROC
- Feature importance
- Graphiques comparatifs

---

## 🌐 Déploiement

### Option 1 : Local (Développement)
```bash
streamlit run app.py
```

### Option 2 : Streamlit Cloud (Gratuit)

1. Pusher sur GitHub
2. Se connecter sur [share.streamlit.io](https://share.streamlit.io)
3. Connecter le repository
4. Déployer en un clic

⚠️ **Note** : Dataset nettoyé (~200 MB) peut être trop lourd pour Streamlit Cloud gratuit.  
💡 **Solution** : Utiliser version échantillonnée (100K lignes) ou retirer le dataset.

### Option 3 : Docker
```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```
```bash
docker build -t covid-risk-predictor .
docker run -p 8501:8501 covid-risk-predictor
```

### Option 4 : Cloud (AWS/Azure/GCP)

#### AWS EC2
```bash
# Instance t2.medium recommandée (2 vCPU, 4 GB RAM)
# Installer Python 3.10+
# Cloner repo
# Installer dépendances
# Lancer avec nohup
nohup streamlit run app.py --server.port 8501 &
```

#### Heroku
```bash
# Créer Procfile
echo "web: streamlit run app.py --server.port=$PORT" > Procfile

# Créer setup.sh
mkdir -p ~/.streamlit/
echo "[server]
headless = true
port = $PORT
enableCORS = false
" > ~/.streamlit/config.toml

# Déployer
heroku create covid-risk-predictor
git push heroku main
```

---

## 🔧 Entraînement du Modèle

Si vous souhaitez réentraîner le modèle avec vos propres données :

### 1. Préparer les Données
```python
import pandas as pd

# Charger vos données
data = pd.read_csv('votre_dataset.csv')

# Appliquer le preprocessing (voir notebooks/)
```

### 2. Entraîner le Modèle
```python
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
import joblib

# Normaliser
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Entraîner
model = CalibratedClassifierCV(
    LinearSVC(
        random_state=42,
        class_weight='balanced',
        max_iter=5000
    ),
    cv=3
)
model.fit(X_train_scaled, y_train)

# Sauvegarder
joblib.dump(model, 'model/best_model_SVM.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
```

### 3. Évaluer
```python
from sklearn.metrics import classification_report

y_pred = model.predict(X_test_scaled)
print(classification_report(y_test, y_pred))
```

---

## 🤝 Contributeurs

### Auteur Principal

**ADJOUMANI**
- 🎓 Étudiant en Licence Data Analytics Industriels - INPHB
- 🏫 Institut National Polytechnique Houphouët-Boigny (INP-HB)
- 📍 Yamoussoukro, Côte d'Ivoire
- 📧 [E-mail](mailto:adjoumanideveloppeurwebmob@gmail.com)
- 💼 [LinkedIn](https://www.linkedin.com/in/koffi-wilfried-adjoumani/)
- 🐙 [GitHub](https://github.com/Adjoum)

### Encadrement Académique

- **Dr. Atta A. Ferdinand** - Superviseur technique
- **INP-HB** - Institut National Polytechnique Houphouët-Boigny
- **UVCI** - Université Virtuelle de Côte d'Ivoire

---

## 📝 Licence

Ce projet est sous licence **MIT**. Voir le fichier [LICENSE](LICENSE) pour plus de détails.
```
MIT License

Copyright (c) 2026 ADJOUMANI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction...
```

---

## 🙏 Remerciements

- **INP-HB** pour l'organisation de la compétition
- **UVCI** pour la formation en Big Data Analytics
- **Streamlit** pour le framework d'application web
- **Scikit-learn** pour les outils de Machine Learning
- **Plotly** pour les visualisations interactives
- **Communauté Open Source** pour les ressources et l'inspiration

---

## 📚 Ressources Complémentaires

### Documentation
- [Streamlit Documentation](https://docs.streamlit.io)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Plotly Python](https://plotly.com/python/)

### Articles de Référence
- [COVID-19 Risk Prediction - WHO](https://www.who.int/)
- [Machine Learning in Healthcare](https://www.nature.com/subjects/machine-learning-in-healthcare)

### Datasets
- [Mexican COVID-19 Data](https://datos.gob.mx/busca/dataset/informacion-referente-a-casos-covid-19-en-mexico)

---

## 📮 Contact

Pour toute question, suggestion ou collaboration :

- 📧 Email : [E-mail](mailto:votre.adjoumanideveloppeurwebmob@gmail.com)
- 💬 Issues : [GitHub Issues](https://github.com/Adjoum/covid-risk-predictor/issues)
- 🌐 Website : [Mon portfolio](https://adjoumani-portfolio.vercel.app/)

---

## 🔄 Changelog

### Version 1.0.0 (Janvier 2026)
- ✅ Release initiale
- ✅ Modèle SVM avec F1=70.8%, Recall=75.1%
- ✅ Interface Streamlit complète (4 pages)
- ✅ Visualisations interactives Plotly
- ✅ Feature engineering avancé
- ✅ Documentation complète

### Améliorations Futures
- [ ] Ajout de nouvelles features (biomarqueurs, imagerie)
- [ ] Optimisation du seuil de décision (Recall > 85%)
- [ ] API REST pour intégration externe
- [ ] Application mobile (Flutter)
- [ ] Modèles deep learning (CNN, LSTM)
- [ ] Explainabilité (SHAP, LIME)
- [ ] Support multilingue (Français, Anglais)

---

<div align="center">

**⭐ Si ce projet vous a été utile, n'hésitez pas à lui donner une étoile sur GitHub ! ⭐**

By ADJOUMANI | INP-HB Yamoussoukro | 2026

</div>