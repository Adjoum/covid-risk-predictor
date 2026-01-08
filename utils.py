import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
from pathlib import Path


@st.cache_resource
def load_model():

    try:
        model_path = Path('model/best_model_SVM.pkl')
        scaler_path = Path('model/scaler.pkl')

        if not model_path.exists():
            st.error(f"Fichier modèle introuvable: {model_path}")
            return None, None

        if not scaler_path.exists():
            st.error(f"Fichier scaler introuvable: {scaler_path}")
            return None, None

        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)

        return model, scaler

    except Exception as e:
        st.error(f"Erreur de chargement du modèle: {e}")
        return None, None


@st.cache_data
def load_dataset():

    try:
        data_path = Path('data/covid_data_cleaned.csv')

        if not data_path.exists():
            st.warning(f"Dataset introuvable: {data_path}")
            return None

        data = pd.read_csv(data_path)
        return data

    except Exception as e:
        st.warning(f"Erreur de chargement des données: {e}")
        return None


def load_css():

    css_path = Path('assets/style.css')

    if css_path.exists():
        with open(css_path) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    else:
        # CSS par défaut si le fichier n'existe pas
        st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

        * {
            font-family: 'Poppins', sans-serif;
        }

        .main {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
        }

        .stButton>button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 25px;
            padding: 0.75rem 2rem;
            font-weight: 600;
            font-size: 1.1rem;
            transition: all 0.3s ease;
        }

        .stButton>button:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 25px rgba(102, 126, 234, 0.6);
        }
        </style>
        """, unsafe_allow_html=True)



def calculate_derived_features(patient_data):

    # Extraire les valeurs
    age = patient_data['age']
    sex = patient_data['sex']
    pregnant = patient_data['pregnant']
    pneumonia = patient_data['pneumonia']
    diabetes = patient_data['diabetes']
    copd = patient_data['copd']
    asthma = patient_data['asthma']
    inmsupr = patient_data['inmsupr']
    hipertension = patient_data['hipertension']
    other_disease = patient_data['other_disease']
    cardiovascular = patient_data['cardiovascular']
    obesity = patient_data['obesity']
    renal_chronic = patient_data['renal_chronic']
    tobacco = patient_data['tobacco']

    # Calculer features dérivées
    nb_comorbidites = sum([
        pneumonia, diabetes, copd, asthma, inmsupr,
        hipertension, cardiovascular, obesity, renal_chronic, tobacco
    ])

    perso_vulnerable = 1 if (age > 60 or nb_comorbidites > 2) else 0
    diabetes_obesity = 1 if (diabetes == 1 and obesity == 1) else 0
    cardio_diabetes = 1 if (cardiovascular == 1 and diabetes == 1) else 0
    respiratory_issues = pneumonia + copd + asthma
    severe_respiratory = 1 if respiratory_issues >= 2 else 0

    # Créer le vecteur de features dans le BON ORDRE
    # ['SEX', 'PNEUMONIA', 'AGE', 'PREGNANT', 'DIABETES', 'COPD', 'ASTHMA',
    #  'INMSUPR', 'HIPERTENSION', 'OTHER_DISEASE', 'CARDIOVASCULAR', 'OBESITY',
    #  'RENAL_CHRONIC', 'TOBACCO', 'CLASIFFICATION_FINAL', 'nb_comorbidites',
    #  'perso_vulnerable', 'diabetes_obesity', 'cardio_diabetes',
    #  'respiratory_issues', 'severe_respiratory']

    features = [
        sex,
        pneumonia,
        age,
        pregnant,
        diabetes,
        copd,
        asthma,
        inmsupr,
        hipertension,
        other_disease,
        cardiovascular,
        obesity,
        renal_chronic,
        tobacco,
        1,  # CLASIFFICATION_FINAL (valeur par défaut)
        nb_comorbidites,
        perso_vulnerable,
        diabetes_obesity,
        cardio_diabetes,
        respiratory_issues,
        severe_respiratory
    ]

    return features




def predict_risk(model, scaler, patient_data):

    try:
        # Calculer features
        features = calculate_derived_features(patient_data)

        # Normaliser
        features_scaled = scaler.transform([features])

        # Prédire
        prediction = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0]

        return {
            'prediction': int(prediction),
            'proba_low_risk': float(proba[0]),
            'proba_high_risk': float(proba[1]),
            'features': features,
            'nb_comorbidites': features[15],  # Index de nb_comorbidites
            'perso_vulnerable': features[16]  # Index de perso_vulnerable
        }

    except Exception as e:
        st.error(f"❌ Erreur de prédiction: {e}")
        return None



def create_performance_chart():

    models_data = {
        'Modèle': ['SVM', 'Logistic Regression', 'Naive Bayes', 'Random Forest'],
        'F1-Score': [0.6782, 0.6757, 0.6608, 0.6473],
        'Recall': [0.6558, 0.6501, 0.6397, 0.5825],
        'Precision': [0.7022, 0.7033, 0.6833, 0.7284],
        'Accuracy': [0.6350, 0.6340, 0.6148, 0.6278]
    }

    df_models = pd.DataFrame(models_data)

    fig = go.Figure()

    for metric in ['F1-Score', 'Recall', 'Precision', 'Accuracy']:
        fig.add_trace(go.Bar(
            name=metric,
            x=df_models['Modèle'],
            y=df_models[metric],
            text=[f'{v:.1%}' for v in df_models[metric]],
            textposition='outside'
        ))

    fig.update_layout(
        barmode='group',
        title='Performances Comparatives des 4 Modèles',
        xaxis_title='Modèle',
        yaxis_title='Score',
        template='plotly_white',
        height=500,
        font=dict(family="Poppins", size=12),
        hovermode='x unified'
    )

    return fig


def create_probability_chart(proba_low, proba_high):

    fig = go.Figure(data=[
        go.Bar(
            x=['Faible Risque', 'Haut Risque'],
            y=[proba_low * 100, proba_high * 100],
            marker_color=['#51cf66', '#ff6b6b'],
            text=[f'{proba_low * 100:.1f}%', f'{proba_high * 100:.1f}%'],
            textposition='outside',
            textfont=dict(size=16, family="Poppins", color="white")
        )
    ])

    fig.update_layout(
        title='Distribution des Probabilités',
        yaxis_title='Probabilité (%)',
        template='plotly_dark',
        height=400,
        font=dict(family="Poppins", size=14),
        showlegend=False
    )

    return fig


def create_age_distribution_chart(data):

    fig = px.histogram(
        data,
        x='AGE',
        nbins=50,
        title='Distribution de l\'Âge des Patients',
        labels={'AGE': 'Âge (années)', 'count': 'Nombre de patients'},
        color_discrete_sequence=['#667eea']
    )

    fig.update_layout(
        template='plotly_white',
        font=dict(family="Poppins"),
        height=400
    )

    return fig


def create_comorbidities_chart(data):

    comorbidites = ['DIABETES', 'OBESITY', 'HIPERTENSION', 'CARDIOVASCULAR',
                    'PNEUMONIA', 'COPD', 'ASTHMA', 'RENAL_CHRONIC']

    prevalences = []
    for comorb in comorbidites:
        if comorb in data.columns:
            prev = (data[comorb] == 1).sum() / len(data) * 100
            prevalences.append(prev)

    fig = go.Figure(data=[
        go.Bar(
            x=comorbidites,
            y=prevalences,
            marker_color='#667eea',
            text=[f'{p:.1f}%' for p in prevalences],
            textposition='outside'
        )
    ])

    fig.update_layout(
        title='Prévalence des Comorbidités',
        xaxis_title='Comorbidité',
        yaxis_title='Prévalence (%)',
        template='plotly_white',
        font=dict(family="Poppins"),
        height=500
    )

    return fig




def format_patient_profile(patient_data, derived_features):

    # Démographie
    age = patient_data['age']
    sex_label = "Femme" if patient_data['sex'] == 0 else "Homme"
    pregnant_label = "Oui" if patient_data['pregnant'] == 1 else "Non"

    demo_text = f"""
    **Démographie**
    - Âge: {age} ans
    - Sexe: {sex_label}
    - Grossesse: {pregnant_label}
    """

    # Facteurs de risque
    nb_comorbidites = derived_features.get('nb_comorbidites', 0)
    vulnerable = "Oui" if derived_features.get('perso_vulnerable', 0) == 1 else "Non"

    risk_text = f"""
    **Facteurs de Risque**
    - Comorbidités: {nb_comorbidites}
    - Vulnérable: {vulnerable}
    """

    # Liste des comorbidités
    comorbidities_list = []
    if patient_data['diabetes']: comorbidities_list.append("Diabète")
    if patient_data['hipertension']: comorbidities_list.append("Hypertension")
    if patient_data['cardiovascular']: comorbidities_list.append("Cardiovasculaire")
    if patient_data['obesity']: comorbidities_list.append("Obésité")
    if patient_data['pneumonia']: comorbidities_list.append("Pneumonie")
    if patient_data['copd']: comorbidities_list.append("COPD")
    if patient_data['asthma']: comorbidities_list.append("Asthme")
    if patient_data['renal_chronic']: comorbidities_list.append("Insuffisance rénale")
    if patient_data['inmsupr']: comorbidities_list.append("Immunosuppression")
    if patient_data['tobacco']: comorbidities_list.append("Tabagisme")
    if patient_data['other_disease']: comorbidities_list.append("Autres maladies")

    return demo_text, risk_text, comorbidities_list



def show_header():

    st.markdown("""
    <div class="logo-container animated-gradient">
        <h1>🏥 COVID-19 Risk Predictor</h1>
        <p style="font-size: 1.2rem; color: white; font-weight: 500;">
            Système Intelligent de Prédiction du Risque COVID-19
        </p>
        <p style="font-size: 0.9rem; color: white; opacity: 0.9;">
            Développé par <strong>ADJOUMANI</strong> | INP-HB Yamoussoukro | 2026
        </p>
    </div>
    """, unsafe_allow_html=True)


def show_footer():

    st.markdown("---")
    st.markdown("""
    <div class="footer">
        <p style="font-size: 1rem; color: #667eea; font-weight: 600;">
            🏥 COVID-19 Risk Predictor | By ADJOUMANI
        </p>
        <p style="font-size: 0.9rem; color: #666;">
            INP-HB Yamoussoukro | Licence 3 Data Analytics Industriel - INPHB | 2026
        </p>
        <p style="font-size: 0.8rem; color: #999; margin-top: 1rem;">
            Outil d'aide à la décision. Ne remplace pas un diagnostic médical professionnel.
        </p>
    </div>
    """, unsafe_allow_html=True)