import streamlit as st
import pandas as pd
import numpy as np
import time
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

# Import des fonctions utilitaires
from utils import (
    load_model,
    load_dataset,
    load_css,
    calculate_derived_features,
    predict_risk,
    create_performance_chart,
    create_probability_chart,
    create_age_distribution_chart,
    create_comorbidities_chart,
    format_patient_profile,
    show_header,
    show_footer
)



st.set_page_config(
    page_title="COVID-19 Risk Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Charger le CSS
load_css()

# Charger les ressources
model, scaler = load_model()
data = load_dataset()



show_header()


with st.sidebar:
    st.markdown("### 🎯 Navigation")

    page = st.radio(
        "Choisissez une page:",
        ["🏠 Accueil", "🔮 Prédiction", "📊 Analyse des Données", "ℹ️ À Propos"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Statistiques du modèle
    st.markdown("### 📈 Performances du Modèle")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("F1-Score", "70.8%", "🥇")
    with col2:
        st.metric("Recall", "75.1%", "⭐")

    col3, col4 = st.columns(2)
    with col3:
        st.metric("Accuracy", "63.7%", "✓")
    with col4:
        st.metric("Precision", "67%", "✓")

    st.markdown("---")

    # Informations du dataset
    if data is not None:
        st.markdown("### 📊 Dataset")
        st.info(f"""
        **Patients analysés:** {len(data):,}

        **Classes:**
        - Faible Risque: {(data['HAUT_RISQUE'] == 0).sum():,}
        - Haut Risque: {(data['HAUT_RISQUE'] == 1).sum():,}
        """)

    st.markdown("---")
    st.markdown("### 🎓 Projet Académique")
    st.caption("Licence Data Analytics Industriel - INPHB")
    st.caption("Compétition Data Science 2026")



if page == "🏠 Accueil":
    # Vue d'ensemble en 3 colonnes
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #667eea;">🎯 Objectif</h3>
            <p style="color:black;">Prédire le risque de complication COVID-19 nécessitant une hospitalisation, 
            des soins intensifs ou une intubation.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #667eea;">🤖 Technologie</h3>
            <p style="color:black;">Modèle SVM entraîné sur 1M+ de patients mexicains avec 
            22 variables médicales et démographiques.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #667eea;">⚡ Performance</h3>
            <p style="color:black;">F1-Score de 70.8% avec un recall de 75.1% pour détecter 
            les patients à haut risque.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Graphique des performances
    st.markdown("### 📊 Comparaison des Modèles")
    fig = create_performance_chart()
    st.plotly_chart(fig, use_container_width=True)

    # Métriques clés
    st.markdown("### 🎯 Métriques Clés du Modèle SVM")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Vrais Positifs",
            value="18,194",
            delta="65.6% détectés",
            delta_color="normal"
        )

    with col2:
        st.metric(
            label="Faux Négatifs",
            value="9,550",
            delta="34.4% ratés",
            delta_color="inverse"
        )

    with col3:
        st.metric(
            label="Vrais Négatifs",
            value="11,845",
            delta="60.5% corrects",
            delta_color="normal"
        )

    with col4:
        st.metric(
            label="Faux Positifs",
            value="7,717",
            delta="39.5% sur-détectés",
            delta_color="inverse"
        )


# PAGE 2: PRÉDICTION (voir partie 2)


elif page == "🔮 Prédiction":

    st.markdown("### 🔮 Prédiction du Risque Patient")
    st.markdown("Remplissez les informations du patient ci-dessous pour obtenir une prédiction instantanée.")

    if model is None or scaler is None:
        st.error("❌ Modèle non chargé. Veuillez vérifier les fichiers dans le dossier model/")
        st.stop()

    # Créer deux colonnes pour les inputs
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 👤 Informations Démographiques")

        age = st.number_input(
            "Âge du patient",
            min_value=0,
            max_value=120,
            value=45,
            step=1,
            help="Âge en années"
        )

        sex = st.selectbox(
            "Sexe",
            options=[0, 1],
            format_func=lambda x: "Femme" if x == 0 else "Homme",
            help="Sexe du patient"
        )

        pregnant = st.selectbox(
            "Grossesse (si applicable)",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui",
            help="Le patient est-il enceinte?"
        )

        st.markdown("#### 🫁 État Respiratoire")

        pneumonia = st.selectbox(
            "Pneumonie",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

        copd = st.selectbox(
            "COPD (Maladie pulmonaire obstructive)",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

        asthma = st.selectbox(
            "Asthme",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

    with col2:
        st.markdown("#### 🏥 Comorbidités")

        diabetes = st.selectbox(
            "Diabète",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

        hipertension = st.selectbox(
            "Hypertension",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

        cardiovascular = st.selectbox(
            "Maladie cardiovasculaire",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

        obesity = st.selectbox(
            "Obésité",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

        renal_chronic = st.selectbox(
            "Insuffisance rénale chronique",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

        inmsupr = st.selectbox(
            "Immunosuppression",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

        other_disease = st.selectbox(
            "Autres maladies",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

        tobacco = st.selectbox(
            "Tabagisme",
            options=[0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

    st.markdown("---")

    # Bouton de prédiction centré
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        predict_button = st.button(
            "🔮 PRÉDIRE LE RISQUE",
            use_container_width=True
        )

    if predict_button:
        # Préparer les données patient
        patient_data = {
            'age': age,
            'sex': sex,
            'pregnant': pregnant,
            'pneumonia': pneumonia,
            'diabetes': diabetes,
            'copd': copd,
            'asthma': asthma,
            'inmsupr': inmsupr,
            'hipertension': hipertension,
            'other_disease': other_disease,
            'cardiovascular': cardiovascular,
            'obesity': obesity,
            'renal_chronic': renal_chronic,
            'tobacco': tobacco
        }

        # Animation de chargement
        with st.spinner('🔮 Analyse en cours...'):
            progress_bar = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress_bar.progress(i + 1)

            # Prédire
            result = predict_risk(model, scaler, patient_data)

            progress_bar.empty()

        if result is None:
            st.error("❌ Erreur lors de la prédiction")
        else:
            # Afficher le résultat
            st.markdown("<br>", unsafe_allow_html=True)

            prediction = result['prediction']
            proba_high = result['proba_high_risk']
            proba_low = result['proba_low_risk']

            if prediction == 1:
                st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%); color: white;">
                    <h2 style="color: white; text-align: center;">🚨 HAUT RISQUE DÉTECTÉ</h2>
                    <h1 style="color: white; text-align: center; font-size: 4rem;">{proba_high * 100:.1f}%</h1>
                    <p style="text-align: center; font-size: 1.2rem;">
                        Ce patient présente un <strong>risque élevé</strong> de complications COVID-19.
                        Une surveillance médicale étroite est recommandée.
                    </p>
                </div>
                """, unsafe_allow_html=True)

                st.warning("""
                ⚠️ **Recommandations cliniques :**
                - Surveillance médicale rapprochée
                - Suivi des paramètres vitaux
                - Préparation pour hospitalisation potentielle
                - Surveillance de la saturation en oxygène
                """)

            else:
                st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #51cf66 0%, #37b24d 100%); color: white;">
                    <h2 style="color: white; text-align: center;">✅ FAIBLE RISQUE</h2>
                    <h1 style="color: white; text-align: center; font-size: 4rem;">{proba_low * 100:.1f}%</h1>
                    <p style="text-align: center; font-size: 1.2rem;">
                        Ce patient présente un <strong>faible risque</strong> de complications graves.
                        Surveillance standard recommandée.
                    </p>
                </div>
                """, unsafe_allow_html=True)

                st.success("""
                ✅ **Recommandations :**
                - Surveillance standard
                - Repos et hydratation
                - Isolement selon protocole
                - Consulter si symptômes s'aggravent
                """)

            # Graphique des probabilités
            st.markdown("### 📊 Détail des Probabilités")
            fig = create_probability_chart(proba_low, proba_high)
            st.plotly_chart(fig, use_container_width=True)

            # Profil du patient
            st.markdown("### 👤 Profil du Patient")

            demo_text, risk_text, comorbidities_list = format_patient_profile(
                patient_data, result
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.info(demo_text)

            with col2:
                st.info(risk_text)

            with col3:
                comorb_text = "**Comorbidités Présentes**\n"
                if comorbidities_list:
                    comorb_text += "\n".join(['- ' + c for c in comorbidities_list])
                else:
                    comorb_text += "Aucune"
                st.info(comorb_text)

elif page == "📊 Analyse des Données":

    if data is None:
        st.warning("Données de référence non disponibles.")
    else:
        st.markdown("### 📊 Analyse Exploratoire des Données")

        # Onglets pour différentes analyses
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Vue d'ensemble", "👥 Démographie", "🏥 Comorbidités", "🎯 Risque"])

        with tab1:
            st.markdown("#### 📈 Statistiques Générales")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Patients", f"{len(data):,}")

            with col2:
                st.metric("Âge Moyen", f"{data['AGE'].mean():.1f} ans")

            with col3:
                high_risk_pct = (data['HAUT_RISQUE'] == 1).sum() / len(data) * 100
                st.metric("Haut Risque", f"{high_risk_pct:.1f}%")

            with col4:
                avg_comorbidities = data['nb_comorbidites'].mean()
                st.metric("Comorbidités Moy.", f"{avg_comorbidities:.1f}")

            # Distribution de l'âge
            st.markdown("#### Distribution de l'Âge")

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

            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.markdown("#### 👥 Analyse Démographique")

            col1, col2 = st.columns(2)

            with col1:
                # Distribution par sexe
                sex_dist = data['SEX'].value_counts()

                fig = go.Figure(data=[go.Pie(
                    labels=['Femmes', 'Hommes'],
                    values=sex_dist.values,
                    hole=0.4,
                    marker_colors=['#ff6b9d', '#4facfe']
                )])

                fig.update_layout(
                    title='Répartition par Sexe',
                    template='plotly_white',
                    font=dict(family="Poppins"),
                    height=400
                )

                st.plotly_chart(fig, use_container_width=True)

            with col2:
                # Âge par sexe
                fig = px.box(
                    data,
                    x='SEX',
                    y='AGE',
                    title='Distribution de l\'Âge par Sexe',
                    labels={'SEX': 'Sexe', 'AGE': 'Âge (années)'},
                    color='SEX',
                    color_discrete_map={0: '#ff6b9d', 1: '#4facfe'}
                )

                fig.update_layout(
                    template='plotly_white',
                    font=dict(family="Poppins"),
                    height=400,
                    showlegend=False
                )

                fig.update_xaxes(ticktext=['Femmes', 'Hommes'], tickvals=[0, 1])

                st.plotly_chart(fig, use_container_width=True)

        with tab3:
            st.markdown("#### 🏥 Prévalence des Comorbidités")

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

            st.plotly_chart(fig, use_container_width=True)

            # Matrice de corrélation
            st.markdown("#### Corrélations entre Comorbidités")

            corr_matrix = data[comorbidites].corr()

            fig = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=comorbidites,
                y=comorbidites,
                colorscale='RdBu',
                zmid=0,
                text=corr_matrix.values,
                texttemplate='%{text:.2f}',
                textfont={"size": 10}
            ))

            fig.update_layout(
                title='Matrice de Corrélation des Comorbidités',
                template='plotly_white',
                font=dict(family="Poppins"),
                height=600
            )

            st.plotly_chart(fig, use_container_width=True)

        with tab4:
            st.markdown("#### 🎯 Analyse du Risque")

            # Distribution du risque
            col1, col2 = st.columns(2)

            with col1:
                risk_dist = data['HAUT_RISQUE'].value_counts()

                fig = go.Figure(data=[go.Pie(
                    labels=['Faible Risque', 'Haut Risque'],
                    values=risk_dist.values,
                    hole=0.4,
                    marker_colors=['#51cf66', '#ff6b6b']
                )])

                fig.update_layout(
                    title='Distribution du Risque',
                    template='plotly_white',
                    font=dict(family="Poppins"),
                    height=400
                )

                st.plotly_chart(fig, use_container_width=True)

            with col2:
                # Âge selon risque
                fig = px.box(
                    data,
                    x='HAUT_RISQUE',
                    y='AGE',
                    title='Âge selon le Niveau de Risque',
                    labels={'HAUT_RISQUE': 'Risque', 'AGE': 'Âge (années)'},
                    color='HAUT_RISQUE',
                    color_discrete_map={0: '#51cf66', 1: '#ff6b6b'}
                )

                fig.update_layout(
                    template='plotly_white',
                    font=dict(family="Poppins"),
                    height=400,
                    showlegend=False
                )

                fig.update_xaxes(ticktext=['Faible', 'Haut'], tickvals=[0, 1])

                st.plotly_chart(fig, use_container_width=True)

            # Comorbidités par risque
            st.markdown("#### Nombre de Comorbidités selon le Risque")

            fig = px.histogram(
                data,
                x='nb_comorbidites',
                color='HAUT_RISQUE',
                barmode='group',
                title='Distribution du Nombre de Comorbidités',
                labels={'nb_comorbidites': 'Nombre de Comorbidités',
                        'count': 'Nombre de patients',
                        'HAUT_RISQUE': 'Risque'},
                color_discrete_map={0: '#51cf66', 1: '#ff6b6b'}
            )

            fig.update_layout(
                template='plotly_white',
                font=dict(family="Poppins"),
                height=400,
                legend=dict(title='', orientation='h', y=1.1, x=0.5, xanchor='center')
            )

            st.plotly_chart(fig, use_container_width=True)




elif page == "ℹ️ À Propos":

    st.markdown("### ℹ️ À Propos du Projet")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color:black;">🎓 Contexte Académique</h3>
            <p style="color:black;"><strong>Établissement:</strong> Institut National Polytechnique Houphouët-Boigny (INP-HB)</p>
            <p style="color:black;"><strong>Formation:</strong> Licence 3 Data Analytics Industriels- INPHB</p>
            <p style="color:black;"><strong>Année:</strong> 2025-2026</p>
            <p style="color:black;"><strong>Projet:</strong> Compétition Data Science - Prédiction COVID-19</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="metric-card">
            <h3 style="color:black;">🎯 Objectif du Projet</h3>
            <p style="color:black;">Développer un système de prédiction intelligent capable d'identifier les patients 
            COVID-19 à haut risque de complications nécessitant une hospitalisation, des soins 
            intensifs ou une intubation.</p>

            <p style="color:black;">Cette application vise à assister les professionnels de santé dans la prise de 
            décision clinique et l'allocation optimale des ressources hospitalières.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="metric-card">
            <h3 style="color:black;">📊 Méthodologie</h3>
            <ul>
                <li style="color:black;"><strong>Dataset:</strong> 1,048,575 patients mexicains</li>
                <li style="color:black;"><strong>Features:</strong> 22 variables (démographiques, comorbidités, symptômes)</li>
                <li style="color:black;"><strong>Preprocessing:</strong> Nettoyage, feature engineering</li>
                <li style="color:black;"><strong>Modèles testés:</strong> SVM, Logistic Regression, Naive Bayes, Random Forest</li>
                <li style="color:black;"><strong>Meilleur modèle:</strong> SVM (F1-Score: 70.8%)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color:black;">👨‍💻 Développeur</h3>
            <p style="color:black;"><strong>Nom:</strong> ADJOUMANI</p>
            <p style="color:black;"><strong>Spécialité:</strong> Data Science & Big Data</p>
            <p style="color:black;"><strong>Email:</strong> adjoumanideveloppeurwebmob@gmail.com</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="metric-card">
            <h3 style="color:black;">🛠️ Technologies</h3>
            <ul>
                <li style="color:black;">Python 3.10+</li>
                <li style="color:black;">Streamlit</li>
                <li style="color:black;">Scikit-learn</li>
                <li style="color:black;">Plotly</li>
                <li style="color:black;">Pandas/NumPy</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="metric-card">
            <h3 style="color:black;">📅 Timeline</h3>
            <ul>
                <li style="color:black;">Nov 2025: Collecte données</li>
                <li style="color:black;">Déc 2025: Preprocessing</li>
                <li style="color:black;">Jan 2026: Modélisation</li>
                <li style="color:black;">Jan 2026: Déploiement app</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Performance du modèle
    st.markdown("### 📈 Détails des Performances")

    performance_data = {
        'Métrique': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC'],
        'Score': [0.6367, 0.6697, 0.7508, 0.7079, 0.6731],
        'Interprétation': [
            'Précision globale du modèle',
            'Fiabilité des prédictions positives',
            'Capacité à détecter les vrais positifs',
            'Équilibre precision-recall',
            'Capacité de discrimination'
        ]
    }

    df_perf = pd.DataFrame(performance_data)

    fig = go.Figure(data=[
        go.Bar(
            x=df_perf['Métrique'],
            y=df_perf['Score'],
            marker_color='#667eea',
            text=[f'{s:.1%}' for s in df_perf['Score']],
            textposition='outside',
            hovertext=df_perf['Interprétation'],
            hoverinfo='text+y'
        )
    ])

    fig.update_layout(
        title='Métriques de Performance du Modèle SVM',
        yaxis_title='Score',
        yaxis=dict(range=[0, 1]),
        template='plotly_white',
        font=dict(family="Poppins"),
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    # Limites et améliorations
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color:black;">⚠️ Limites du Modèle</h3>
            <ul>
                <li style="color:black;">Recall de 65.6% insuffisant pour décisions cliniques critiques</li>
                <li style="color:black;">34.4% de faux négatifs (patients à risque non détectés)</li>
                <li style="color:black;">Performances limitées par features disponibles</li>
                <li style="color:black;">Dataset spécifique au Mexique (généralisation?)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color:black;">🚀 Pistes d'Amélioration</h3>
            <ul>
                <li style="color:black;">Enrichir avec données biologiques (analyses sanguines)</li>
                <li style="color:black;">Ajouter imagerie médicale (radiographies)</li>
                <li style="color:black;">Ajuster seuil de décision pour privilégier Recall</li>
                <li style="color:black;">Tester deep learning (réseaux de neurones)</li>
                <li style="color:black;">Validation sur datasets d'autres pays</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

show_footer()