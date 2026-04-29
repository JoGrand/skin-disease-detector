# app/app.py

import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import os
import sys

sys.path.append('../src')
from model import create_model

# ================================
# CONFIGURATION DE LA PAGE
# ================================
st.set_page_config(
    page_title="🏥 Détection Maladies Cutanées",
    page_icon="🔬",
    layout="wide"
)

# ================================
# CHARGEMENT DU MODÈLE
# ================================
@st.cache_resource
def charger_modele():
    device = torch.device('cpu')
    modele = create_model(num_classes=7)
    modele.load_state_dict(
        torch.load('../models/best_model.pth', map_location=device)
    )
    modele.eval()
    return modele, device

# ================================
# DICTIONNAIRE DES MALADIES
# ================================
INFO_MALADIES = {
    'akiec': {
        'nom': 'Kératose Actinique',
        'description': 'Lésion précancéreuse causée par exposition au soleil.',
        'risque': '⚠️ Modéré',
        'couleur': '#FFA500'
    },
    'bcc': {
        'nom': 'Carcinome Basocellulaire',
        'description': 'Forme la plus fréquente de cancer de la peau.',
        'risque': '🔴 Élevé',
        'couleur': '#FF4444'
    },
    'bkl': {
        'nom': 'Lésion Bénigne Kératosique',
        'description': 'Lésion bénigne, sans risque pour la santé.',
        'risque': '🟢 Faible',
        'couleur': '#44BB44'
    },
    'df': {
        'nom': 'Dermatofibrome',
        'description': 'Tumeur bénigne du derme, généralement sans danger.',
        'risque': '🟢 Faible',
        'couleur': '#44BB44'
    },
    'mel': {
        'nom': 'Mélanome',
        'description': '⚠️ Cancer de la peau le plus dangereux. Consultation urgente !',
        'risque': '🔴 Très Élevé',
        'couleur': '#CC0000'
    },
    'nv': {
        'nom': 'Naevus Mélanocytaire',
        'description': 'Grain de beauté commun, généralement bénin.',
        'risque': '🟢 Faible',
        'couleur': '#44BB44'
    },
    'vasc': {
        'nom': 'Lésion Vasculaire',
        'description': 'Anomalie des vaisseaux sanguins cutanés.',
        'risque': '🟡 Faible à Modéré',
        'couleur': '#FFD700'
    }
}

CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

# ================================
# TRANSFORMATION IMAGE
# ================================
def preparer_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return transform(image).unsqueeze(0)

# ================================
# PRÉDICTION
# ================================
def predire(image, modele, device):
    tensor = preparer_image(image).to(device)
    
    with torch.no_grad():
        outputs = modele(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
    
    probs_numpy = probs.cpu().numpy()
    classe_idx = probs_numpy.argmax()
    classe = CLASSES[classe_idx]
    confiance = probs_numpy[classe_idx] * 100
    
    return classe, confiance, probs_numpy

# ================================
# INTERFACE
# ================================
def main():
    
    # Titre
    st.title("🔬 Détection de Maladies Cutanées")
    st.markdown("### Analyse par Intelligence Artificielle")
    
    # Avertissement médical
    st.warning("""
    ⚠️ **Avertissement médical** : Cet outil est à titre éducatif uniquement.
    Il ne remplace pas un diagnostic médical professionnel.
    Consultez toujours un dermatologue pour un diagnostic.
    """)
    
    st.markdown("---")
    
    # Layout en colonnes
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📸 Charger une Image")
        
        uploaded_file = st.file_uploader(
            "Choisir une image de lésion cutanée",
            type=['jpg', 'jpeg', 'png'],
            help="Formats acceptés : JPG, JPEG, PNG"
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Image chargée", use_column_width=True)
            
            if st.button("🔍 Analyser", type="primary", use_container_width=True):
                
                with st.spinner("Analyse en cours..."):
                    modele, device = charger_modele()
                    classe, confiance, probs = predire(image, modele, device)
                
                info = INFO_MALADIES[classe]
                
                with col2:
                    st.subheader("📊 Résultats de l'Analyse")
                    
                    # Résultat principal
                    st.markdown(f"""
                    <div style="
                        background-color: {info['couleur']}20;
                        border-left: 5px solid {info['couleur']};
                        padding: 20px;
                        border-radius: 10px;
                        margin: 10px 0;
                    ">
                        <h2 style="color: {info['couleur']};">{info['nom']}</h2>
                        <p style="font-size: 16px;">{info['description']}</p>
                        <p><strong>Niveau de risque :</strong> {info['risque']}</p>
                        <p><strong>Confiance :</strong> {confiance:.1f}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Barre de confiance
                    st.progress(confiance / 100)
                    
                    # Toutes les probabilités
                    st.subheader("📈 Probabilités par classe")
                    
                    for i, (cls, prob) in enumerate(zip(CLASSES, probs)):
                        col_a, col_b = st.columns([3, 1])
                        nom_court = INFO_MALADIES[cls]['nom']
                        with col_a:
                            st.progress(float(prob), text=nom_court)
                        with col_b:
                            st.write(f"{prob*100:.1f}%")
    
    # Si pas d'image
    if not uploaded_file:
        with col2:
            st.info("👈 Chargez une image pour commencer l'analyse")
            
            st.subheader("ℹ️ Maladies détectables")
            for cls, info in INFO_MALADIES.items():
                st.markdown(f"- **{info['nom']}** {info['risque']}")

if __name__ == "__main__":
    main()
