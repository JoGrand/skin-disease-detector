# 🔬 Skin Disease Detector

[![Python](https://img.shields.io/badge/Python-3.10-blue)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-red)]()
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28-green)]()

Détection automatique de **23 maladies cutanées** 
via Deep Learning (ResNet50 + Transfer Learning)

## 🎯 Résultats
| Métrique   | Score  |
|------------|--------|
| Accuracy   | ~50%   |
| Dataset    | Dermnet|
| Classes    | 23     |
| Images     | 19 500 |

## 🚀 Installation
```bash
git clone https://github.com/JoGrand/skin-disease-detector
cd skin-disease-detector
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 💻 Utilisation
```bash
# 1. Entraîner
python src/train.py

# 2. Évaluer
python src/evaluate.py

# 3. Application web
cd app && streamlit run app.py
```

## 🏗️ Architecture
```
ResNet50 (ImageNet) → Frozen Layers
         ↓
  Linear(2048→512) + ReLU + Dropout
         ↓
    Linear(512→23)
         ↓
   23 Classes Dermnet
```

## ⚠️ Disclaimer
Usage éducatif uniquement. 
Ne remplace pas un médecin dermatologue.
