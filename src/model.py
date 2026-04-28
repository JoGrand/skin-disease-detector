# src/model.py
# ============================================

import torch
import torch.nn as nn
from torchvision import models

def create_model(num_classes, pretrained=True):
    """
    Crée un ResNet50 avec Transfer Learning
    
    Architecture :
    ResNet50 (ImageNet) → Couches gelées
         ↓
    Linear(2048 → 512)
         ↓ ReLU + Dropout(0.5)
    Linear(512 → num_classes)
         ↓ 
    Softmax → Prédiction
    """
    
    print("🏗️  Création du modèle ResNet50...")
    
    # Charger ResNet50 pré-entraîné
    if pretrained:
        weights = models.ResNet50_Weights.IMAGENET1K_V1
        model   = models.resnet50(weights=weights)
        print("   ✅ Poids ImageNet chargés")
    else:
        model = models.resnet50(weights=None)
    
    # ❄️ Geler toutes les couches
    for param in model.parameters():
        param.requires_grad = False

    # ✅ Après : dégeler les derniers blocs
    # for name, param in modele.named_parameters():
    #     if 'layer3' in name or 'layer4' in name:
    #         param.requires_grad = True  # ← Fine-tuning
    #     else:
    #         param.requires_grad = False
    
    # 🔥 Remplacer la dernière couche (classifier)
    in_features = model.fc.in_features  # = 2048
    
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, num_classes)
    )
    
    # Compter les paramètres
    total_params    = sum(p.numel() 
                         for p in model.parameters())
    trainable_params = sum(p.numel() 
                          for p in model.parameters() 
                          if p.requires_grad)
    
    print(f"   📊 Paramètres total     : "
          f"{total_params:,}")
    print(f"   📊 Paramètres entraînés : "
          f"{trainable_params:,}")
    
    return model


def unfreeze_model(model, layers=3):
    """
    Dégèle les dernières couches pour fine-tuning
    Appeler après quelques epochs d'entraînement
    """
    children = list(model.children())
    
    for child in children[-layers:]:
        for param in child.parameters():
            param.requires_grad = True
    
    trainable = sum(p.numel() 
                   for p in model.parameters() 
                   if p.requires_grad)
    print(f"🔥 Fine-tuning activé - "
          f"Paramètres entraînés : {trainable:,}")
    
    return model


if __name__ == "__main__":
    model = create_model(num_classes=23)
    print(f"\n✅ Modèle créé avec succès !")
    
    # Test avec une image factice
    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    print(f"   Input  shape : {x.shape}")
    print(f"   Output shape : {out.shape}")
    print(f"   → {out.shape[1]} classes prédites")
