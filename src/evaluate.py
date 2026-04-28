# src/evaluate.py
# ============================================

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, 
                              confusion_matrix,
                              accuracy_score)
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.data_preparation import get_dataloaders
from src.model import create_model

device = torch.device('cuda' if torch.cuda.is_available() 
                               else 'cpu')

def evaluate_model(model_path='models/best_model.pth'):
    
    print("📂 Chargement du modèle...")
    
    # Charger checkpoint
    checkpoint = torch.load(model_path, 
                            map_location=device)
    classes     = checkpoint['classes']
    num_classes = len(classes)
    
    # Recréer modèle
    model = create_model(num_classes=num_classes, 
                         pretrained=False)
    model.load_state_dict(checkpoint['model_state'])
    model = model.to(device)
    model.eval()
    
    print(f"✅ Modèle chargé ! "
          f"(Val Acc entraînement: "
          f"{checkpoint['val_acc']:.2f}%)")
    
    # Charger test data
    _, _, test_loader, _, _ = get_dataloaders()
    
    # Prédictions
    print("\n🔍 Évaluation sur le test set...")
    all_preds  = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images  = images.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Métriques
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"\n🎯 Test Accuracy : {accuracy*100:.2f}%")
    
    # Rapport détaillé
    print("\n📊 Rapport de classification :")
    # Raccourcir noms des classes
    short_classes = [c[:25] for c in classes]
    report = classification_report(
        all_labels, all_preds, 
        target_names=short_classes
    )
    print(report)
    
    # Sauvegarder rapport
    with open('results/classification_report.txt', 'w') as f:
        f.write(f"Test Accuracy : {accuracy*100:.2f}%\n\n")
        f.write(report)
    
    # Matrice de confusion
    plot_confusion_matrix(all_labels, all_preds, 
                          short_classes)
    
    return accuracy, all_preds, all_labels


def plot_confusion_matrix(labels, preds, classes):
    cm = confusion_matrix(labels, preds)
    
    # Normaliser (pourcentages)
    cm_norm = cm.astype('float') / \
              cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(16, 14))
    
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt='.1%',
        cmap='Blues',
        xticklabels=classes,
        yticklabels=classes,
        ax=ax
    )
    
    ax.set_xlabel('Prédit', fontsize=12)
    ax.set_ylabel('Réel',   fontsize=12)
    ax.set_title('Matrice de Confusion - Skin Disease Detector',
                 fontsize=14, fontweight='bold')
    
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    
    plt.savefig('results/confusion_matrix.png', 
                dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Matrice de confusion sauvegardée !")


if __name__ == "__main__":
    evaluate_model()
