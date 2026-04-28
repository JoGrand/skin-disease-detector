# src/train.py
# ============================================

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import json
import time
import os
from tqdm import tqdm

# Importer nos modules
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.data_preparation import get_dataloaders
from src.model import create_model, unfreeze_model

# ============================================
# CONFIGURATION
# ============================================
CONFIG = {
    'num_classes'  : 23,
    'num_epochs'   : 20,
    'learning_rate': 0.001,
    'patience'     : 5,      # Early stopping
    'unfreeze_epoch': 10,    # Epoch pour fine-tuning
    'save_path'    : 'models/best_model.pth',
    'results_dir'  : 'results/',
}

# ============================================
# DEVICE (GPU ou CPU)
# ============================================
device = torch.device('cuda' if torch.cuda.is_available() 
                               else 'cpu')
print(f"💻 Device utilisé : {device}")
if device.type == 'cuda':
    print(f"   GPU : {torch.cuda.get_device_name(0)}")


# ============================================
# FONCTION TRAIN 1 EPOCH
# ============================================
def train_one_epoch(model, loader, criterion, 
                    optimizer, device):
    model.train()
    
    running_loss    = 0.0
    correct         = 0
    total           = 0
    
    pbar = tqdm(loader, desc='Training', leave=False)
    
    for images, labels in pbar:
        # Envoyer sur GPU/CPU
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistiques
        running_loss += loss.item()
        _, predicted  = outputs.max(1)
        total        += labels.size(0)
        correct      += predicted.eq(labels).sum().item()
        
        # Mettre à jour la barre
        pbar.set_postfix({
            'loss': f'{loss.item():.3f}',
            'acc' : f'{100.*correct/total:.1f}%'
        })
    
    epoch_loss = running_loss / len(loader)
    epoch_acc  = 100. * correct / total
    
    return epoch_loss, epoch_acc


# ============================================
# FONCTION VALIDATION
# ============================================
def validate(model, loader, criterion, device):
    model.eval()
    
    running_loss = 0.0
    correct      = 0
    total        = 0
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Validation', leave=False)
        
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss    = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted  = outputs.max(1)
            total        += labels.size(0)
            correct      += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / len(loader)
    epoch_acc  = 100. * correct / total
    
    return epoch_loss, epoch_acc


# ============================================
# GRAPHIQUE TRAINING HISTORY
# ============================================
def plot_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    ax1.plot(epochs, history['train_loss'], 
             'b-o', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'],   
             'r-o', label='Val Loss',   linewidth=2)
    ax1.set_title('Loss par Epoch', fontsize=13)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy
    ax2.plot(epochs, history['train_acc'], 
             'b-o', label='Train Acc', linewidth=2)
    ax2.plot(epochs, history['val_acc'],   
             'r-o', label='Val Acc',   linewidth=2)
    ax2.set_title('Accuracy par Epoch', fontsize=13)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Training History - Skin Disease Detector',
                 fontsize=15, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(CONFIG['results_dir'], 
                             'training_history.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✅ Graphique sauvegardé : {save_path}")


# ============================================
# BOUCLE PRINCIPALE
# ============================================
def train():
    os.makedirs('models',  exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # 1. Charger données
    print("\n" + "="*50)
    print("📂 CHARGEMENT DES DONNÉES")
    print("="*50)
    train_loader, val_loader, test_loader, \
    classes, num_classes = get_dataloaders()
    
    # 2. Créer modèle
    print("\n" + "="*50)
    print("🏗️  CRÉATION DU MODÈLE")
    print("="*50)
    model = create_model(num_classes=num_classes)
    model = model.to(device)
    
    # 3. Loss et Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, 
               model.parameters()),
        lr=CONFIG['learning_rate']
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        patience=3, 
        factor=0.5,
        verbose=True
    )
    
    # 4. Entraînement
    print("\n" + "="*50)
    print("🚀 DÉBUT DE L'ENTRAÎNEMENT")
    print("="*50)
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss'  : [], 'val_acc'  : []
    }
    
    best_val_acc  = 0.0
    patience_cpt  = 0
    start_time    = time.time()
    
    for epoch in range(1, CONFIG['num_epochs'] + 1):
        print(f"\n📌 Epoch {epoch}/{CONFIG['num_epochs']}")
        print("-" * 40)
        
        # Fine-tuning après N epochs
        if epoch == CONFIG['unfreeze_epoch']:
            print("🔥 Activation du Fine-tuning !")
            model     = unfreeze_model(model, layers=3)
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, 
                       model.parameters()),
                lr=CONFIG['learning_rate'] / 10
            )
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Validation
        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )
        
        # Scheduler
        scheduler.step(val_loss)
        
        # Sauvegarder historique
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Afficher résultats
        print(f"   Train → Loss: {train_loss:.4f} | "
              f"Acc: {train_acc:.2f}%")
        print(f"   Val   → Loss: {val_loss:.4f} | "
              f"Acc: {val_acc:.2f}%")
        
        # Sauvegarder meilleur modèle
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch'      : epoch,
                'model_state': model.state_dict(),
                'optimizer'  : optimizer.state_dict(),
                'val_acc'    : val_acc,
                'classes'    : classes,
            }, CONFIG['save_path'])
            print(f"   💾 Meilleur modèle sauvegardé ! "
                  f"(Val Acc: {val_acc:.2f}%)")
            patience_cpt = 0
        else:
            patience_cpt += 1
            print(f"   ⏳ Patience : {patience_cpt}/"
                  f"{CONFIG['patience']}")
        
        # Early stopping
        if patience_cpt >= CONFIG['patience']:
            print(f"\n🛑 Early Stopping après {epoch} epochs")
            break
    
    # Temps total
    total_time = time.time() - start_time
    print(f"\n⏱️  Temps total : "
          f"{total_time/60:.1f} minutes")
    print(f"🏆 Meilleure Val Accuracy : {best_val_acc:.2f}%")
    
    # Sauvegarder historique
    with open('results/history.json', 'w') as f:
        json.dump(history, f)
    
    # Graphique
    plot_history(history)
    
    return model, test_loader, classes


# ============================================
# LANCER L'ENTRAÎNEMENT
# ============================================
if __name__ == "__main__":
    model, test_loader, classes = train()
    print("\n✅ Entraînement terminé !")
    print(f"💾 Modèle sauvegardé : {CONFIG['save_path']}")
