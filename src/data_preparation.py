# src/data_preparation.py
# ============================================

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

# ============================================
# CONFIGURATION
# ============================================
CONFIG = {
    'train_dir'    : 'data/raw/train',
    'test_dir'     : 'data/raw/test',
    'image_size'   : 224,
    'batch_size'   : 128,
    'num_workers'  : 4,
    'val_split'    : 0.2,      # 20% pour validation
}
# 
# ============================================
# TRANSFORMATIONS
# ============================================

# Train : avec augmentation pour mieux apprendre
train_transform = transforms.Compose([
    transforms.Resize((CONFIG['image_size'], 
                       CONFIG['image_size'])),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Test/Val : sans augmentation
test_transform = transforms.Compose([
    transforms.Resize((CONFIG['image_size'], 
                       CONFIG['image_size'])),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================
# FONCTION PRINCIPALE
# ============================================
def get_dataloaders():
    """
    Charge et retourne les DataLoaders
    train, validation et test
    """
    
    print("📂 Chargement du dataset Dermnet...")
    
    # Charger dataset complet train
    full_train = datasets.ImageFolder(
        root=CONFIG['train_dir'],
        transform=train_transform
    )
    
    # Charger dataset test
    test_dataset = datasets.ImageFolder(
        root=CONFIG['test_dir'],
        transform=test_transform
    )
    
    # Séparer train en train + validation
    total_size = len(full_train)
    val_size   = int(total_size * CONFIG['val_split'])
    train_size = total_size - val_size
    
    train_dataset, val_dataset = random_split(
        full_train, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Appliquer transform test à la validation
    val_dataset.dataset.transform = test_transform
    
    # Créer les DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers']
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers']
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers']
    )
    
    # Infos utiles
    classes     = full_train.classes
    num_classes = len(classes)
    
    print(f"✅ Dataset chargé !")
    print(f"   📸 Train      : {train_size} images")
    print(f"   📸 Validation : {val_size} images")
    print(f"   📸 Test       : {len(test_dataset)} images")
    print(f"   🏷️  Classes    : {num_classes}")
    
    return train_loader, val_loader, test_loader, \
           classes, num_classes


# ============================================
# TEST
# ============================================
if __name__ == "__main__":
    train_loader, val_loader, test_loader, \
    classes, num_classes = get_dataloaders()
    
    # Vérifier un batch
    images, labels = next(iter(train_loader))
    print(f"\n🔍 Shape d'un batch :")
    print(f"   Images : {images.shape}")
    print(f"   Labels : {labels.shape}")
    print(f"\n📋 Liste des classes :")
    for i, c in enumerate(classes):
        print(f"   {i:2d}. {c}")
