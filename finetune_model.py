"""
Script de fine-tuning d'un modèle ResNet50 pré-entraîné ImageNet sur xView (3 classes)
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler
from torchvision import datasets, transforms, models
from pathlib import Path
from tqdm import tqdm
import numpy as np
import random
from collections import Counter
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

# Chemins
BASE_DIR = Path(__file__).parent
CROPS_DIR = BASE_DIR / "crops"
MODEL_SAVE_PATH = BASE_DIR / "models" / "resnet50_xview_3classes.pth"
FIGURES_DIR = BASE_DIR / "figures"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Hyperparamètres
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
NUM_CLASSES = 3

# Proportions de split (sur les crops labelisés)
TRAIN_RATIO = 0.60  # 60% pour l'entraînement
VAL_RATIO = 0.10    # 10% pour la validation (pendant l'entraînement)
CALIB_RATIO = 0.15  # 15% pour la calibration conforme (APRES entraînement)
TEST_RATIO = 0.15   # 15% pour le test final

# Device (GPU si disponible, sinon CPU)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Reproductibilité
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# Noms des classes
CLASS_NAMES = ["Aircrafts", "Cars", "Ships"]


# ============================================================
# TRANSFORMS (prétraitement des images)
# ============================================================

# Pour l'entraînement : data augmentation pour éviter l'overfitting
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),      # Flip horizontal aléatoire
    transforms.RandomRotation(15),           # Rotation ±15°
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Variation couleurs
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],  # Normalisation ImageNet
                         std=[0.229, 0.224, 0.225])
])

# Pour validation/test : pas d'augmentation
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# ============================================================
# CRÉATION DU MODÈLE
# ============================================================

def create_model(num_classes, pretrained=True):
    """
    Charge ResNet50 pré-entraîné et modifie la dernière couche pour nos 3 classes.
    """
    print(f"Chargement de ResNet50 (pretrained={pretrained})...")
    
    # Charger le modèle pré-entraîné sur ImageNet
    if pretrained:
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    else:
        model = models.resnet50(weights=None)
    
    # GELER les couches de base (on ne les entraîne pas)
    # Avantage : entraînement plus rapide, moins de risque d'overfitting
    for param in model.parameters():
        param.requires_grad = False
    
    # REMPLACER la dernière couche (fc = fully connected)
    # Avant : 2048 features → 1000 classes ImageNet
    # Après : 2048 features → 3 classes xView
    num_features = model.fc.in_features  # = 2048
    model.fc = nn.Sequential(
        nn.Dropout(0.5),  # Régularisation pour éviter overfitting
        nn.Linear(num_features, num_classes)
    )
    
    # La nouvelle couche est entraînable par défaut
    
    return model


# ============================================================
# FONCTIONS D'ENTRAÎNEMENT
# ============================================================

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Entraîne le modèle pour une époque."""
    model.train()  # Mode entraînement
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()        # Reset des gradients
        outputs = model(inputs)      # Forward pass
        loss = criterion(outputs, labels)  # Calcul de la loss
        loss.backward()              # Backward pass (calcul des gradients)
        optimizer.step()             # Mise à jour des poids
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss/len(train_loader):.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    return running_loss / len(train_loader), 100. * correct / total


def evaluate(model, data_loader, criterion, device):
    """Évalue le modèle sur un dataset (sans entraînement)."""
    model.eval()  # Mode évaluation
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():  # Pas de calcul de gradient
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(data_loader), 100. * correct / total


def get_predictions(model, data_loader, device):
    """Récupère toutes les prédictions et labels réels."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    return np.array(all_labels), np.array(all_preds)


def plot_training_curves(history, save_path):
    """Trace les courbes de loss et accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Style général (avec fallback si le style n'existe pas)
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except OSError:
        try:
            plt.style.use('seaborn-whitegrid')
        except OSError:
            pass  # Utiliser le style par défaut
    
    colors = {'train': '#2E86AB', 'val': '#E94F37'}  # Bleu et rouge
    
    # Courbe de Loss
    ax1 = axes[0]
    ax1.plot(epochs, history['train_loss'], 'o-', color=colors['train'], 
             linewidth=2, markersize=6, label='Train')
    ax1.plot(epochs, history['val_loss'], 's-', color=colors['val'], 
             linewidth=2, markersize=6, label='Validation')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Evolution de la Loss', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=11)
    ax1.set_xticks(epochs)
    ax1.grid(True, alpha=0.3)
    
    # Courbe d'Accuracy
    ax2 = axes[1]
    ax2.plot(epochs, history['train_acc'], 'o-', color=colors['train'], 
             linewidth=2, markersize=6, label='Train')
    ax2.plot(epochs, history['val_acc'], 's-', color=colors['val'], 
             linewidth=2, markersize=6, label='Validation')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Evolution de l\'Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=11)
    ax2.set_xticks(epochs)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()  # Fermer pour éviter affichage interactif
    print(f"Courbes sauvegardées dans: {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Trace la matrice de confusion."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Couleurs
    cmap = plt.cm.Blues
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax, shrink=0.8)
    
    # Labels
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           ylabel='Classe réelle',
           xlabel='Classe prédite')
    ax.set_title('Matrice de Confusion (Test Set)', fontsize=14, fontweight='bold')
    
    # Rotation des labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    # Ajouter les valeurs dans les cellules
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha='center', va='center', fontsize=14, fontweight='bold',
                    color='white' if cm[i, j] > thresh else 'black')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()  # Fermer pour éviter affichage interactif
    print(f"Matrice de confusion sauvegardée dans: {save_path}")
    
    return cm


def save_training_history(history, save_dir):
    """Sauvegarde l'historique d'entraînement en CSV."""
    df = pd.DataFrame({
        'epoch': range(1, len(history['train_loss']) + 1),
        'train_loss': history['train_loss'],
        'train_acc': history['train_acc'],
        'val_loss': history['val_loss'],
        'val_acc': history['val_acc']
    })
    
    # CSV
    csv_path = save_dir / "training_history.csv"
    df.to_csv(csv_path, index=False, float_format='%.4f')
    print(f"Historique sauvegardé dans: {csv_path}")
    
    # LaTeX
    tex_path = save_dir / "training_history.tex"
    latex_table = df.to_latex(
        index=False,
        float_format='%.4f',
        caption='Historique d\'entraînement par époque',
        label='tab:training_history',
        column_format='ccccc'
    )
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(latex_table)
    print(f"Table LaTeX sauvegardée dans: {tex_path}")
    
    return df


def save_classification_metrics(y_true, y_pred, class_names, test_acc, test_loss, save_dir):
    """Sauvegarde les métriques de classification en CSV et LaTeX."""
    # Récupérer le rapport sous forme de dict
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    # Créer un DataFrame pour les métriques par classe
    rows = []
    for cls_name in class_names:
        rows.append({
            'Classe': cls_name,
            'Precision': report[cls_name]['precision'],
            'Recall': report[cls_name]['recall'],
            'F1-score': report[cls_name]['f1-score'],
            'Support': int(report[cls_name]['support'])
        })
    
    # Ajouter les moyennes
    rows.append({
        'Classe': 'Macro avg',
        'Precision': report['macro avg']['precision'],
        'Recall': report['macro avg']['recall'],
        'F1-score': report['macro avg']['f1-score'],
        'Support': int(report['macro avg']['support'])
    })
    rows.append({
        'Classe': 'Weighted avg',
        'Precision': report['weighted avg']['precision'],
        'Recall': report['weighted avg']['recall'],
        'F1-score': report['weighted avg']['f1-score'],
        'Support': int(report['weighted avg']['support'])
    })
    
    df_metrics = pd.DataFrame(rows)
    
    # CSV
    csv_path = save_dir / "classification_metrics.csv"
    df_metrics.to_csv(csv_path, index=False, float_format='%.4f')
    print(f"Métriques sauvegardées dans: {csv_path}")
    
    # LaTeX
    tex_path = save_dir / "classification_metrics.tex"
    latex_table = df_metrics.to_latex(
        index=False,
        float_format='%.3f',
        caption=f'Métriques de classification sur le Test Set (Accuracy: {test_acc:.2f}%, Loss: {test_loss:.4f})',
        label='tab:classification_metrics',
        column_format='lcccc'
    )
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(latex_table)
    print(f"Table LaTeX sauvegardée dans: {tex_path}")
    
    return df_metrics


def save_confusion_matrix_table(cm, class_names, save_dir):
    """Sauvegarde la matrice de confusion en CSV et LaTeX."""
    df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)
    df_cm.index.name = 'Réel / Prédit'
    
    # CSV
    csv_path = save_dir / "confusion_matrix.csv"
    df_cm.to_csv(csv_path)
    print(f"Matrice de confusion sauvegardée dans: {csv_path}")
    
    # LaTeX
    tex_path = save_dir / "confusion_matrix.tex"
    latex_table = df_cm.to_latex(
        caption='Matrice de confusion sur le Test Set',
        label='tab:confusion_matrix',
        column_format='l' + 'c' * len(class_names)
    )
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(latex_table)
    print(f"Table LaTeX sauvegardée dans: {tex_path}")
    
    return df_cm


# ============================================================
# MAIN
# ============================================================

def main():
    print("="*60)
    print("FINE-TUNING ResNet50 sur xView (3 classes)")
    print("="*60)
    print(f"Device: {DEVICE}")
    print(f"Crops directory: {CROPS_DIR}")
    print()
    
    # Vérifier que le dossier crops existe
    if not CROPS_DIR.exists():
        print(f"ERREUR: Le dossier {CROPS_DIR} n'existe pas!")
        print("Exécutez d'abord extract_crops.py")
        return
    
    # ========================================
    # ÉTAPE 1 : Charger le dataset
    # ========================================
    print("Chargement du dataset...")
    
    # ImageFolder charge automatiquement les images organisées par dossiers
    # crops/0_Aircrafts/ → classe 0
    # crops/1_Cars/      → classe 1
    # crops/2_Ships/     → classe 2
    
    # Dataset avec augmentation (pour le train)
    full_dataset_train = datasets.ImageFolder(CROPS_DIR, transform=train_transform)
    # Dataset sans augmentation (pour val/calib/test)
    full_dataset_eval = datasets.ImageFolder(CROPS_DIR, transform=eval_transform)
    
    print(f"Nombre total d'images: {len(full_dataset_train)}")
    print(f"Classes détectées: {full_dataset_train.classes}")
    
    # ========================================
    # ÉTAPE 2 : Split Train / Val / Calib / Test
    # ========================================
    total_size = len(full_dataset_train)
    train_size = int(TRAIN_RATIO * total_size)
    val_size = int(VAL_RATIO * total_size)
    calib_size = int(CALIB_RATIO * total_size)
    test_size = total_size - train_size - val_size - calib_size
    
    print(f"\nSplit des données:")
    print(f"  - Train: {train_size} images ({TRAIN_RATIO*100:.0f}%)")
    print(f"  - Val: {val_size} images ({VAL_RATIO*100:.0f}%) - pour l'entraînement")
    print(f"  - Calibration: {calib_size} images ({CALIB_RATIO*100:.0f}%) - pour la prédiction conforme")
    print(f"  - Test: {test_size} images ({TEST_RATIO*100:.0f}%)")
    
    # Générer les indices pour le split
    indices = list(range(total_size))
    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(total_size, generator=generator).tolist()
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    calib_indices = indices[train_size + val_size:train_size + val_size + calib_size]
    test_indices = indices[train_size + val_size + calib_size:]
    
    # Créer les Subsets avec le bon transform
    from torch.utils.data import Subset
    train_dataset = Subset(full_dataset_train, train_indices)  # Avec augmentation
    val_dataset = Subset(full_dataset_eval, val_indices)       # Sans augmentation
    calib_dataset = Subset(full_dataset_eval, calib_indices)   # Sans augmentation
    test_dataset = Subset(full_dataset_eval, test_indices)     # Sans augmentation
    
    # Sauvegarder les indices pour la prédiction conforme
    import json
    indices_path = OUTPUTS_DIR / "split_indices.json"
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(indices_path, 'w') as f:
        json.dump({
            'train_indices': train_indices,
            'val_indices': val_indices,
            'calib_indices': calib_indices,
            'test_indices': test_indices
        }, f)
    print(f"Indices sauvegardés dans: {indices_path}")
    
    # ========================================
    # ÉTAPE 3 : Calculer les poids pour le rééquilibrage
    # ========================================
    # Récupérer les labels du train set
    train_labels = [full_dataset_train.targets[i] for i in train_indices]
    
    # Compter le nombre d'exemples par classe
    class_counts = Counter(train_labels)
    print(f"\nDistribution dans le Train set:")
    for cls_idx, count in sorted(class_counts.items()):
        print(f"  - {CLASS_NAMES[cls_idx]}: {count} images ({100*count/len(train_labels):.1f}%)")
    
    # Calculer les poids pour CrossEntropyLoss
    # poids = total / (nb_classes * nb_exemples_classe)
    # Plus une classe est rare, plus son poids est élevé
    total_samples = len(train_labels)
    class_weights = []
    for i in range(NUM_CLASSES):
        count = class_counts.get(i, 1)  # éviter division par 0
        weight = total_samples / (NUM_CLASSES * count)
        class_weights.append(weight)
    
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    print(f"\nPoids des classes pour la Loss:")
    for i, w in enumerate(class_weights):
        print(f"  - {CLASS_NAMES[i]}: {w:.3f}")
    
    # ========================================
    # ÉTAPE 4 : Créer les DataLoaders
    # ========================================
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    calib_loader = DataLoader(calib_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # ========================================
    # ÉTAPE 5 : Créer le modèle
    # ========================================
    model = create_model(NUM_CLASSES, pretrained=True)
    model = model.to(DEVICE)
    
    # Loss function : CrossEntropy PONDÉRÉE par les poids de classe
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    
    # Optimizer : Adam (seulement sur la dernière couche)
    optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)
    
    # Scheduler : réduire le learning rate après 5 époques
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    
    # ========================================
    # ÉTAPE 6 : Entraînement
    # ========================================
    print("\n" + "="*60)
    print("ENTRAÎNEMENT")
    print("="*60)
    
    # Historique pour les courbes
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_acc = 0.0
    start_time = time.time()
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        print("-" * 30)
        
        # Entraîner
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        
        # Évaluer sur le set de validation (PAS le set de calibration)
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
        
        # Enregistrer dans l'historique
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        scheduler.step()
        
        # Sauvegarder le meilleur modèle
        if val_acc > best_acc:
            best_acc = val_acc
            MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'class_names': CLASS_NAMES
            }, MODEL_SAVE_PATH)
            print(f"  ✓ Meilleur modèle sauvegardé! (Val Acc: {val_acc:.2f}%)")
    
    # Temps total d'entraînement
    total_time = time.time() - start_time
    minutes = int(total_time // 60)
    seconds = int(total_time % 60)
    print(f"\nTemps total d'entraînement: {minutes}m {seconds}s")
    
    # ========================================
    # ÉTAPE 7 : Tracer les courbes
    # ========================================
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("COURBES D'ENTRAÎNEMENT")
    print("="*60)
    plot_training_curves(history, FIGURES_DIR / "training_curves.png")
    
    # Sauvegarder l'historique en CSV et LaTeX
    save_training_history(history, OUTPUTS_DIR)
    
    # ========================================
    # ÉTAPE 8 : Évaluation finale sur Test
    # ========================================
    print("\n" + "="*60)
    print("ÉVALUATION FINALE (Test Set)")
    print("="*60)
    
    # Charger le meilleur modèle
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2f}%")
    
    # Prédictions pour les métriques détaillées
    y_true, y_pred = get_predictions(model, test_loader, DEVICE)
    
    # Matrice de confusion
    print("\n" + "="*60)
    print("MATRICE DE CONFUSION")
    print("="*60)
    cm = plot_confusion_matrix(y_true, y_pred, CLASS_NAMES, FIGURES_DIR / "confusion_matrix.png")
    save_confusion_matrix_table(cm, CLASS_NAMES, OUTPUTS_DIR)
    
    # Rapport de classification (Precision, Recall, F1)
    print("\n" + "="*60)
    print("MÉTRIQUES PAR CLASSE")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3))
    save_classification_metrics(y_true, y_pred, CLASS_NAMES, test_acc, test_loss, OUTPUTS_DIR)
    
    print(f"\nModèle sauvegardé dans: {MODEL_SAVE_PATH}")
    print(f"Figures sauvegardées dans: {FIGURES_DIR}")
    print(f"Tables sauvegardées dans: {OUTPUTS_DIR}")
    print("\nFine-tuning terminé.")
    
    return model, train_loader, calib_loader, test_loader, history


if __name__ == "__main__":
    main()
