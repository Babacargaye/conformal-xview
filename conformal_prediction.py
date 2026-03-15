"""
Script de prédiction conforme RAPS sur xView (3 classes)
Utilise une version modifiée du code RAPS pour supporter num_classes != 1000
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np
import random
import json
from pathlib import Path
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import pandas as pd

# Importer le code RAPS local modifié
from raps_conformal import ConformalModel
from raps_utils import validate

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).parent
CROPS_DIR = BASE_DIR / "crops"
MODEL_PATH = BASE_DIR / "models" / "resnet50_xview_3classes.pth"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = BASE_DIR / "figures"

BATCH_SIZE = 32
NUM_CLASSES = 3
SEED = 42

# Paramètres RAPS
ALPHA = 0.1  # 1 - alpha = 90% coverage garanti

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["Aircrafts", "Cars", "Ships"]

# Reproductibilité
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# ============================================================
# TRANSFORMS
# ============================================================

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# ============================================================
# CHARGEMENT DU MODÈLE
# ============================================================

def load_model(model_path, num_classes):
    """Charge le modèle fine-tuné."""
    print(f"Chargement du modèle depuis: {model_path}")
    
    # Créer l'architecture (même que dans finetune_model.py)
    model = models.resnet50(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, num_classes)
    )
    
    # Charger les poids
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model = model.to(DEVICE)
    model.eval()
    
    print(f"Modèle chargé (epoch {checkpoint['epoch']}, val_acc: {checkpoint['val_acc']:.2f}%)")
    return model


# ============================================================
# CHARGEMENT DES DATASETS
# ============================================================

def load_datasets():
    """Charge les datasets avec les indices sauvegardés."""
    print("Chargement du dataset...")
    
    # Charger les indices sauvegardés
    indices_path = OUTPUTS_DIR / "split_indices.json"
    if not indices_path.exists():
        raise FileNotFoundError(
            f"Fichier {indices_path} introuvable.\n"
            "Exécutez d'abord finetune_model.py pour générer les indices."
        )
    
    with open(indices_path, 'r') as f:
        indices = json.load(f)
    
    calib_indices = indices['calib_indices']
    test_indices = indices['test_indices']
    
    # Charger le dataset complet
    full_dataset = datasets.ImageFolder(CROPS_DIR, transform=eval_transform)
    
    # Créer les subsets
    calib_dataset = Subset(full_dataset, calib_indices)
    test_dataset = Subset(full_dataset, test_indices)
    
    print(f"Indices chargés depuis: {indices_path}")
    print(f"Calibration set: {len(calib_dataset)} images")
    print(f"Test set: {len(test_dataset)} images")
    
    return full_dataset, calib_dataset, test_dataset


# ============================================================
# WRAPPER POUR COMPATIBILITÉ AVEC ConformalModel
# ============================================================

class InnerDataset:
    """Inner dataset pour simuler la structure attendue par ConformalModel."""
    def __init__(self, classes):
        self.classes = classes


class DatasetWrapper:
    """Wrapper pour que le dataset ait la structure calib_loader.dataset.dataset.classes."""
    def __init__(self, subset, full_dataset):
        self.subset = subset
        self.classes = full_dataset.classes
        # ConformalModel accède à: calib_loader.dataset.dataset.classes
        # Donc on crée: wrapper.dataset.classes
        self.dataset = InnerDataset(full_dataset.classes)
        
    def __len__(self):
        return len(self.subset)
    
    def __getitem__(self, idx):
        return self.subset[idx]


# ============================================================
# MAIN
# ============================================================

def main():
    print("="*60)
    print("PRÉDICTION CONFORME RAPS sur xView (3 classes)")
    print("="*60)
    print(f"Device: {DEVICE}")
    print(f"Alpha: {ALPHA} (coverage garanti: {100*(1-ALPHA):.0f}%)")
    print()
    
    # Charger le modèle
    model = load_model(MODEL_PATH, NUM_CLASSES)
    
    # Charger les datasets
    full_dataset, calib_dataset, test_dataset = load_datasets()
    
    # Wrapper pour avoir l'attribut 'classes'
    calib_wrapped = DatasetWrapper(calib_dataset, full_dataset)
    test_wrapped = DatasetWrapper(test_dataset, full_dataset)
    
    # Créer les DataLoaders
    calib_loader = DataLoader(calib_wrapped, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_wrapped, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    
    # ========================================
    # CALIBRATION avec ConformalModel
    # ========================================
    print("\n" + "="*60)
    print("CALIBRATION RAPS")
    print("="*60)
    
    # Paramètres RAPS (depuis le code original)
    # kreg : nombre de classes avant pénalité (None = optimisé automatiquement)
    # lamda : coefficient de régularisation (None = optimisé automatiquement)
    # lamda_criterion : 'size' pour minimiser la taille des ensembles
    
    conformal_model = ConformalModel(
        model=model,
        calib_loader=calib_loader,
        alpha=ALPHA,
        num_classes=NUM_CLASSES,  # Important: 3 classes au lieu de 1000
        kreg=None,           # Optimisé automatiquement
        lamda=None,          # Optimisé automatiquement
        randomized=True,
        allow_zero_sets=False,
        pct_paramtune=0.3,   # 30% du calib set pour tuner les paramètres
        batch_size=BATCH_SIZE,
        lamda_criterion='size'
    )
    
    print(f"\nSeuil de calibration (Qhat): {conformal_model.Qhat:.4f}")
    print(f"Température (T): {conformal_model.T.item():.4f}")
    
    # ========================================
    # ÉVALUATION sur test set
    # ========================================
    print("\n" + "="*60)
    print("ÉVALUATION SUR TEST SET")
    print("="*60)
    
    top1, top5, coverage, avg_size = validate(test_loader, conformal_model, print_bool=True)
    
    print(f"\n\nRésultats:")
    print(f"  - Top-1 Accuracy: {100*top1:.2f}%")
    print(f"  - Coverage RAPS: {100*coverage:.2f}% (garanti: {100*(1-ALPHA):.0f}%)")
    print(f"  - Taille moyenne des ensembles: {avg_size:.3f}")
    
    # ========================================
    # ANALYSE PAR CLASSE
    # ========================================
    print("\n" + "="*60)
    print("ANALYSE PAR CLASSE")
    print("="*60)
    
    # Calculer le coverage par classe
    class_coverage = {name: {'covered': 0, 'total': 0} for name in CLASS_NAMES}
    class_sizes = {name: [] for name in CLASS_NAMES}
    
    conformal_model.eval()
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(DEVICE)
            _, S = conformal_model(inputs)
            
            for i, (target, pred_set) in enumerate(zip(targets, S)):
                class_name = CLASS_NAMES[target.item()]
                class_coverage[class_name]['total'] += 1
                class_sizes[class_name].append(len(pred_set))
                
                if target.item() in pred_set:
                    class_coverage[class_name]['covered'] += 1
    
    print("\nCoverage par classe:")
    for name in CLASS_NAMES:
        cov = class_coverage[name]['covered'] / class_coverage[name]['total']
        avg_sz = np.mean(class_sizes[name])
        print(f"  - {name}: coverage={100*cov:.2f}%, taille_moy={avg_sz:.3f}")
    
    # ========================================
    # DISTRIBUTION DES TAILLES
    # ========================================
    all_sizes = []
    for sizes in class_sizes.values():
        all_sizes.extend(sizes)
    
    size_counts = {}
    for s in all_sizes:
        size_counts[s] = size_counts.get(s, 0) + 1
    
    print("\nDistribution des tailles d'ensembles:")
    for size in sorted(size_counts.keys()):
        count = size_counts[size]
        pct = 100 * count / len(all_sizes)
        print(f"  - Taille {size}: {count} ({pct:.1f}%)")
    
    # ========================================
    # SAUVEGARDER LES RÉSULTATS
    # ========================================
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Résultats globaux
    results_df = pd.DataFrame([{
        'alpha': ALPHA,
        'coverage_garanti': 1 - ALPHA,
        'coverage_empirique': coverage,
        'top1_accuracy': top1,
        'taille_moyenne': avg_size,
        'temperature_T': conformal_model.T.item(),
        'Qhat': conformal_model.Qhat
    }])
    
    # Ajouter les sizes
    for size, count in size_counts.items():
        results_df[f'taille_{size}'] = count
    
    # Ajouter coverage par classe
    for name in CLASS_NAMES:
        cov = class_coverage[name]['covered'] / class_coverage[name]['total']
        results_df[f'coverage_{name}'] = cov
    
    csv_path = OUTPUTS_DIR / "conformal_results.csv"
    results_df.to_csv(csv_path, index=False, float_format='%.4f')
    print(f"\nRésultats sauvegardés dans: {csv_path}")
    
    # Table LaTeX
    tex_path = OUTPUTS_DIR / "conformal_results.tex"
    latex_df = results_df[['alpha', 'coverage_empirique', 'taille_moyenne', 'top1_accuracy']].copy()
    latex_df.columns = ['Alpha', 'Coverage', 'Taille Moy.', 'Top-1 Acc.']
    latex_table = latex_df.to_latex(
        index=False,
        float_format='%.3f',
        caption=f'Résultats RAPS sur xView (alpha={ALPHA})',
        label='tab:conformal_results',
        column_format='cccc'
    )
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(latex_table)
    print(f"Table LaTeX sauvegardée dans: {tex_path}")
    
    # ========================================
    # EXEMPLES DE PRÉDICTIONS
    # ========================================
    print("\n" + "="*60)
    print("EXEMPLES DE PRÉDICTIONS")
    print("="*60)
    
    conformal_model.eval()
    example_count = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(DEVICE)
            _, S = conformal_model(inputs)
            
            for i, (target, pred_set) in enumerate(zip(targets, S)):
                true_class = CLASS_NAMES[target.item()]
                pred_classes = [CLASS_NAMES[c] for c in pred_set]
                covered = "OK" if target.item() in pred_set else "MISS"
                print(f"Image {example_count+1}: Vraie={true_class}, Ensemble={pred_classes}, [{covered}]")
                example_count += 1
                if example_count >= 15:
                    break
            if example_count >= 15:
                break
    
    print("\nPrédiction conforme terminée.")
    
    return conformal_model, coverage, avg_size


if __name__ == "__main__":
    main()
