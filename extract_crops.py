"""
Script d'extraction des crops d'images à partir des bounding boxes
Génère une base de données d'images labelisées pour la classification
"""

import os
import shutil
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np

# Noms des 3 classes
CLASS_NAMES = {
    0: "Aircrafts",
    1: "Cars",
    2: "Ships"
}

# Taille minimale des crops (en pixels) - pour filtrer les objets trop petits
MIN_CROP_SIZE = 16

# Taille de redimensionnement pour uniformiser les images
# 224x224 = taille standard pour les modèles pré-entraînés (ResNet, VGG, etc.)
# Mettre à None pour garder la taille originale
RESIZE_TO = 224  # 224x224 pixels (compatible ImageNet)


def xywhn_to_xyxy(x_center, y_center, width, height, img_width, img_height):
    """
    Convertit les coordonnées normalisées YOLO (x_center, y_center, width, height)
    vers les coordonnées en pixels (x1, y1, x2, y2)
    """
    x_center *= img_width
    y_center *= img_height
    width *= img_width
    height *= img_height
    
    x1 = int(x_center - width / 2)
    y1 = int(y_center - height / 2)
    x2 = int(x_center + width / 2)
    y2 = int(y_center + height / 2)
    
    # Assurer que les coordonnées sont dans les limites de l'image
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_width, x2)
    y2 = min(img_height, y2)
    
    return x1, y1, x2, y2


def extract_crops(labels_dir, images_dir, output_dir, min_size=MIN_CROP_SIZE, resize_to=RESIZE_TO):
    """
    Extrait les crops d'images à partir des fichiers de labels.
    
    Args:
        labels_dir: chemin vers le dossier contenant les fichiers .txt de labels
        images_dir: chemin vers le dossier contenant les images .tif
        output_dir: chemin vers le dossier de sortie pour les crops
        min_size: taille minimale des crops (pixels)
        resize_to: taille de redimensionnement (None pour garder la taille originale)
    
    Returns:
        dict: statistiques sur l'extraction
    """
    labels_dir = Path(labels_dir)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    
    # Supprimer et recréer le dossier de sortie
    if output_dir.exists():
        shutil.rmtree(output_dir)
    
    # Créer les sous-dossiers par classe
    for class_idx, class_name in CLASS_NAMES.items():
        (output_dir / f"{class_idx}_{class_name}").mkdir(parents=True, exist_ok=True)
    
    # Statistiques
    stats = {
        "total_labels_files": 0,
        "total_boxes": 0,
        "extracted": 0,
        "skipped_too_small": 0,
        "skipped_image_not_found": 0,
        "skipped_error": 0,
        "class_counts": {i: 0 for i in range(3)}
    }
    
    # Lister tous les fichiers de labels
    label_files = list(labels_dir.glob("*.txt"))
    stats["total_labels_files"] = len(label_files)
    
    print(f"Nombre de fichiers de labels: {len(label_files)}")
    
    # Cache pour les images (pour éviter de recharger la même image plusieurs fois)
    current_image_id = None
    current_image = None
    
    # Traiter chaque fichier de label
    for label_file in tqdm(label_files, desc="Extraction des crops"):
        # Trouver l'image correspondante
        image_id = label_file.stem + ".tif"
        image_file = images_dir / image_id
        
        if not image_file.exists():
            stats["skipped_image_not_found"] += 1
            continue
        
        # Charger l'image (avec cache)
        if current_image_id != image_id:
            try:
                current_image = Image.open(image_file)
                current_image_id = image_id
                img_width, img_height = current_image.size
            except Exception as e:
                print(f"Erreur chargement {image_file}: {e}")
                stats["skipped_error"] += 1
                continue
        
        img_width, img_height = current_image.size
        
        # Lire les bounding boxes du fichier de label
        with open(label_file, "r") as f:
            lines = f.readlines()
        
        for idx, line in enumerate(lines):
            stats["total_boxes"] += 1
            
            try:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                
                class_idx = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # Convertir vers coordonnées pixels
                x1, y1, x2, y2 = xywhn_to_xyxy(x_center, y_center, width, height, img_width, img_height)
                
                # Vérifier la taille minimale
                crop_width = x2 - x1
                crop_height = y2 - y1
                
                if crop_width < min_size or crop_height < min_size:
                    stats["skipped_too_small"] += 1
                    continue
                
                # Extraire le crop
                crop = current_image.crop((x1, y1, x2, y2))
                
                # Convertir en RGB si nécessaire (certaines images peuvent être en mode différent)
                if crop.mode != "RGB":
                    crop = crop.convert("RGB")
                
                # Redimensionner si demandé
                if resize_to is not None:
                    crop = crop.resize((resize_to, resize_to), Image.LANCZOS)
                
                # Sauvegarder le crop
                class_name = CLASS_NAMES[class_idx]
                output_folder = output_dir / f"{class_idx}_{class_name}"
                crop_filename = f"{label_file.stem}_{idx}.png"
                crop.save(output_folder / crop_filename)
                
                stats["extracted"] += 1
                stats["class_counts"][class_idx] += 1
                
            except Exception as e:
                stats["skipped_error"] += 1
                # print(f"Erreur extraction {label_file.stem}_{idx}: {e}")
    
    return stats


def print_stats(stats):
    """Affiche les statistiques d'extraction."""
    print("\n" + "="*60)
    print("STATISTIQUES D'EXTRACTION DES CROPS")
    print("="*60)
    print(f"Fichiers de labels traités: {stats['total_labels_files']}")
    print(f"Total bounding boxes: {stats['total_boxes']}")
    print(f"Crops extraits: {stats['extracted']}")
    print(f"\nSkipped:")
    print(f"  - Trop petits (< {MIN_CROP_SIZE}px): {stats['skipped_too_small']}")
    print(f"  - Image non trouvée: {stats['skipped_image_not_found']}")
    print(f"  - Erreurs: {stats['skipped_error']}")
    
    print(f"\nDistribution des crops par classe:")
    total = sum(stats["class_counts"].values())
    for class_idx, count in stats["class_counts"].items():
        pct = (count / total * 100) if total > 0 else 0
        print(f"  {class_idx} - {CLASS_NAMES[class_idx]}: {count} ({pct:.1f}%)")


if __name__ == "__main__":
    # Chemins
    base_dir = Path(__file__).parent
    labels_dir = base_dir / "labels" / "train"
    images_dir = base_dir / "train_images"
    output_dir = base_dir / "crops"
    
    print("="*60)
    print("EXTRACTION DES CROPS D'IMAGES xView")
    print("="*60)
    print(f"Labels: {labels_dir}")
    print(f"Images: {images_dir}")
    print(f"Output: {output_dir}")
    print(f"Taille min: {MIN_CROP_SIZE}px")
    print(f"Redimensionnement: {RESIZE_TO}x{RESIZE_TO}px" if RESIZE_TO else "Taille originale")
    print()
    
    # Vérifier que les dossiers existent
    if not labels_dir.exists():
        print(f"ERREUR: Le dossier {labels_dir} n'existe pas!")
        exit(1)
    
    if not images_dir.exists():
        print(f"ERREUR: Le dossier {images_dir} n'existe pas!")
        exit(1)
    
    # Lancer l'extraction
    stats = extract_crops(labels_dir, images_dir, output_dir)
    
    # Afficher les statistiques
    print_stats(stats)
    
    print(f"\nCrops sauvegardés dans: {output_dir}")
    print("Extraction terminée!")
