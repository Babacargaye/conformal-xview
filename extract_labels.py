"""
Script d'extraction des labels et bounding boxes du fichier xView_train.geojson
Inspiré du code Ultralytics xView.yaml
"""

import json
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
import os

# Mapping des classes xView (11-94) vers les indices 0-59
# -1 signifie que la classe n'est pas utilisée
XVIEW_CLASS2INDEX = [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  # 0-10
    0, 1, 2, -1, 3, -1, 4, 5, 6, 7, 8, -1, 9, 10, 11,  # 11-25
    12, 13, 14, 15, -1, -1, 16, 17, 18, 19, 20, 21, 22, -1,  # 26-39
    23, 24, 25, -1, 26, 27, -1, 28, -1, 29, 30, 31, 32, 33, 34, 35, 36, 37, -1,  # 40-58
    38, 39, 40, 41, 42, 43, 44, 45, -1, -1, -1, -1,  # 59-70
    46, 47, 48, 49, -1, 50, 51, -1, 52, -1, -1, -1, 53, 54, -1, 55, -1, -1, 56, -1, 57, -1, 58, 59  # 71-94
]

# Noms des 60 classes originales
CLASS_NAMES_ORIGINAL = {
    0: "Fixed-wing Aircraft",
    1: "Small Aircraft",
    2: "Cargo Plane",
    3: "Helicopter",
    4: "Passenger Vehicle",
    5: "Small Car",
    6: "Bus",
    7: "Pickup Truck",
    8: "Utility Truck",
    9: "Truck",
    10: "Cargo Truck",
    11: "Truck w/Box",
    12: "Truck Tractor",
    13: "Trailer",
    14: "Truck w/Flatbed",
    15: "Truck w/Liquid",
    16: "Crane Truck",
    17: "Railway Vehicle",
    18: "Passenger Car",
    19: "Cargo Car",
    20: "Flat Car",
    21: "Tank car",
    22: "Locomotive",
    23: "Maritime Vessel",
    24: "Motorboat",
    25: "Sailboat",
    26: "Tugboat",
    27: "Barge",
    28: "Fishing Vessel",
    29: "Ferry",
    30: "Yacht",
    31: "Container Ship",
    32: "Oil Tanker",
    33: "Engineering Vehicle",
    34: "Tower crane",
    35: "Container Crane",
    36: "Reach Stacker",
    37: "Straddle Carrier",
    38: "Mobile Crane",
    39: "Dump Truck",
    40: "Haul Truck",
    41: "Scraper/Tractor",
    42: "Front loader/Bulldozer",
    43: "Excavator",
    44: "Cement Mixer",
    45: "Ground Grader",
    46: "Hut/Tent",
    47: "Shed",
    48: "Building",
    49: "Aircraft Hangar",
    50: "Damaged Building",
    51: "Facility",
    52: "Construction Site",
    53: "Vehicle Lot",
    54: "Helipad",
    55: "Storage Tank",
    56: "Shipping container lot",
    57: "Shipping Container",
    58: "Pylon",
    59: "Tower"
}

# ============================================================
# REGROUPEMENT EN 3 CLASSES
# ============================================================
# 0: Aircrafts (classes originales 0, 1, 2)
# 1: Cars (classes originales 4, 5)
# 2: Ships (classes originales 23-32)

CLASS_NAMES = {
    0: "Aircrafts",
    1: "Cars",
    2: "Ships"
}

# Mapping des 60 classes vers les 3 super-classes
# -1 = classe ignorée
CLASS_60_TO_3 = {
    0: 0,   # Fixed-wing Aircraft -> Aircrafts
    1: 0,   # Small Aircraft -> Aircrafts
    2: 0,   # Cargo Plane -> Aircrafts
    3: -1,  # Helicopter (ignoré)
    4: 1,   # Passenger Vehicle -> Cars
    5: 1,   # Small Car -> Cars
    6: -1,  # Bus (ignoré)
    7: -1,  # Pickup Truck (ignoré)
    8: -1,  # Utility Truck (ignoré)
    9: -1,  # Truck (ignoré)
    10: -1, # Cargo Truck (ignoré)
    11: -1, # Truck w/Box (ignoré)
    12: -1, # Truck Tractor (ignoré)
    13: -1, # Trailer (ignoré)
    14: -1, # Truck w/Flatbed (ignoré)
    15: -1, # Truck w/Liquid (ignoré)
    16: -1, # Crane Truck (ignoré)
    17: -1, # Railway Vehicle (ignoré)
    18: -1, # Passenger Car (ignoré)
    19: -1, # Cargo Car (ignoré)
    20: -1, # Flat Car (ignoré)
    21: -1, # Tank car (ignoré)
    22: -1, # Locomotive (ignoré)
    23: 2,  # Maritime Vessel -> Ships
    24: 2,  # Motorboat -> Ships
    25: 2,  # Sailboat -> Ships
    26: 2,  # Tugboat -> Ships
    27: 2,  # Barge -> Ships
    28: 2,  # Fishing Vessel -> Ships
    29: 2,  # Ferry -> Ships
    30: 2,  # Yacht -> Ships
    31: 2,  # Container Ship -> Ships
    32: 2,  # Oil Tanker -> Ships
    33: -1, # Engineering Vehicle (ignoré)
    34: -1, # Tower crane (ignoré)
    35: -1, # Container Crane (ignoré)
    36: -1, # Reach Stacker (ignoré)
    37: -1, # Straddle Carrier (ignoré)
    38: -1, # Mobile Crane (ignoré)
    39: -1, # Dump Truck (ignoré)
    40: -1, # Haul Truck (ignoré)
    41: -1, # Scraper/Tractor (ignoré)
    42: -1, # Front loader/Bulldozer (ignoré)
    43: -1, # Excavator (ignoré)
    44: -1, # Cement Mixer (ignoré)
    45: -1, # Ground Grader (ignoré)
    46: -1, # Hut/Tent (ignoré)
    47: -1, # Shed (ignoré)
    48: -1, # Building (ignoré)
    49: -1, # Aircraft Hangar (ignoré)
    50: -1, # Damaged Building (ignoré)
    51: -1, # Facility (ignoré)
    52: -1, # Construction Site (ignoré)
    53: -1, # Vehicle Lot (ignoré)
    54: -1, # Helipad (ignoré)
    55: -1, # Storage Tank (ignoré)
    56: -1, # Shipping container lot (ignoré)
    57: -1, # Shipping Container (ignoré)
    58: -1, # Pylon (ignoré)
    59: -1, # Tower (ignoré)
}


def xyxy2xywhn(boxes, w, h, clip=True):
    """
    Convertit les coordonnées de bounding box de format xyxy (x1, y1, x2, y2) 
    vers le format YOLO normalisé xywhn (x_center, y_center, width, height)
    
    Args:
        boxes: numpy array de shape (N, 4) avec coordonnées [x1, y1, x2, y2]
        w: largeur de l'image
        h: hauteur de l'image
        clip: si True, clip les valeurs entre 0 et 1
    
    Returns:
        numpy array de shape (N, 4) avec coordonnées normalisées [x_center, y_center, width, height]
    """
    boxes = boxes.astype(float)
    # Convertir xyxy vers xywh
    x_center = (boxes[:, 0] + boxes[:, 2]) / 2 / w
    y_center = (boxes[:, 1] + boxes[:, 3]) / 2 / h
    width = (boxes[:, 2] - boxes[:, 0]) / w
    height = (boxes[:, 3] - boxes[:, 1]) / h
    
    result = np.stack([x_center, y_center, width, height], axis=1)
    
    if clip:
        result = np.clip(result, 0, 1)
    
    return result


def convert_labels(geojson_path, images_dir, output_dir):
    """
    Convertit les labels xView du format GeoJSON vers le format YOLO.
    
    Args:
        geojson_path: chemin vers le fichier xView_train.geojson
        images_dir: chemin vers le dossier contenant les images .tif
        output_dir: chemin vers le dossier de sortie pour les labels
    
    Returns:
        dict: statistiques sur l'extraction
    """
    geojson_path = Path(geojson_path)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    
    # Supprimer et recréer le dossier de sortie (évite les doublons)
    import shutil
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Charger le fichier GeoJSON
    print(f"Chargement de {geojson_path}...")
    with open(geojson_path, encoding="utf-8") as f:
        data = json.load(f)
    
    print(f"Nombre total de features: {len(data['features'])}")
    
    # Statistiques
    stats = {
        "total_features": len(data["features"]),
        "processed": 0,
        "skipped_no_coords": 0,
        "skipped_image_not_found": 0,
        "skipped_invalid_class": 0,
        "skipped_class_not_in_3": 0,  # Classes hors des 3 groupes
        "skipped_error": 0,
        "images_processed": set(),
        "class_counts": {i: 0 for i in range(3)}  # 3 classes maintenant
    }
    
    # Cache pour les dimensions des images
    image_shapes = {}
    
    # Traiter chaque feature
    for feature in tqdm(data["features"], desc="Extraction des labels"):
        props = feature["properties"]
        
        # Vérifier si les coordonnées sont présentes
        if not props.get("bounds_imcoords"):
            stats["skipped_no_coords"] += 1
            continue
        
        image_id = props["image_id"]
        image_file = images_dir / image_id
        
        # Vérifier si l'image existe
        if not image_file.exists():
            stats["skipped_image_not_found"] += 1
            continue
        
        try:
            # Parser les coordonnées de la bounding box
            # Format: "x1,y1,x2,y2"
            coords = [int(x) for x in props["bounds_imcoords"].split(",")]
            box = np.array(coords)
            
            if box.shape[0] != 4:
                stats["skipped_error"] += 1
                continue
            
            # Convertir le type_id vers l'index de classe (0-59)
            type_id = int(props["type_id"])
            if type_id >= len(XVIEW_CLASS2INDEX):
                stats["skipped_invalid_class"] += 1
                continue
                
            class_idx_60 = XVIEW_CLASS2INDEX[type_id]  # xView -> 0-59
            
            if class_idx_60 < 0 or class_idx_60 > 59:
                stats["skipped_invalid_class"] += 1
                continue
            
            # Convertir vers les 3 super-classes
            class_idx = CLASS_60_TO_3.get(class_idx_60, -1)
            
            if class_idx < 0:
                stats["skipped_class_not_in_3"] += 1
                continue
            
            # Obtenir les dimensions de l'image (avec cache)
            if image_id not in image_shapes:
                with Image.open(image_file) as img:
                    image_shapes[image_id] = img.size  # (width, height)
            
            w, h = image_shapes[image_id]
            
            # Convertir vers le format YOLO normalisé
            box_normalized = xyxy2xywhn(box[None], w=w, h=h, clip=True)
            
            # Écrire le label dans le fichier
            label_file = output_dir / f"{Path(image_id).stem}.txt"
            with open(label_file, "a", encoding="utf-8") as f:
                f.write(f"{class_idx} {' '.join(f'{x:.6f}' for x in box_normalized[0])}\n")
            
            stats["processed"] += 1
            stats["images_processed"].add(image_id)
            stats["class_counts"][class_idx] += 1
            
        except Exception as e:
            stats["skipped_error"] += 1
            # print(f"Erreur pour {image_id}: {e}")
    
    stats["images_processed"] = len(stats["images_processed"])
    
    return stats


def print_stats(stats):
    """Affiche les statistiques d'extraction."""
    print("\n" + "="*60)
    print("STATISTIQUES D'EXTRACTION")
    print("="*60)
    print(f"Total features dans le GeoJSON: {stats['total_features']}")
    print(f"Bounding boxes extraites: {stats['processed']}")
    print(f"Images traitées: {stats['images_processed']}")
    print(f"\nSkipped:")
    print(f"  - Pas de coordonnées: {stats['skipped_no_coords']}")
    print(f"  - Image non trouvée: {stats['skipped_image_not_found']}")
    print(f"  - Classe invalide: {stats['skipped_invalid_class']}")
    print(f"  - Classe hors des 3 groupes: {stats['skipped_class_not_in_3']}")
    print(f"  - Erreurs: {stats['skipped_error']}")
    
    print("\nDistribution des 3 classes:")
    for class_idx, count in stats["class_counts"].items():
        print(f"  {class_idx} - {CLASS_NAMES[class_idx]}: {count}")


if __name__ == "__main__":
    # Chemins
    base_dir = Path(__file__).parent
    geojson_path = base_dir / "train_labels" / "xView_train.geojson"
    images_dir = base_dir / "train_images"
    output_dir = base_dir / "labels" / "train"
    
    print("="*60)
    print("EXTRACTION DES LABELS xView")
    print("="*60)
    print(f"GeoJSON: {geojson_path}")
    print(f"Images: {images_dir}")
    print(f"Output: {output_dir}")
    print()
    
    # Vérifier que les fichiers existent
    if not geojson_path.exists():
        print(f"ERREUR: Le fichier {geojson_path} n'existe pas!")
        exit(1)
    
    if not images_dir.exists():
        print(f"ERREUR: Le dossier {images_dir} n'existe pas!")
        exit(1)
    
    # Lancer l'extraction
    stats = convert_labels(geojson_path, images_dir, output_dir)
    
    # Afficher les statistiques
    print_stats(stats)
    
    print(f"\nLabels sauvegardés dans: {output_dir}")
    print("Extraction terminée!")
