import os
import yaml
import cv2
import numpy as np
from pathlib import Path

def validate_dataset(data_yaml_path='data/data.yaml'):
    """
    Validate dataset structure and labels for road segmentation
    """
    print("🔍 Validating dataset...")
    
    # Convert to absolute path
    data_yaml_path = os.path.abspath(data_yaml_path)
    print(f"📂 Checking dataset config: {data_yaml_path}")
    
    if not os.path.exists(data_yaml_path):
        print(f"❌ Data YAML file not found: {data_yaml_path}")
        return False
    
    with open(data_yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    base_path = data_config.get('path', os.path.dirname(data_yaml_path))
    base_path = os.path.abspath(base_path)
    
    print(f"📊 Dataset Info:")
    print(f"   Base path: {base_path}")
    print(f"   Classes: {data_config['nc']}")
    print(f"   Class names: {data_config['names']}")
    
    # Check splits
    splits = {
        'Train': data_config['train'],
        'Val': data_config['val'],
        'Test': data_config.get('test', '')
    }
    
    all_valid = True
    
    for split_name, split_path in splits.items():
        if split_path:
            # Construct full path
            full_image_path = os.path.join(base_path, split_path)
            
            print(f"\n📁 {split_name}:")
            print(f"   Image path: {full_image_path}")
            
            if os.path.exists(full_image_path):
                image_files = list(Path(full_image_path).glob('*.*'))
                image_files = [f for f in image_files if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
                print(f"   ✅ Images found: {len(image_files)}")
                
                # Check corresponding labels
                label_path = full_image_path.replace('/images/', '/labels/')
                print(f"   Label path: {label_path}")
                
                if os.path.exists(label_path):
                    label_files = list(Path(label_path).glob('*.txt'))
                    print(f"   ✅ Labels found: {len(label_files)}")
                    
                    # Check if number of images and labels match
                    if len(image_files) != len(label_files):
                        print(f"   ⚠️  Warning: Image count ({len(image_files)}) != Label count ({len(label_files)})")
                    
                    # Check label format
                    if label_files:
                        if not check_label_format(label_files[0], data_config['nc']):
                            all_valid = False
                    
                    # Check first few images and labels
                    if image_files:
                        check_image_sizes(full_image_path, 3)
                else:
                    print(f"   ❌ Labels directory not found: {label_path}")
                    all_valid = False
            else:
                print(f"   ❌ Image directory not found: {full_image_path}")
                all_valid = False
        else:
            print(f"   ⚠️  {split_name}: No path specified")
    
    if all_valid:
        print("\n✅ Dataset validation PASSED")
    else:
        print("\n❌ Dataset validation FAILED")
    
    return all_valid

def check_label_format(label_file, num_classes):
    """Check if label file has correct format"""
    try:
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        if lines:
            first_line = lines[0].strip().split()
            if len(first_line) >= 6:  # Segmentation format: class_id x1 y1 x2 y2 ... 
                class_id = int(first_line[0])
                if 0 <= class_id < num_classes:
                    print(f"   ✅ Label format correct (class {class_id})")
                    return True
                else:
                    print(f"   ❌ Invalid class ID: {class_id}")
                    return False
            else:
                print(f"   ❌ Invalid label format in {label_file.name}")
                return False
        else:
            print(f"   ⚠️  Empty label file: {label_file.name}")
            return True
    except Exception as e:
        print(f"   ❌ Error reading label file {label_file.name}: {e}")
        return False

def check_image_sizes(image_dir, sample_size=5):
    """Check image sizes in dataset"""
    image_files = list(Path(image_dir).glob('*.*'))
    image_files = [f for f in image_files if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
    samples = image_files[:sample_size]
    
    print(f"   📐 Checking image sizes (first {len(samples)} images):")
    for img_path in samples:
        try:
            img = cv2.imread(str(img_path))
            if img is not None:
                print(f"      {img_path.name}: {img.shape[1]}x{img.shape[0]}")
            else:
                print(f"      ❌ Could not read: {img_path.name}")
        except Exception as e:
            print(f"      ❌ Error reading {img_path.name}: {e}")

if __name__ == "__main__":
    validate_dataset()