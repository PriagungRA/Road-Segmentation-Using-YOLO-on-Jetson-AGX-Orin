# training/train_jetson_ultimate.py
import os
import torch
import gc
import subprocess
from ultralytics import YOLO
import argparse
import yaml

def cleanup_jetson_memory():
    """Bersihkan memory Jetson secara ekstrem"""
    print("🧹 Extreme Jetson memory cleanup...")
    
    # Clear Python memory
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    # Clear system cache
    try:
        subprocess.run(['sudo', 'sync'], check=True)
        subprocess.run(['sudo', 'bash', '-c', 'echo 3 > /proc/sys/vm/drop_caches'], check=True)
    except:
        pass
    
    # Reset GPU
    try:
        subprocess.run(['sudo', 'nvpmodel', '-m', '0'], check=True)
        subprocess.run(['sudo', 'jetson_clocks'], check=True)
    except:
        pass

def setup_jetson_ultimate():
    """Setup ultimate Jetson configuration"""
    cleanup_jetson_memory()
    
    # Memory management
    torch.cuda.set_per_process_memory_fraction(0.8)  # ⬇️ 80% saja
    
    # Optimizations
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
    
    print("🚀 ULTIMATE JETSON MODE ACTIVATED")

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def train_jetson_ultimate(config_path, experiment_name):
    """Training ultimate untuk Jetson"""
    
    setup_jetson_ultimate()
    
    # Load config
    config = load_config(config_path)
    model_name = config.get('model', 'yolov8m-seg.pt')
    
    # VERIFY MODEL SIZE
    model_sizes = {
        'yolov8n-seg.pt': 'NANO - 3.4M params',
        'yolov8s-seg.pt': 'SMALL - 11.8M params', 
        'yolov8m-seg.pt': 'MEDIUM - 27.3M params',
        'yolov8l-seg.pt': 'LARGE - 46.0M params',
        'yolov8x-seg.pt': 'X-LARGE - 71.8M params'
    }
    
    print(f"🔍 Model: {model_name} - {model_sizes.get(model_name, 'Unknown')}")
    
    if 'x-seg' in model_name or 'l-seg' in model_name:
        print("⚠️  WARNING: Model terlalu besar untuk Jetson! Disarankan gunakan yolov8m-seg.pt")
    
    if not os.path.exists(model_name):
        print(f"❌ Model not found: {model_name}")
        return None, None
    
    # Load model
    print(f"🔄 Loading model: {model_name}")
    model = YOLO(model_name)
    
    # ULTIMATE TRAINING ARGUMENTS
    train_args = {
        'data': os.path.abspath('data/data.yaml'),
        'epochs': config.get('epochs', 100),
        'patience': config.get('patience', 30),
        'batch': config.get('batch', 16),
        'imgsz': config.get('imgsz', 640),
        'device': 0,
        'workers': 4,  # Optimal untuk Jetson
        'project': 'jetson_ultimate',
        'name': experiment_name,
        'exist_ok': True,
        'save': True,
        'verbose': True,
        
        # CRITICAL OPTIMIZATIONS
        'amp': True,    # Mixed precision - MUST
        'rect': True,   # Rectangular training - lebih efisien
        'cos_lr': True,
        'overlap_mask': False,
        'cache': False, # No disk cache
        
        # OPTIMAL AUGMENTATION
        'mosaic': 1.0,
        'mixup': 0.0,   # Disable mixup untuk hemat memory
        'copy_paste': 0.0,
        
        # OPTIMIZATION
        'lr0': config.get('lr0', 0.01),
        'momentum': config.get('momentum', 0.937),
        'weight_decay': config.get('weight_decay', 0.0005),
    }
    
    # Add optional parameters
    optional_params = ['box', 'cls', 'dfl', 'close_mosaic', 'warmup_epochs']
    for param in optional_params:
        if param in config:
            train_args[param] = config[param]
    
    print("🎯 Starting Ultimate Training...")
    try:
        results = model.train(**train_args)
        metrics = model.val()
        
        print(f"✅ Training Completed Successfully!")
        return results, metrics
        
    except RuntimeError as e:
        error_msg = str(e).lower()
        if "out of memory" in error_msg or "cuda" in error_msg:
            print(f"💥 Memory Error: {e}")
            return try_model_downgrade(config, experiment_name)
        else:
            raise e

def try_model_downgrade(config, experiment_name):
    """Coba dengan model yang lebih kecil"""
    print("🔄 Downgrading to smaller model...")
    
    # Downgrade path: x → l → m → s → n
    downgrade_path = {
        'yolov8x-seg.pt': 'yolov8l-seg.pt',
        'yolov8l-seg.pt': 'yolov8m-seg.pt', 
        'yolov8m-seg.pt': 'yolov8s-seg.pt',
        'yolov8s-seg.pt': 'yolov8n-seg.pt'
    }
    
    original_model = config.get('model', 'yolov8m-seg.pt')
    new_model = downgrade_path.get(original_model, 'yolov8s-seg.pt')
    
    print(f"🔄 Switching from {original_model} to {new_model}")
    
    if not os.path.exists(new_model):
        print(f"❌ Downgrade model not found: {new_model}")
        return None, None
    
    # Update config dengan model baru
    config['model'] = new_model
    config['batch'] = min(config.get('batch', 16) * 2, 32)  # Increase batch size
    config['imgsz'] = 640  # Keep good resolution
    
    model = YOLO(new_model)
    
    train_args = {
        'data': os.path.abspath('data/data.yaml'),
        'epochs': config.get('epochs', 100),
        'patience': config.get('patience', 30),
        'batch': config.get('batch', 32),
        'imgsz': config.get('imgsz', 640),
        'device': 0,
        'workers': 4,
        'project': 'jetson_downgrade',
        'name': experiment_name + '_' + new_model.replace('.pt', ''),
        'exist_ok': True,
        'save': True,
        'verbose': True,
        
        'amp': True,
        'rect': True,
        'cos_lr': True,
        'overlap_mask': False,
        'cache': False,
        
        'lr0': config.get('lr0', 0.01),
        'momentum': config.get('momentum', 0.937),
        'weight_decay': config.get('weight_decay', 0.0005),
    }
    
    try:
        results = model.train(**train_args)
        metrics = model.val()
        print(f"✅ Downgrade training completed with {new_model}!")
        return results, metrics
    except Exception as e:
        print(f"❌ Downgrade failed: {e}")
        return None, None

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--name', type=str, default='jetson_ultimate')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        print(f"❌ Config not found: {args.config}")
        exit(1)
    
    # Validate dataset
    try:
        from utils.dataset_validator import validate_dataset
        dataset_valid = validate_dataset()
    except:
        print("⚠️  Skipping dataset validation")
        dataset_valid = True
    
    if dataset_valid:
        results, metrics = train_jetson_ultimate(args.config, args.name)
        
        if results:
            print("🎉 ULTIMATE TRAINING SUCCESS!")
            print("📊 Final metrics saved in results directory")
        else:
            print("❌ All training attempts failed!")
            print("💡 Recommendation: Use yolov8m-seg.pt or yolov8s-seg.pt")
    else:
        print("❌ Dataset validation failed")