# training/download_jetson_models.py
import os
import requests
from tqdm import tqdm

def download_jetson_models():
    """Download models yang cocok untuk Jetson"""
    models = {
        'yolov8n-seg.pt': 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt',
        'yolov8s-seg.pt': 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-seg.pt',
        'yolov8m-seg.pt': 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m-seg.pt',
    }
    
    print("📥 Downloading Jetson-compatible models...")
    
    for model_name, url in models.items():
        if os.path.exists(model_name):
            print(f"✅ {model_name} already exists")
            continue
            
        print(f"📥 Downloading {model_name}...")
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(model_name, 'wb') as file, tqdm(
            desc=model_name,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(chunk_size=8192):
                file.write(data)
                bar.update(len(data))
        
        print(f"✅ Downloaded: {model_name}")

if __name__ == "__main__":
    download_jetson_models()