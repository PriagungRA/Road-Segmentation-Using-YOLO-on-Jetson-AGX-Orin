import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
import random

# Color palette for 10 classes
CLASS_COLORS = [
    (255, 0, 0),    # BUS - Red
    (0, 255, 0),    # car - Green
    (0, 0, 255),    # cone - Blue
    (255, 255, 0),  # jalan - Cyan
    (255, 0, 255),  # mobil - Magenta
    (0, 255, 255),  # motor - Yellow
    (128, 0, 128),  # orang - Purple
    (255, 165, 0),  # sepedah - Orange
    (0, 128, 128),  # tepi jalan kanan - Teal
    (128, 128, 0),  # tepi jalan kiri - Olive
]

def visualize_segmentation_masks(data_yaml_path='data/data.yaml', num_samples=5):
    """Visualize segmentation masks from dataset"""
    
    with open(data_yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    train_images_path = data_config['train']
    train_labels_path = train_images_path.replace('/images/', '/labels/')
    
    # Get random samples
    image_files = list(Path(train_images_path).glob('*.*'))
    samples = random.sample(image_files, min(num_samples, len(image_files)))
    
    fig, axes = plt.subplots(2, num_samples, figsize=(4*num_samples, 8))
    if num_samples == 1:
        axes = [[axes[0]], [axes[1]]]
    
    for i, img_path in enumerate(samples):
        # Load image
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load corresponding label
        label_path = Path(train_labels_path) / (img_path.stem + '.txt')
        overlay = image.copy()
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            h, w = image.shape[:2]
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 6:  # Segmentation format
                    class_id = int(parts[0])
                    points = list(map(float, parts[1:]))
                    
                    # Convert normalized coordinates to pixel coordinates
                    pixel_points = []
                    for j in range(0, len(points), 2):
                        x = int(points[j] * w)
                        y = int(points[j+1] * h)
                        pixel_points.append([x, y])
                    
                    # Create mask
                    mask = np.zeros((h, w), dtype=np.uint8)
                    pts = np.array(pixel_points, dtype=np.int32)
                    cv2.fillPoly(mask, [pts], 1)
                    
                    # Apply color overlay
                    color = CLASS_COLORS[class_id % len(CLASS_COLORS)]
                    overlay[mask == 1] = color
        
        # Display
        axes[0][i].imshow(image)
        axes[0][i].set_title(f'Original: {img_path.name}')
        axes[0][i].axis('off')
        
        axes[1][i].imshow(overlay)
        axes[1][i].set_title('Segmentation Mask')
        axes[1][i].axis('off')
    
    plt.tight_layout()
    plt.savefig('result/segmentation_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Visualization saved as 'result/segmentation_visualization.png'")

if __name__ == "__main__":
    visualize_segmentation_masks()