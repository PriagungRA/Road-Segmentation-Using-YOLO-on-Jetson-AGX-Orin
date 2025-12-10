import time
from ultralytics import YOLO
import numpy as np

class PerformanceMetrics:
    """Track and calculate performance metrics for inference"""
    
    def __init__(self):
        self.inference_times = []
        self.frame_count = 0
        self.start_time = None
    
    def start_timer(self):
        """Start performance timer"""
        self.start_time = time.time()
    
    def end_timer(self):
        """End performance timer and record inference time"""
        if self.start_time is not None:
            inference_time = time.time() - self.start_time
            self.inference_times.append(inference_time)
            self.frame_count += 1
    
    def get_fps(self):
        """Get current FPS"""
        if len(self.inference_times) == 0:
            return 0
        return 1.0 / np.mean(self.inference_times[-30:])  # Average of last 30 frames
    
    def get_metrics(self):
        """Get comprehensive metrics"""
        if len(self.inference_times) == 0:
            return {}
        
        times = np.array(self.inference_times)
        return {
            'total_frames': self.frame_count,
            'avg_inference_time': np.mean(times),
            'min_inference_time': np.min(times),
            'max_inference_time': np.max(times),
            'current_fps': self.get_fps(),
            'avg_fps': 1.0 / np.mean(times)
        }
    
    def print_metrics(self):
        """Print current metrics"""
        metrics = self.get_metrics()
        print("\n📊 PERFORMANCE METRICS")
        print("=" * 30)
        for key, value in metrics.items():
            if 'time' in key:
                print(f"{key.replace('_', ' ').title()}: {value*1000:.2f} ms")
            elif 'fps' in key:
                print(f"{key.replace('_', ' ').title()}: {value:.2f}")
            else:
                print(f"{key.replace('_', ' ').title()}: {value}")
        print("=" * 30)

def benchmark_model(model_path, test_images, imgsz=640):
    """Benchmark model performance on test images"""
    print(f"🧪 Benchmarking model: {model_path}")
    
    model = YOLO(model_path, task='segment')
    metrics = PerformanceMetrics()
    
    for img_path in test_images[:10]:  # Test on first 10 images
        metrics.start_timer()
        results = model(img_path, imgsz=imgsz, verbose=False)
        metrics.end_timer()
    
    metrics.print_metrics()
    return metrics.get_metrics()