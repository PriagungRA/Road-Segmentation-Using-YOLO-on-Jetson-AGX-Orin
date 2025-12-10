# memory_monitor.py
import torch
import time
import threading

class JetsonMemoryMonitor:
    def __init__(self):
        self.monitoring = True
        self.max_memory = 0
        
    def start_monitoring(self):
        def monitor():
            while self.monitoring:
                allocated = torch.cuda.memory_allocated() / 1e9
                reserved = torch.cuda.memory_reserved() / 1e9
                self.max_memory = max(self.max_memory, allocated)
                
                print(f"💾 MEMORY USAGE: {allocated:.1f}GB / {reserved:.1f}GB | MAX: {self.max_memory:.1f}GB")
                time.sleep(10)
        
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
    
    def stop(self):
        self.monitoring = False