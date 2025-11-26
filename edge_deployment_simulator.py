"""
Edge Device Deployment Simulator
Simulates deployment on resource-constrained devices (Raspberry Pi, Mobile)

Run this AFTER completing main.py training pipeline
"""

import tensorflow as tf
import numpy as np
import time
import matplotlib.pyplot as plt
from PIL import Image
import os

class EdgeDeviceSimulator:
    def __init__(self):
        self.device_profiles = {
            'raspberry_pi_4': {
                'name': 'Raspberry Pi 4',
                'ram_mb': 4096,
                'cpu_cores': 4,
                'max_model_size_mb': 100,
                'target_latency_ms': 100
            },
            'mobile_phone': {
                'name': 'Mobile Phone (Mid-range)',
                'ram_mb': 6144,
                'cpu_cores': 8,
                'max_model_size_mb': 50,
                'target_latency_ms': 50
            },
            'iot_device': {
                'name': 'IoT Edge Device',
                'ram_mb': 512,
                'cpu_cores': 2,
                'max_model_size_mb': 10,
                'target_latency_ms': 200
            },
            'microcontroller': {
                'name': 'Microcontroller (STM32)',
                'ram_mb': 2,
                'cpu_cores': 1,
                'max_model_size_mb': 1,
                'target_latency_ms': 500
            }
        }
        
    def load_tflite_model(self, model_path):
        """Load TFLite model"""
        with open(model_path, 'rb') as f:
            model_content = f.read()
        
        interpreter = tf.lite.Interpreter(model_content=model_content)
        interpreter.allocate_tensors()
        
        return interpreter, len(model_content) / (1024 * 1024)  # Size in MB
    
    def benchmark_model(self, model_path, test_images, num_runs=100):
        """Benchmark model performance"""
        print(f"\nBenchmarking: {model_path}")
        print("-" * 60)
        
        # Load model
        interpreter, model_size = self.load_tflite_model(model_path)
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Warm-up
        sample = test_images[0:1].astype(np.float32)
        if input_details[0]['dtype'] == np.uint8:
            input_scale, input_zero_point = input_details[0]['quantization']
            sample = sample / input_scale + input_zero_point
            sample = sample.astype(np.uint8)
        
        interpreter.set_tensor(input_details[0]['index'], sample)
        interpreter.invoke()
        
        # Benchmark
        latencies = []
        for i in range(num_runs):
            test_img = test_images[i:i+1].astype(np.float32)
            
            if input_details[0]['dtype'] == np.uint8:
                test_img = test_img / input_scale + input_zero_point
                test_img = test_img.astype(np.uint8)
            
            interpreter.set_tensor(input_details[0]['index'], test_img)
            
            start = time.time()
            interpreter.invoke()
            latency = (time.time() - start) * 1000  # ms
            latencies.append(latency)
        
        # Statistics
        results = {
            'model_size_mb': model_size,
            'avg_latency_ms': np.mean(latencies),
            'min_latency_ms': np.min(latencies),
            'max_latency_ms': np.max(latencies),
            'p50_latency_ms': np.percentile(latencies, 50),
            'p95_latency_ms': np.percentile(latencies, 95),
            'p99_latency_ms': np.percentile(latencies, 99),
            'fps': 1000 / np.mean(latencies),
            'latencies': latencies
        }
        
        print(f"Model Size: {results['model_size_mb']:.2f} MB")
        print(f"Average Latency: {results['avg_latency_ms']:.2f} ms")
        print(f"P50/P95/P99: {results['p50_latency_ms']:.2f} / "
              f"{results['p95_latency_ms']:.2f} / {results['p99_latency_ms']:.2f} ms")
        print(f"FPS: {results['fps']:.1f}")
        
        return results
    
    def check_device_compatibility(self, model_results, device_profile):
        """Check if model meets device constraints"""
        checks = {
            'size_ok': model_results['model_size_mb'] <= device_profile['max_model_size_mb'],
            'latency_ok': model_results['avg_latency_ms'] <= device_profile['target_latency_ms']
        }
        
        checks['compatible'] = checks['size_ok'] and checks['latency_ok']
        
        return checks
    
    def simulate_deployment(self, model_paths, test_images):
        """Simulate deployment on different edge devices"""
        print("\n" + "="*70)
        print("EDGE DEVICE DEPLOYMENT SIMULATION")
        print("="*70)
        
        # Benchmark all models
        all_results = {}
        for model_name, model_path in model_paths.items():
            if os.path.exists(model_path):
                all_results[model_name] = self.benchmark_model(model_path, test_images)
            else:
                print(f"\n⚠️  Model not found: {model_path}")
        
        # Check compatibility
        print("\n" + "="*70)
        print("DEVICE COMPATIBILITY ANALYSIS")
        print("="*70)
        
        compatibility_matrix = []
        
        for device_name, device_profile in self.device_profiles.items():
            print(f"\n📱 {device_profile['name']}")
            print(f"   Constraints: Max {device_profile['max_model_size_mb']} MB, "
                  f"< {device_profile['target_latency_ms']} ms latency")
            print("   " + "-" * 60)
            
            device_compat = {'device': device_profile['name']}
            
            for model_name, results in all_results.items():
                checks = self.check_device_compatibility(results, device_profile)
                
                status = "✅ COMPATIBLE" if checks['compatible'] else "❌ NOT SUITABLE"
                reasons = []
                if not checks['size_ok']:
                    reasons.append(f"Size: {results['model_size_mb']:.2f} MB > "
                                 f"{device_profile['max_model_size_mb']} MB")
                if not checks['latency_ok']:
                    reasons.append(f"Latency: {results['avg_latency_ms']:.2f} ms > "
                                 f"{device_profile['target_latency_ms']} ms")
                
                print(f"   {model_name:<25} {status}")
                if reasons:
                    for reason in reasons:
                        print(f"      └─ {reason}")
                
                device_compat[model_name] = checks['compatible']
            
            compatibility_matrix.append(device_compat)
        
        # Visualization
        self.visualize_results(all_results, compatibility_matrix)
        
        return all_results, compatibility_matrix
    
    def visualize_results(self, all_results, compatibility_matrix):
        """Create visualization of results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Edge Device Deployment Analysis', fontsize=16, fontweight='bold')
        
        models = list(all_results.keys())
        
        # 1. Latency Distribution
        ax1 = axes[0, 0]
        for model_name, results in all_results.items():
            ax1.hist(results['latencies'], alpha=0.6, label=model_name, bins=30)
        ax1.set_xlabel('Latency (ms)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Latency Distribution (100 runs)')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # 2. Average Latency Comparison
        ax2 = axes[0, 1]
        latencies = [all_results[m]['avg_latency_ms'] for m in models]
        bars = ax2.barh(models, latencies, color=['#3498db', '#e74c3c', '#f39c12'])
        ax2.set_xlabel('Average Latency (ms)')
        ax2.set_title('Inference Speed Comparison')
        ax2.grid(axis='x', alpha=0.3)
        for bar, lat in zip(bars, latencies):
            width = bar.get_width()
            ax2.text(width, bar.get_y() + bar.get_height()/2.,
                    f'{lat:.2f}ms', ha='left', va='center', fontweight='bold')
        
        # Add device target lines
        colors = ['red', 'orange', 'yellow', 'green']
        for i, (device_name, profile) in enumerate(self.device_profiles.items()):
            ax2.axvline(profile['target_latency_ms'], color=colors[i], 
                       linestyle='--', alpha=0.5, linewidth=1.5,
                       label=f"{profile['name']} target")
        ax2.legend(loc='lower right', fontsize=8)
        
        # 3. Model Size vs Latency
        ax3 = axes[1, 0]
        sizes = [all_results[m]['model_size_mb'] for m in models]
        latencies = [all_results[m]['avg_latency_ms'] for m in models]
        
        scatter = ax3.scatter(sizes, latencies, s=200, alpha=0.6, 
                            c=range(len(models)), cmap='viridis')
        for i, model in enumerate(models):
            ax3.annotate(model, (sizes[i], latencies[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        ax3.set_xlabel('Model Size (MB)')
        ax3.set_ylabel('Latency (ms)')
        ax3.set_title('Size vs Speed Trade-off')
        ax3.grid(alpha=0.3)
        
        # 4. Compatibility Heatmap
        ax4 = axes[1, 1]
        devices = [d['device'] for d in compatibility_matrix]
        
        # Create compatibility matrix
        compat_data = []
        for device_data in compatibility_matrix:
            row = [1 if device_data.get(m, False) else 0 for m in models]
            compat_data.append(row)
        
        im = ax4.imshow(compat_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        ax4.set_xticks(range(len(models)))
        ax4.set_yticks(range(len(devices)))
        ax4.set_xticklabels(models, rotation=45, ha='right')
        ax4.set_yticklabels(devices)
        ax4.set_title('Device Compatibility Matrix')
        
        # Add text annotations
        for i in range(len(devices)):
            for j in range(len(models)):
                text = '✓' if compat_data[i][j] else '✗'
                ax4.text(j, i, text, ha='center', va='center', 
                        color='white', fontweight='bold', fontsize=16)
        
        plt.colorbar(im, ax=ax4, label='Compatible')
        
        plt.tight_layout()
        plt.savefig('results/edge_deployment_analysis.png', dpi=300, bbox_inches='tight')
        print("\n✓ Deployment analysis saved to 'results/edge_deployment_analysis.png'")
    
    def generate_deployment_recommendations(self, all_results, compatibility_matrix):
        """Generate deployment recommendations"""
        print("\n" + "="*70)
        print("DEPLOYMENT RECOMMENDATIONS")
        print("="*70)
        
        for device_data in compatibility_matrix:
            device_name = device_data['device']
            compatible_models = [model for model in all_results.keys() 
                               if device_data.get(model, False)]
            
            print(f"\n📱 {device_name}:")
            if compatible_models:
                print(f"   ✅ Recommended Models: {', '.join(compatible_models)}")
                
                # Find best model (lowest latency among compatible)
                best_model = min(compatible_models, 
                               key=lambda m: all_results[m]['avg_latency_ms'])
                print(f"   🏆 Best Choice: {best_model}")
                print(f"      - Latency: {all_results[best_model]['avg_latency_ms']:.2f} ms")
                print(f"      - Size: {all_results[best_model]['model_size_mb']:.2f} MB")
                print(f"      - FPS: {all_results[best_model]['fps']:.1f}")
            else:
                print("   ❌ No compatible models found")
                print("   💡 Suggestion: Apply more aggressive compression")

def main():
    """Main execution"""
    # Load test data
    print("Loading CIFAR-10 test data...")
    (_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_test = x_test.astype('float32') / 255.0
    
    # Initialize simulator
    simulator = EdgeDeviceSimulator()
    
    # Define models to test
    model_paths = {
        'Quantized': 'models/quantized_model.tflite',
        'Pruned+Quantized': 'models/pruned_quantized_model.tflite'
    }
    
    # Run simulation
    results, compat_matrix = simulator.simulate_deployment(model_paths, x_test[:100])
    
    # Generate recommendations
    simulator.generate_deployment_recommendations(results, compat_matrix)
    
    print("\n" + "="*70)
    print("EDGE DEPLOYMENT SIMULATION COMPLETED!")
    print("="*70)

if __name__ == "__main__":
    main()
