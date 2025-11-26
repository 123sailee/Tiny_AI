"""
Tiny AI for Edge Devices - CIFAR-10 Image Classification
Author: [Your Name]
Project: Model Compression & Optimization for Edge Deployment

This project demonstrates:
1. Training a baseline CNN on CIFAR-10
2. Model compression via pruning and quantization
3. Performance comparison across different optimization techniques
4. Edge deployment simulation

Requirements:
pip install tensorflow tensorflow-model-optimization numpy matplotlib pillow
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential
import tensorflow_model_optimization as tfmot
import numpy as np
import matplotlib.pyplot as plt
import time

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class TinyAIProject:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.history = None
        
    def load_data(self):
        """Load and preprocess CIFAR-10 dataset"""
        print("Loading CIFAR-10 dataset...")
        (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
        
        # Normalize pixel values
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        
        # Convert labels to categorical
        y_train = keras.utils.to_categorical(y_train, 10)
        y_test = keras.utils.to_categorical(y_test, 10)
        
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test
        
        print(f"Training samples: {x_train.shape[0]}")
        print(f"Test samples: {x_test.shape[0]}")
        
    def create_baseline_model(self):
        """Create baseline CNN model"""
        print("\nCreating baseline CNN model...")
        model = Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_baseline(self, epochs=20):
        """Train the baseline model"""
        print("\n" + "="*60)
        print("STEP 1: Training Baseline Model")
        print("="*60)
        
        model = self.create_baseline_model()
        
        # Data augmentation
        datagen = keras.preprocessing.image.ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True
        )
        
        # Callbacks
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True
        )
        
        lr_schedule = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3
        )
        
        # Train
        self.history = model.fit(
            datagen.flow(self.x_train, self.y_train, batch_size=128),
            epochs=epochs,
            validation_data=(self.x_test, self.y_test),
            callbacks=[early_stop, lr_schedule],
            verbose=1
        )
        
        self.models['baseline'] = model
        self.evaluate_model(model, 'Baseline Model')
        
        # Save model
        model.save('models/baseline_model.h5')
        print("\n✓ Baseline model saved to 'models/baseline_model.h5'")
        
    def apply_pruning(self):
        """Apply magnitude-based pruning"""
        print("\n" + "="*60)
        print("STEP 2: Applying Pruning")
        print("="*60)
        
        # Load baseline model
        base_model = self.models['baseline']
        
        # Define pruning schedule
        pruning_params = {
            'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
                initial_sparsity=0.0,
                final_sparsity=0.5,
                begin_step=0,
                end_step=1000
            )
        }
        
        # Apply pruning
        model_for_pruning = tfmot.sparsity.keras.prune_low_magnitude(
            base_model, **pruning_params
        )
        
        model_for_pruning.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Fine-tune with pruning
        callbacks = [
            tfmot.sparsity.keras.UpdatePruningStep(),
            tfmot.sparsity.keras.PruningSummaries(log_dir='logs')
        ]
        
        print("\nFine-tuning pruned model...")
        model_for_pruning.fit(
            self.x_train, self.y_train,
            batch_size=128,
            epochs=5,
            validation_data=(self.x_test, self.y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        # Strip pruning wrappers
        pruned_model = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
        
        self.models['pruned'] = pruned_model
        self.evaluate_model(pruned_model, 'Pruned Model (50% sparsity)')
        
        # Save
        pruned_model.save('models/pruned_model.h5')
        print("\n✓ Pruned model saved")
        
    def apply_quantization(self):
        """Apply post-training quantization"""
        print("\n" + "="*60)
        print("STEP 3: Applying Quantization")
        print("="*60)
        
        base_model = self.models['baseline']
        
        # Convert to TFLite with quantization
        converter = tf.lite.TFLiteConverter.from_keras_model(base_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Representative dataset for calibration
        def representative_dataset():
            for i in range(100):
                yield [self.x_train[i:i+1].astype(np.float32)]
        
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
        
        quantized_tflite_model = converter.convert()
        
        # Save quantized model
        os.makedirs('models', exist_ok=True)
        with open('models/quantized_model.tflite', 'wb') as f:
            f.write(quantized_tflite_model)
        
        print("\n✓ Quantized model saved to 'models/quantized_model.tflite'")
        
        # Evaluate quantized model
        self.evaluate_tflite_model(quantized_tflite_model, 'Quantized Model (INT8)')
        
    def apply_pruning_and_quantization(self):
        """Combine pruning and quantization"""
        print("\n" + "="*60)
        print("STEP 4: Applying Pruning + Quantization")
        print("="*60)
        
        pruned_model = self.models['pruned']
        
        # Convert to TFLite with quantization
        converter = tf.lite.TFLiteConverter.from_keras_model(pruned_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        def representative_dataset():
            for i in range(100):
                yield [self.x_train[i:i+1].astype(np.float32)]
        
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
        
        pruned_quantized_model = converter.convert()
        
        # Save
        with open('models/pruned_quantized_model.tflite', 'wb') as f:
            f.write(pruned_quantized_model)
        
        print("\n✓ Pruned + Quantized model saved")
        
        self.evaluate_tflite_model(pruned_quantized_model, 'Pruned + Quantized Model')
        
    def evaluate_model(self, model, model_name):
        """Evaluate Keras model"""
        print(f"\nEvaluating {model_name}...")
        
        # Measure accuracy
        loss, accuracy = model.evaluate(self.x_test, self.y_test, verbose=0)
        
        # Measure inference time
        start_time = time.time()
        _ = model.predict(self.x_test[:100], verbose=0)
        inference_time = (time.time() - start_time) / 100 * 1000  # ms per image
        
        # Get model size
        model.save('temp_model.h5')
        model_size = os.path.getsize('temp_model.h5') / (1024 * 1024)  # MB
        os.remove('temp_model.h5')
        
        self.results[model_name] = {
            'accuracy': accuracy * 100,
            'size_mb': model_size,
            'inference_time_ms': inference_time
        }
        
        print(f"  Accuracy: {accuracy*100:.2f}%")
        print(f"  Model Size: {model_size:.2f} MB")
        print(f"  Inference Time: {inference_time:.2f} ms/image")
        
    def evaluate_tflite_model(self, tflite_model, model_name):
        """Evaluate TFLite model"""
        print(f"\nEvaluating {model_name}...")
        
        # Initialize interpreter
        interpreter = tf.lite.Interpreter(model_content=tflite_model)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Evaluate accuracy
        correct = 0
        total_time = 0
        
        for i in range(len(self.x_test)):
            # Prepare input
            input_data = self.x_test[i:i+1].astype(np.float32)
            
            # Handle quantized input
            if input_details[0]['dtype'] == np.uint8:
                input_scale, input_zero_point = input_details[0]['quantization']
                input_data = input_data / input_scale + input_zero_point
                input_data = input_data.astype(np.uint8)
            
            interpreter.set_tensor(input_details[0]['index'], input_data)
            
            # Measure inference time
            start = time.time()
            interpreter.invoke()
            total_time += (time.time() - start)
            
            # Get prediction
            output_data = interpreter.get_tensor(output_details[0]['index'])
            
            # Handle quantized output
            if output_details[0]['dtype'] == np.uint8:
                output_scale, output_zero_point = output_details[0]['quantization']
                output_data = (output_data.astype(np.float32) - output_zero_point) * output_scale
            
            pred = np.argmax(output_data)
            true = np.argmax(self.y_test[i])
            
            if pred == true:
                correct += 1
        
        accuracy = (correct / len(self.x_test)) * 100
        inference_time = (total_time / len(self.x_test)) * 1000  # ms
        
        # Get model size
        model_size = len(tflite_model) / (1024 * 1024)  # MB
        
        self.results[model_name] = {
            'accuracy': accuracy,
            'size_mb': model_size,
            'inference_time_ms': inference_time
        }
        
        print(f"  Accuracy: {accuracy:.2f}%")
        print(f"  Model Size: {model_size:.2f} MB")
        print(f"  Inference Time: {inference_time:.2f} ms/image")
        
    def create_comparison_report(self):
        """Generate comparison visualizations"""
        print("\n" + "="*60)
        print("GENERATING COMPARISON REPORT")
        print("="*60)
        
        # Extract data
        models = list(self.results.keys())
        accuracies = [self.results[m]['accuracy'] for m in models]
        sizes = [self.results[m]['size_mb'] for m in models]
        times = [self.results[m]['inference_time_ms'] for m in models]
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Tiny AI Model Comparison Report', fontsize=16, fontweight='bold')
        
        # 1. Accuracy comparison
        ax1 = axes[0, 0]
        bars1 = ax1.bar(models, accuracies, color=['#3498db', '#e74c3c', '#f39c12', '#2ecc71'])
        ax1.set_ylabel('Accuracy (%)', fontweight='bold')
        ax1.set_title('Model Accuracy Comparison')
        ax1.set_ylim([min(accuracies) - 5, 100])
        ax1.grid(axis='y', alpha=0.3)
        for bar, acc in zip(bars1, accuracies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{acc:.1f}%', ha='center', va='bottom')
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=15, ha='right')
        
        # 2. Model size comparison
        ax2 = axes[0, 1]
        bars2 = ax2.bar(models, sizes, color=['#3498db', '#e74c3c', '#f39c12', '#2ecc71'])
        ax2.set_ylabel('Size (MB)', fontweight='bold')
        ax2.set_title('Model Size Comparison')
        ax2.grid(axis='y', alpha=0.3)
        for bar, size in zip(bars2, sizes):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{size:.2f}MB', ha='center', va='bottom')
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=15, ha='right')
        
        # 3. Inference time comparison
        ax3 = axes[1, 0]
        bars3 = ax3.bar(models, times, color=['#3498db', '#e74c3c', '#f39c12', '#2ecc71'])
        ax3.set_ylabel('Inference Time (ms)', fontweight='bold')
        ax3.set_title('Inference Speed Comparison')
        ax3.grid(axis='y', alpha=0.3)
        for bar, t in zip(bars3, times):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{t:.2f}ms', ha='center', va='bottom')
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=15, ha='right')
        
        # 4. Compression ratio
        ax4 = axes[1, 1]
        baseline_size = sizes[0]
        compression_ratios = [baseline_size / s for s in sizes]
        bars4 = ax4.bar(models, compression_ratios, color=['#3498db', '#e74c3c', '#f39c12', '#2ecc71'])
        ax4.set_ylabel('Compression Ratio', fontweight='bold')
        ax4.set_title('Model Compression Ratio (vs Baseline)')
        ax4.grid(axis='y', alpha=0.3)
        for bar, ratio in zip(bars4, compression_ratios):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{ratio:.1f}x', ha='center', va='bottom')
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=15, ha='right')
        
        plt.tight_layout()
        plt.savefig('results/comparison_report.png', dpi=300, bbox_inches='tight')
        print("\n✓ Comparison report saved to 'results/comparison_report.png'")
        
        # Print summary table
        print("\n" + "="*80)
        print("FINAL RESULTS SUMMARY")
        print("="*80)
        print(f"{'Model':<30} {'Accuracy':<12} {'Size':<12} {'Inference':<15} {'Compression'}")
        print("-"*80)
        for i, model in enumerate(models):
            print(f"{model:<30} {accuracies[i]:>6.2f}%     {sizes[i]:>6.2f} MB   "
                  f"{times[i]:>7.2f} ms      {compression_ratios[i]:>5.1f}x")
        print("="*80)
        
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy
        ax1.plot(self.history.history['accuracy'], label='Train')
        ax1.plot(self.history.history['val_accuracy'], label='Validation')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Model Accuracy Over Training')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Loss
        ax2.plot(self.history.history['loss'], label='Train')
        ax2.plot(self.history.history['val_loss'], label='Validation')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.set_title('Model Loss Over Training')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/training_history.png', dpi=300, bbox_inches='tight')
        print("✓ Training history saved to 'results/training_history.png'")

def main():
    """Main execution function"""
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    print("="*60)
    print("TINY AI FOR EDGE DEVICES - CIFAR-10 PROJECT")
    print("="*60)
    
    # Initialize project
    project = TinyAIProject()
    
    # Step 1: Load data
    project.load_data()
    
    # Step 2: Train baseline
    project.train_baseline(epochs=5)
    project.plot_training_history()
    
    # Step 3: Apply pruning
    project.apply_pruning()
    
    # Step 4: Apply quantization
    project.apply_quantization()
    
    # Step 5: Apply both
    project.apply_pruning_and_quantization()
    
    # Step 6: Generate report
    project.create_comparison_report()
    
    print("\n" + "="*60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files:")
    print("  📁 models/")
    print("     - baseline_model.h5")
    print("     - pruned_model.h5")
    print("     - quantized_model.tflite")
    print("     - pruned_quantized_model.tflite")
    print("  📁 results/")
    print("     - comparison_report.png")
    print("     - training_history.png")
    print("\n✓ All models and reports generated successfully!")

if __name__ == "__main__":
    main()
