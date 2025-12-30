import tensorflow as tf
import tensorflowjs as tfjs
import tensorflow_hub as hub
import os

# 1. Paths
input_path = 'D:/Dog/dog_breed_classifier.h5' 
output_path = 'D:/Dog/cho/cho/dog-recognition/assets/models/tfjs_model_fixed'

print(f"Input model: {input_path}")
print(f"Output directory: {output_path}")

# Ensure output directory exists
os.makedirs(output_path, exist_ok=True)

# 2. Load model
print("Loading Keras model...")
try:
    model = tf.keras.models.load_model(input_path, custom_objects={'KerasLayer': hub.KerasLayer})
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# 3. Convert to TFJS
print("Converting...")
try:
    tfjs.converters.save_keras_model(
        model, 
        output_path,
        weight_shard_size_bytes=4194304 # 4MB shard
    )
    print(f"✅ Conversion complete! Files saved to {output_path}")
except Exception as e:
    print(f"Error converting model: {e}")
    exit(1)
