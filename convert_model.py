import tensorflow as tf
import tensorflow_hub as hub
import tensorflowjs as tfjs

# Load model with custom objects
custom_objects = {'KerasLayer': hub.KerasLayer}
model = tf.keras.models.load_model('dog_breed_classifier.h5', custom_objects=custom_objects)

print(f"Model input shape: {model.input_shape}")
print(f"Model output shape: {model.output_shape}")

# Convert to TensorFlow.js format
tfjs.converters.save_keras_model(
    model, 
    'cho/dog-recognition/assets/models/tfjs_model'
)

print("✅ Model converted to TensorFlow.js format!")
print("Location: cho/dog-recognition/assets/models/tfjs_model")