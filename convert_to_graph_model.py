import tensorflow as tf
import tensorflowjs as tfjs

print("Loading Keras model...")
model = tf.keras.models.load_model('dog_breed_classifier.h5')

print("Model summary:")
model.summary()

# Convert to Graph Model format (không bị lỗi TFOpLambda)
print("\nConverting to TensorFlow.js Graph Model...")
tfjs.converters.save_keras_model(model, 'tfjs_graph_model')

print("✅ Conversion complete!")
print("📁 Output folder: tfjs_graph_model/")
print("\nNow copy tfjs_graph_model/ to dog-breed-app/assets/models/")
