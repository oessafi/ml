"""
train_fashion_mnist.py

Runnable Fashion-MNIST training & visualization script.
Usage:
  python train_fashion_mnist.py            # runs with GUI (shows plots)
  python train_fashion_mnist.py --nogui    # runs headless and saves example plots to disk
  python train_fashion_mnist.py --nogui --epochs 1

The script is intentionally conservative in automated runs: use --nogui --epochs 1 for quick verification.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# CLI
parser = argparse.ArgumentParser()
parser.add_argument('--nogui', action='store_true', help='Run headless and save plots to files')
parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
args = parser.parse_args()

nogui = args.nogui
EPOCHS = args.epochs

OUTDIR = os.path.dirname(__file__) or '.'
if not OUTDIR:
    OUTDIR = '.'

if nogui:
    # Use Agg backend to avoid display requirement
    import matplotlib
    matplotlib.use('Agg')

# --- 1. Import des bibliothèques (already done above) ---

# --- 2. Importer le jeu de données Fashion MNIST ---
fashion_mnist = tf.keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# Définir les noms des classes
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# --- 3. Explorer les données ---
print('train_images.shape =', train_images.shape)
print('len(train_labels) =', len(train_labels))
print('train_labels[0:20] =', train_labels[:20])
print('test_images.shape =', test_images.shape)
print('len(test_labels) =', len(test_labels))

# --- 4. Prétraiter les données ---

# Mettre les valeurs à l'échelle (0 à 1)
train_images = train_images / 255.0
test_images = test_images / 255.0

# Helper to either show or save a figure
def show_or_save(filename, nogui):
    if nogui:
        plt.tight_layout()
        plt.savefig(filename, dpi=150)
        print('Saved:', filename)
        plt.close()
    else:
        plt.show()

# Afficher (ou sauvegarder) la première image de l'ensemble d'entraînement
plt.figure()
plt.imshow(train_images[0], cmap=plt.cm.binary)
plt.colorbar()
plt.grid(False)
show_or_save(os.path.join(OUTDIR, 'sample_image_0.png'), nogui)

# Afficher les 25 premières images de l'ensemble d'entraînement (ou sauvegarder)
plt.figure(figsize=(10,10))
for i in range(25):
    plt.subplot(5,5,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(train_images[i], cmap=plt.cm.binary)
    plt.xlabel(class_names[train_labels[i]])
show_or_save(os.path.join(OUTDIR, 'sample_grid_25.png'), nogui)

# --- 5. Construire le modèle ---
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10)
])

# --- 6. Compiler le modèle ---
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# --- 7. Former le modèle ---
print('\nTraining for', EPOCHS, 'epoch(s) ...')
model.fit(train_images, train_labels, epochs=EPOCHS)

# --- 8. Évaluer la précision ---
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print('\nTest accuracy:', test_acc)

# --- 9. Faire des prédictions ---
probability_model = tf.keras.Sequential([model,
                                         tf.keras.layers.Softmax()])

predictions = probability_model.predict(test_images)

# Prédiction pour la première image
print('\nPredictions for first test image (probabilities):')
print(predictions[0])
print('Predicted label index for image 0:', np.argmax(predictions[0]))
print('True label for image 0:', test_labels[0])

# --- 10. Fonctions de visualisation ---

def plot_image(i, predictions_array, true_label, img, nogui=False, outname=None):
    true_lbl = true_label[i]
    img_ = img[i]
    plt.grid(False)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(img_, cmap=plt.cm.binary)
    predicted_label = np.argmax(predictions_array)

    color = 'blue' if predicted_label == true_lbl else 'red'

    plt.xlabel("{} {:2.0f}% ({})".format(class_names[predicted_label],
                                100*np.max(predictions_array),
                                class_names[true_lbl]),
                                color=color)
    if outname:
        show_or_save(outname, nogui)


def plot_value_array(i, predictions_array, true_label, nogui=False, outname=None):
    true_lbl = true_label[i]
    plt.grid(False)
    plt.xticks(range(10))
    plt.yticks([])
    thisplot = plt.bar(range(10), predictions_array, color="#777777")
    plt.ylim([0, 1])
    predicted_label = np.argmax(predictions_array)
    thisplot[predicted_label].set_color('red')
    thisplot[true_lbl].set_color('blue')
    if outname:
        show_or_save(outname, nogui)

# --- 11. Vérifier les prédictions (graphiquement) ---
# Visualiser la prédiction pour l'image 0
i = 0
plt.figure(figsize=(6,3))
plt.subplot(1,2,1)
plot_image(i, predictions[i], test_labels, test_images, nogui=nogui, outname=None)
plt.subplot(1,2,2)
plot_value_array(i, predictions[i], test_labels, nogui=nogui, outname=None)
show_or_save(os.path.join(OUTDIR, f'prediction_image_{i}.png'), nogui)

# Visualiser la prédiction pour l'image 12 (peut être incorrecte)
i = 12
plt.figure(figsize=(6,3))
plt.subplot(1,2,1)
plot_image(i, predictions[i], test_labels, test_images, nogui=nogui, outname=None)
plt.subplot(1,2,2)
plot_value_array(i, predictions[i], test_labels, nogui=nogui, outname=None)
show_or_save(os.path.join(OUTDIR, f'prediction_image_{i}.png'), nogui)

# --- 12. Utiliser le modèle entraîné pour une seule image ---
img = test_images[1]
print('\nSingle image shape (before batching):', img.shape)

# Ajouter l'image à un lot (batch)
img = (np.expand_dims(img, 0))
print('Single image shape (after batching):', img.shape)

# Prédire l'étiquette
predictions_single = probability_model.predict(img)
print('Predictions (single):', predictions_single)

# Afficher le graphique de prédiction pour cet unique exemple
# Note: predictions_single[0] is the 1-D probabilities vector
plt.figure(figsize=(6,3))
plot_value_array(0, predictions_single[0], np.array([test_labels[1]]), nogui=nogui, outname=None)
# Set x tick labels to class names for readability when saved
plt.xticks(range(10), class_names, rotation=45)
show_or_save(os.path.join(OUTDIR, 'prediction_single_image_1.png'), nogui)

# Obtenir l'étiquette prédite
predicted_idx = np.argmax(predictions_single[0])
print('Predicted label index for single image:', predicted_idx)
print('Predicted class name for single image:', class_names[predicted_idx])
print('True class name for single image:', class_names[test_labels[1]])

print('\nScript finished.')

# --- 13. Sauvegarder le modèle ---
# Save the full SavedModel format and an HDF5 copy for convenience
save_dir = os.path.join(OUTDIR, 'fashion_mnist_saved_model')
try:
    # Use the low-level SavedModel exporter to ensure a TF SavedModel directory is created
    tf.saved_model.save(model, save_dir)
    print('Saved SavedModel to:', save_dir)
except Exception as e:
    print('Failed to save SavedModel:', e)

h5_path = os.path.join(OUTDIR, 'fashion_mnist_model.h5')
try:
    model.save(h5_path)  # HDF5 format
    print('Saved HDF5 model to:', h5_path)
except Exception as e:
    print('Failed to save HDF5 model:', e)
