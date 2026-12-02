import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.preprocessing import image_dataset_from_directory

#PARAMÈTRES
TAILLE_IMAGE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.00005

BASE = "/home/dinyah/Documents/Master/M2/cur/Examen"

#CHARGEMENT DES DONNÉES
dataset_train = image_dataset_from_directory(
    BASE + "/Donnees/Entrainement",
    image_size=TAILLE_IMAGE,
    batch_size=BATCH_SIZE,
    label_mode='int'
)

dataset_test = image_dataset_from_directory(
    BASE + "/Donnees/Test",
    image_size=TAILLE_IMAGE,
    batch_size=BATCH_SIZE,
    label_mode='int'
)

classes = dataset_train.class_names
print("\nClasses : ")
print(classes)

#NORMALISATION
normalisation = layers.Rescaling(1./255)

dataset_train = dataset_train.map(
    lambda x, y: (normalisation(x), y)
)

dataset_test = dataset_test.map(
    lambda x, y: (normalisation(x), y)
)

#MODÈLE
modele = tf.keras.Sequential([
    layers.Flatten(
        input_shape=(64, 64, 3)
    ),

    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),

    layers.Dense(4, activation='softmax')

])

#COMPILATION
modele.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

#RÉSUMÉ
print("\n===== RÉSUMÉ DU MODÈLE =====")
modele.summary()

#ENTRAÎNEMENT
print("\n===== ENTRAÎNEMENT =====")

historique = modele.fit(
    dataset_train,
    validation_data=dataset_test,
    epochs=EPOCHS
)

#ÉVALUATION
print("\n===== ÉVALUATION =====")

loss, accuracy = modele.evaluate(dataset_test)

print(f"\nLoss      : {loss:.4f}")
print(f"Accuracy  : {accuracy:.4f}")

#SAUVEGARDE
modele.save(BASE + "/Modeles/modele_vetements.keras")

print("\nModèle sauvegardé : modele_vetements.keras")