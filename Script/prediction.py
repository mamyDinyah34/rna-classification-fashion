from tkinter import Tk, filedialog

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

BASE = "/home/dinyah/Documents/Master/M2/cur/Examen"

classes = ['Baskets', 'Pantalons', 'Sacs', 'T_shirts']

modele = tf.keras.models.load_model(BASE + "/Modeles/modele_vetements.keras")

#Choisir une image
Tk().withdraw()
chemin = filedialog.askopenfilename(title="Choisir une image")

image = tf.keras.utils.load_img(
    chemin, target_size=(64, 64), interpolation="bilinear")
x = tf.keras.utils.img_to_array(image) / 255.0

#Prédiction
probabilites = modele.predict(np.array([x]))[0]
indice = np.argmax(probabilites)

plt.imshow(tf.keras.utils.load_img(chemin))
plt.title(f"{classes[indice]} : {probabilites[indice] * 100:.1f} %")
plt.axis("off")
plt.show()