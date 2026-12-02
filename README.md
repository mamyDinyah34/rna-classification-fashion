# Classification d'images avec un réseau de neurones Dense (4 classes, softmax)

Projet de classification d'images en **4 classes** avec un réseau de neurones **non profond** (couches `Dense` uniquement) et une sortie **softmax**, en TensorFlow / Keras.

Après l'entraînement, on choisit une image et le programme affiche sa classe prédite.

## Résultats

| Jeu de données | Classes | Accuracy test |
|---|---|---|
| Vêtements (Fashion-MNIST) | Baskets, Pantalons, Sacs, T_shirts | **≈ 98,5 à 99,5 %** |
| Vêtements proches (Fashion-MNIST) | T_shirts, Chemises, Pulls, Manteaux | ≈ 78 % |
| Animaux (photos personnelles) | Chats, Chiens, Tigres, Autres | ≈ 37 à 43 % |

Le score dépend surtout des données : un réseau Dense reconnaît très bien des images simples et centrées, mais mal des photos variées (décors, poses, couleurs). Les scores animaux et vêtements proches ont été obtenus avec des réglages différents, ils servent de comparaison indicative.

> Le jeu de test sert aussi de validation : les scores sont donc légèrement optimistes.

## Modèle

```python
Flatten (64 x 64 x 3)
Dense(128, relu)
Dense(64, relu)
Dense(32, relu)
Dense(4, softmax)
```

- Optimiseur : Adam, learning rate `0.00005`
- Perte : `sparse_categorical_crossentropy`
- 20 epochs, batch de 32, images 64 × 64, pixels divisés par 255

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install tensorflow matplotlib numpy
```

Bibliothèques utilisées : TensorFlow / Keras, NumPy, Matplotlib et Tkinter (voir ci-dessous).

### Tkinter (Tk)

`prediction.py` utilise **Tkinter** (`Tk`, `filedialog`) pour ouvrir la fenêtre de choix d'image. Cette bibliothèque est fournie avec Python mais ne s'installe pas avec `pip` :

| Système | Installation |
|---|---|
| Linux (Debian, Ubuntu) | `sudo apt install python3-tk` |
| Windows, macOS | Déjà inclus avec Python (cocher *tcl/tk* à l'installation si besoin) |

Vérification :

```bash
python -c "import tkinter; print('Tk OK')"
```

## Données

Les données sont des images extraites de [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando Research, licence MIT) : 400 images d'entraînement et 50 images de test par classe.

Structure attendue (les noms de dossiers doivent être **identiques** dans `Entrainement` et `Test`) :

```
Donnees/
├── Entrainement/
│   ├── Baskets/      (400 images)
│   ├── Pantalons/
│   ├── Sacs/
│   └── T_shirts/
└── Test/
    └── (les mêmes 4 dossiers, 50 images chacun)
```

## Utilisation

Adaptez `BASE` au début des scripts, puis :

```bash
python entrainement.py   # entraînement, évaluation, sauvegarde du modèle
python prediction.py     # choisir une image et afficher sa classe
```

Au lancement, vérifiez que l'affichage indique 1600 images d'entraînement et 200 de test, en 4 classes :

```
['Baskets', 'Pantalons', 'Sacs', 'T_shirts']
```

## Images 

<img width="725" height="188" alt="Capture d’écran du 2026-12-02 23-15-01" src="https://github.com/user-attachments/assets/f0e277f8-ca73-4b27-8782-58bd14bfa89e" />

<img width="628" height="556" alt="Capture d’écran du 2026-12-02 23-16-13" src="https://github.com/user-attachments/assets/25b78fc6-5c96-46c0-add8-528514990824" />


## Crédits

- Fashion-MNIST : Xiao, Rasul, Vollgraf, *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, 2017 ([arXiv:1708.07747](https://arxiv.org/abs/1708.07747)).
