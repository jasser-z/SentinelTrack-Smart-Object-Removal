# Origine, droits et protocole

## Modèle
[YOLO11n de détection, poids officiels](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt), COCO, [AGPL-3.0](https://www.ultralytics.com/license). Export local avec Ultralytics 8.4.191 et ONNX 1.19.0, sans apprentissage. L’export dynamique de 10,1 Mio est versionné pour le mode hors ligne. Pour le reproduire dans un environnement à part, placer les poids officiels dans models puis utiliser YOLO('models/yolo11n.pt').export(format='onnx',dynamic=True,simplify=False,opset=17). Les métadonnées peuvent modifier le hachage.
- SHA-256 PT 0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1
- SHA-256 ONNX d32df2dd67489ac906c5755721cf22b572f7c2514e0fd1d8599a06e2fde5ef75

## Essai complémentaire sur vidéo réelle

[Picking Up Cup on a Serving Board](https://www.pexels.com/video/picking-up-cup-on-a-serving-board-7303563/), Cup of Couple, [licence Pexels](https://www.pexels.com/license/). La source externe en 1080 × 1920 à 25 i/s dure 11,72 s. Le dossier demo/essai-reel contient le film du logiciel et les résultats de la séance. L’enregistrement de l’interface est ralenti pour la lecture. Le fichier original reste chez Pexels. Cet exemple unique, choisi après inspection, est distinct des neuf simulations et du test inédit en salle.

## Développement
Le générateur original experiments/scenes.py produit une bouteille sur un comptoir, sans personne. demo/atelier.mp4 contient 225 images, 960 × 540, 15 i/s, 15 s. Le masque opaque entre 4 et 4,85 s simule une occultation. Mouvement intérieur dès 2 s, déplacement vers la sortie dès 6 s, disparition à 8,5 s et retour à 12 s. Le bouton Démo utilise cette simulation uniquement. Les captures de la version 1.0.1 et la vidéo commentée proviennent du test réel externe décrit plus haut. Le temps est ralenti et des arrêts facilitent la lecture.
La photo [coffee](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) de Rachel Michetti, CC0, vient de [scikit-image v0.24.0](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/coffee.png). Le test crée un AVI MJPG de 12 vues décalées à 10 i/s en 600 × 400. Ce panoramique artificiel vérifie une nouvelle entrée.

## Évaluation contrôlée
Neuf variantes en mémoire, 15 s chacune, 5 i/s, 960 × 540. static garde la bouteille immobile, mask prolonge un masquage entre 6 et 10 s sans retrait. abrupt supprime l’objet sans sortie préalable. fast accélère la sortie à 0,4 s. dark multiplie les intensités par 0,23. tilt applique 8 degrés et shake une oscillation de 5 degrés. pair ajoute une seconde bouteille et cup une tasse. Les sept derniers cas retirent uniquement la première bouteille à 8,5 s. Chaque cas contient aussi le masque court. Il ne s’agit pas de prises indépendantes.
Les coordonnées sont dérivées des contours dessinés puis transformées avec l’image. Le masque exclut les boîtes invisibles. tests/test_core.py contrôle les bornes et les identités à quatre instants. Les observations JSONL donnent scène, taille réseau, temps, annotations (id, classe, boîte), prédictions et durée de détection en ms. Les fichiers par scène gardent les centres et états hybrides à 640 px. Les dernières positions persistent pendant une absence.
Chaque profil utilise la même inférence par image et résolution. Seules les classes 39 et 41 sont évaluées. Initialisation automatique par vérité terrain à t=0 pour simuler le clic, seulement si IoU ≥ 0,50. Une identité jamais enregistrée pénalise la continuité. Le score de continuité divise les appariements de bonne identité par toutes les annotations visibles. Une fragmentation compte une reprise après perte visible. Le F1 événement vaut 2 VP / (2 VP + FP + FN). Une alerte supplémentaire reste un FP. Les mesures de débit couvrent la détection et la mise à jour des pistes, hors génération, lecture, affichage et preuves. Les essais CPU et CUDA ont eu lieu sous une charge système variable.
Aucune séparation d’apprentissage nécessaire. Les variantes de validation partagent les mêmes graphismes que la démo. La vidéo de la tasse est évaluée séparément.

## Essai en soutenance
Choisir une autre vidéo réelle, éventuellement préenregistrée, dont les droits permettent cet usage. Noter sa source et la garder hors du développement, des tests et des réglages. En salle, ouvrir le fichier, définir la zone, sélectionner la cible et lancer le suivi sans changer le code ni les poids. Comparer le journal aux actions visibles.
