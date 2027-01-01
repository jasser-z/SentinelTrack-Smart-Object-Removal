# Vérification de la version 1.0.1

Le 1er janvier 2027, les 25 tests de run_tests.bat ont réussi. Les deux nouveaux contrôles vérifient les limites et collisions des annotations ainsi que les libellés du panneau à 1 280 × 720, 1 366 × 768 et 1 440 × 900. Le défilement donne accès au contenu sur les petits écrans.

Relecture CUDA de la prise de Cup of Couple (Pexels 7303563) sans modification du détecteur ni des seuils. Le journal conserve la sortie à 2,96 s, la critique à 5,80 s et le retour à 8,56 s. Les contrôles de hauteur des textes passent pendant les 293 images. Les compteurs de cadence de la capture incluent le coût de la sauvegarde des images. Voir demo/essai-reel pour les temps source et la comparaison CPU.

Les deux vidéos de la version 1.0.1 sont en H.264 1920 × 1080. Le film commenté dure 125,73 s (3 772 images, 30 i/s). L’extrait dure 27,52 s (688 images, 25 i/s). Le montage ralentit la lecture. Pour tester la généralisation en salle, utiliser une autre vidéo, restée hors des essais.

## Archives des essais de la version 1.0.0

Windows 10 Pro, Intel Core i7-13620H, RTX 4060 Laptop 8 Go, pilote 621.47. Python 3.11.9 CPU et 3.11.15 CUDA, OpenCV 4.11.0.86, ONNX Runtime 1.22.0, PySide6 Essentials 6.8.3.

- install.bat dans un environnement neuf → OK CPU. install.bat cuda → OK CUDA après correction du chemin des bibliothèques cuDNN. Le premier essai a démontré le repli CPU.
- run.bat cpu --demo --smoke et run.bat --demo --smoke → lancement puis arrêt. Capture automatisée de la fenêtre Qt native sur une base neuve. Zone, sélection, lecture, historique, acquittement, statistiques et PDF exercés. Sortie à 7,27 s, disparition à 10,47 s, retour à 12,73 s. Trois captures, trois extraits et un MP4 annoté. La démo a été enregistrée avant l’ajout du diagnostic de cadrage.
- run_tests.bat → 23 tests réussis en 4,260 s. Couverture géométrique, association, états, répétition, horodatages irréguliers, vidéo vide/corrompue, caméra absente simulée, modèle absent, annotations, obstruction et décalage, persistance, export, panoramique inédit et chaîne réelle ONNX CPU. Les messages « moov atom not found » sont attendus sur les fichiers invalides. Un test initial confondait présence physique et visibilité derrière le masque. La vérification corrigée exige une annotation uniquement pour une cible visible.
- Caméra HD réelle, DirectShow, trois images 640 × 480 décodées et analysées localement sans conservation. Aucun essai prolongé sur une scène réelle de retrait. Signal sonore appelé mais audibilité non vérifiée.
- python -m experiments.evaluate dans les deux profils → 90 lignes chacun. P95 de détection à 640 px sur 675 images, CPU 66,80 ms et GPU 12,90 ms. Les vitesses peuvent varier avec la charge et le pilote.
- FFprobe et décodage OpenCV de la démonstration → H.264, 1920 × 1080, 30 i/s, 127,53 s, 3 826 images. Inspection de prises de vue réparties sur le film.

Restent à vérifier sur place le matériel du jury, la prise réelle inédite, les occultations humaines longues et les scènes très encombrées. Aucune certification de fonctionnement continu ou d’identification personnelle.
