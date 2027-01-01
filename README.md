# SentinelTrack — Smart Object Removal

**Binôme — Jasser Zormati et Oussama Sghir** · École Polytechnique de Sousse · 2026/2027

[Rapport technique (PDF)](https://github.com/jasser-z/SentinelTrack-Smart-Object-Removal/releases/download/v1.0.3/Rapport_SentinelTrack.pdf) · [Vidéo de démonstration (MP4)](https://github.com/jasser-z/SentinelTrack-Smart-Object-Removal/releases/download/v1.0.3/Demo_SentinelTrack.mp4) · [Présentation (PDF)](https://github.com/jasser-z/SentinelTrack-Smart-Object-Removal/releases/download/v1.0.3/Soutenance_Smart_Object_Removal.pdf)

Application locale de surveillance d’objets pour le sujet 4, proposition 2.1. L’opérateur désigne un objet détecté et sa zone. SentinelTrack conserve sa trajectoire, différencie une sortie observée d’une perte de visibilité et journalise le retour. Une alerte appelle une vérification humaine.

**[Voir la démonstration sur vidéo réelle (2 min 06 s)](https://github.com/jasser-z/SentinelTrack-Smart-Object-Removal/releases/download/v1.0.3/Demo_SentinelTrack.mp4)** · **[Extrait de 28 s](https://github.com/jasser-z/SentinelTrack-Smart-Object-Removal/releases/download/v1.0.3/Essai_reel_SentinelTrack.mp4)** · [Lecture sur GitHub](demo/essai-reel/Essai_reel_SentinelTrack.mp4) · [Analyse PDF](https://github.com/jasser-z/SentinelTrack-Smart-Object-Removal/releases/download/v1.0.3/Annexe_Essai_Reel.pdf)

[![SentinelTrack suit la tasse au moment où une main la soulève du plateau](demo/essai-reel/sortie.jpg)](demo/essai-reel/Essai_reel_SentinelTrack.mp4)

Une main retire une tasse du plateau, la sort du champ puis la repose. SentinelTrack suit la tasse n° 1 et consigne trois événements. La capture du logiciel est ralentie de moitié. Les heures ci-dessous correspondent à la vidéo source de [Cup of Couple sur Pexels](https://www.pexels.com/video/picking-up-cup-on-a-serving-board-7303563/).

| Temps vidéo | Événement |
|---|---|
| 2,96 s | La tasse sort de la zone surveillée. |
| 5,80 s | Le système signale sa disparition après une sortie observée. |
| 8,56 s | Le suivi hybride confirme le retour de la même piste. |

Sur ces 293 images, le suivi par recouvrement seul détecte la sortie et la disparition. Seul le suivi hybride retrouve la piste au retour. [Comparer les deux méthodes](demo/essai-reel/comparaison_cpu.json) · [Consulter les positions](demo/essai-reel/positions.csv)

![Journal de la tasse n° 1 avec la sortie, la disparition et le retour](demo/essai-reel/journal.jpg)

[Version et documents](https://github.com/jasser-z/SentinelTrack-Smart-Object-Removal/releases/tag/v1.0.3) · [Tests](TEST_REPORT.md) · [Données](docs/DATA.md)

## Installation Windows

Extraire le dépôt dans un dossier accessible en écriture. Installer Python 3.11 x64 avec pip et PATH. Si plusieurs versions coexistent, le lanceur py doit connaître la 3.11. Prévoir Internet une fois pour les dépendances et plusieurs Go libres pour CUDA et les enregistrements. Aucun téléchargement de poids à l’exécution.

~~~bat
install.bat
run.bat
run_tests.bat
~~~

Le profil CPU est portable. Pour une carte NVIDIA avec pilote CUDA 12 compatible, exécuter **install.bat cuda**, puis **run.bat**. Les environnements .cpu et .venv restent séparés. **run.bat cpu** force le CPU. L’application retente sur CPU si CUDA échoue. Sous Windows, vérifier le redistribuable Visual C++ x64 et les autorisations caméra. En ligne de commande Python, installer requirements.txt puis lancer python main.py depuis la racine.

## Rejouer le suivi de la tasse

1. Télécharger le [clip original de 11,72 s](https://videos.pexels.com/video-files/7303563/7303563-hd_1080_1920_25fps.mp4) et choisir **Ouvrir une vidéo**. Le film de démonstration montre déjà les annotations.
2. Garder les réglages hybrides à 640 px, avec une confiance minimale de 0,25. Cliquer sur **+ Zone**, nommer la zone « Plateau » et tracer un rectangle autour de la tasse au repos. Les coins du test sont (188, 530) et (374, 758) dans le repère 506 × 900.
3. Valider, sélectionner la tasse et démarrer. Dans **Incidents**, comparer les heures au [journal du test](demo/essai-reel/incidents.csv).

## Scénario simulé facultatif hors ligne

1. Cliquer sur **Démo** ou ouvrir un fichier MP4, AVI, MKV ou MOV décodable par OpenCV. **Caméra** utilise le périphérique 0. La première image attend la configuration.
2. Cliquer sur **+ Zone**. Donner un nom puis choisir deux coins opposés ou les sommets d’un polygone simple. Pour la démo, inclure la bouteille et laisser le tiers droit hors zone. Valider. Les paramètres Absence et Grâce se sauvegardent par zone et résolution. Vérifier la géométrie à chaque changement de caméra.
3. En mode Sélection, cliquer sur la bouteille. Répéter pour d’autres biens visibles dans la zone active. Démarrer. Pour une cible arrivant plus tard, mettre en pause avant le clic. La zone se renomme avec le champ de texte et **Valider**. Libérer ses objets avant suppression.
4. Examiner la sortie, la disparition et le retour. Arrêter pour finaliser le MP4. Réinitialiser rouvre la source et demande de sélectionner de nouveau les biens.
5. **Incidents** permet de filtrer, acquitter, consulter les preuves et exporter la sélection filtrée en PDF, JSON ou CSV. **Statistiques** compare les sessions. F11 active le plein écran. Les réglages incluent seuil, résolution, association, son, thème et floutage frontal.

## Architecture

- src/detection.py exécute YOLO11n COCO avec ONNX Runtime. Le prétraitement conserve les proportions, puis la suppression des doublons agit par classe.
- src/pipeline.py lit les horodatages ou l’horloge monotone, contrôle le cadrage et dessine les résultats. src/ui.py sérialise les inférences dans un travailleur et conserve Qt et SQLite sur le fil principal.
- src/tracking.py associe une seule détection par identité. La référence exige IoU ≥ 0,30. La variante hybride combine 45 % de recouvrement, 40 % de similarité HSV et 15 % de proximité. La référence de couleur reste fixe.
- La présence exige 0,35 s. Un centre lissé franchit la zone avec une marge de 4 px pendant 0,20 s. Après une grâce de 1 s, deux observations manquantes au minimum et 2 s depuis la dernière détection autorisent une alerte. La confirmation de retour après alarme exige au moins 0,45 s. L’alarme reste verrouillée jusqu’au retour, avec 3 s de délai entre alertes critiques.
- src/storage.py conserve sessions, positions et événements dans data/journal.db. Captures, extraits autour de l’événement (jusqu’à 2 s avant et après), vidéo annotée et rapports sont locaux. SENTINEL_DATA change le répertoire. Les exports vidéo utilisent une cadence fixe sans son, donc la durée peut varier en caméra ou en fréquence variable.

## Reproduction

~~~bat
run_tests.bat
.cpu\Scripts\python -m experiments.evaluate
set BENCH=results/gpu
.venv\Scripts\python -m experiments.evaluate
~~~

La deuxième mesure exige le profil CUDA. Vérifier le champ device. Pour régénérer la démo, lancer python -m experiments.scenes. Pour les graphiques, installer matplotlib puis lancer python -m experiments.plots depuis la racine. Voir [protocole](PROJECT_PLAN.md) et [résultats bruts](results/runs.csv).

|Profil à 640 px|VP|FP|FN|F1 événement|Continuité|i/s hors interface|
|---|---:|---:|---:|---:|---:|---:|
|CPU IoU|6|3|1|0,750|78,7 %|17,34|
|CPU hybride|7|1|0|0,933|99,2 %|17,34|
|CUDA hybride|7|1|0|0,933|99,2 %|93,27|

Neuf scènes simulées partagent un générateur. Une occultation longue produit une fausse alerte. Ce banc ne mesure pas la généralisation à une salle réelle. Les objets identiques, l’éclairage changeant, les déplacements de caméra et les petites cibles peuvent perturber l’identité. Le floutage reste imparfait. Obtenir les accords nécessaires et limiter la conservation locale. Aucun transfert automatique.

[Démonstration commentée sur vidéo réelle (2 min 06 s)](https://github.com/jasser-z/SentinelTrack-Smart-Object-Removal/releases/download/v1.0.3/Demo_SentinelTrack.mp4)

## Provenance et licence

Le binôme a bénéficié de l’assistance de Codex pour le code, les essais automatisés et les supports.

Distribution AGPL-3.0, voir LICENSE et [sources et droits](docs/DATA.md). Les dépendances conservent leurs licences. Références techniques : [YOLO11](https://docs.ultralytics.com/models/yolo11/), [YOLOv8](https://docs.ultralytics.com/models/yolov8/), [RT-DETR](https://docs.ultralytics.com/models/rtdetr/), [ByteTrack](https://arxiv.org/abs/2110.06864), [BoT-SORT](https://arxiv.org/abs/2206.14651), [Deep SORT](https://arxiv.org/abs/1703.07402). Les trois derniers sont étudiés à titre comparatif. L’association implémentée est spécifique à ce projet.
