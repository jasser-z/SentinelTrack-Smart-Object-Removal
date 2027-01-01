# Matrice de conformité
|PDF|Exigence et réalisation|Emplacement et preuve|État final|
|---|---|---|---|
|1.1–1.2, 2.1, 4.5|Suivi avec décision de retrait|src, tests de séquence|Vérifié en simulation et sur vidéo externe, test_complete et results/exit.png|
|3.1|Binôme, accord préalable, discuter tout changement majeur, contributions aux choix, code et essais|Jasser Zormati et Oussama Sghir|Binôme identifié. Contributions individuelles et accord préalable à confirmer|
|3.2, 5.1|Cadrage, objectifs, scénarios, comparaison, faisabilité, données. Pas de nouvelle séance du 6 novembre|Rapport et diapositives|Vérifié, rapport p. 3–12 et diapositives 2–13|
|4.1|Vidéo ou caméra, détection, suivi, métier, annotations, interface|main.py, démo|Vérifié sur fichier et essai caméra bref, TEST_REPORT.md|
|4.2|Python modulaire reproductible, matériel, modèle préentraîné justifié, adaptation motivée uniquement|README, install.bat|Vérifié, deux profils installés, modèle préentraîné sans ajustement|
|4.3, 5.2|Sources, conditions, droits, annotations vérifiées, séparation, référence, optimisations, mesures et erreurs|experiments, results|Sources et résultats documentés dans docs/DATA.md, results et demo/essai-reel|
|4.4, clarification en classe rapportée par Jasser Zormati|Vidéo réelle préenregistrée admise pour la démonstration|Cup of Couple, Pexels 7303563, rapport p. 10|Essai réalisé sur 293 images|
|4.4, 5.3, 6.4|Tester une vidéo inédite en salle sans modifier le code ni réentraîner le modèle. Configuration initiale permise|Guide de démonstration|À la soutenance|
|6.1|Dépôt complet, dépendances, résultats, reproduction|GitHub et README|Vérifié, dépôt jasser-z/SentinelTrack-Smart-Object-Removal et tests GitHub Actions|
|6.2|Film fonctionnel du suivi et scénario|MP4|Vérifié, Demo_SentinelTrack.mp4 capturé dans Qt sur la prise externe de Cup of Couple|
|6.3|Documentation technique et slides recommandées|PDF, DOCX, PPTX|Vérifié, 15 pages et 14 diapositives avec notes|
|7|Classroom seul le 1er janvier 2027, tous livrables ou liens accessibles, −1 point par jour|Remise personnelle|à faire|
|8.1–8.2|Semaine des examens, présence obligatoire des deux, questions individuelles, notes différenciées, absence 0/20 sauf justification acceptée|Soutenance, date à communiquer|à venir|
|8.3|Robustesse, suivi stable, code, évaluation critique et originalité|Tests, preuves et analyse|Partiel, 25 tests et suivi hybride, 99,2 % de continuité sur le banc uniquement|


## Audit complémentaire des cinq pages
- Page 1, §1.1–1.2 et 2.1. Le choix du sujet est conforme. Les positions et identités déclenchent sortie, disparition et retour. Les sections 2.2 à 2.5 des pages 1 à 3 sont des alternatives.
- Page 3, §3.1. Aucun justificatif de validation avant développement ni de participation des deux étudiants aux décisions, au code et aux mesures. Toute évolution majeure doit être discutée. Le dépôt ne prouve aucune contribution individuelle.
- Pages 3–4, §4.1–4.5. src/pipeline.py et src/ui.py relient source, zones et règles. src/storage.py conserve des preuves autour de la décision. Les 25 tests incluent la chaîne complète et un nouvel AVI. Voir TEST_REPORT.md. Le test réel sur la tasse complète les essais simulés.
- Page 4, §5.1–5.3. Référence IoU contre association hybride sur neuf variantes, annotations contrôlées, comparaison des seuils et résolutions. Aucun apprentissage local. Une occultation longue donne une fausse alerte. La généralisation sur vidéos réelles reste à établir.
- Pages 4–5, §6.1–6.4. Code et reproduction sur GitHub, démonstration de 125,73 s, rapport et présentation dans la distribution. Réaliser en salle un essai sur une vidéo inédite, sans changement du code ni apprentissage. Le paramétrage initial est admis.
- Page 5, §7 et §8.1–8.3. Rendu exclusivement sur Classroom avec livrables ou liens accessibles. Assistance à la préparation par les guides et 48 questions. La maîtrise individuelle, la présence et le passage réel des deux étudiants restent à démontrer. Les notes peuvent différer.
