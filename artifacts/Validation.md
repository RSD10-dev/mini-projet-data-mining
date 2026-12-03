# Journal de validation · V4 FINAL

## Exécutions vérifiées

- Installation neuve des dépendances sous Linux avec Python 3.12. Les versions utilisées sont dans environment_linux.txt.
- Acquisition du dataset Kaggle et reconstruction dans un autre dossier. Le train téléchargé compte 100 000 lignes et 28 colonnes. Le panel reconstruit est identique octet par octet au panel préparé livré. Les deux panels restent lisibles et leurs SHA-256 sont vérifiés.
- Les 13 modèles de V3 sont conservés. Les résultats des 100 configurations principales sont contrôlés à partir des cinq scores et des sorties enregistrées. Les recherches principales complètes ne sont pas relancées pour cette édition d’audit.
- Les 260 000 prédictions du test interne sont rejouées depuis les modèles. Métriques, classes prédites, probabilités, matrices de confusion et intervalles bootstrap sont comparés aux artefacts.
- Étude secondaire rejouée sur 700 clients d’apprentissage avec 28 configurations, dont deux degrés polynomiaux. Pas de calcul exact sur 80 000 lignes.
- Les neuf notebooks ont été reconstruits depuis les sources et exécutés. Leurs sorties et leurs sources figurent dans le ZIP. Le rapport final de 67 pages a été régénéré, puis le sommaire et le texte du PDF contrôlés.
- Suite locale de 15 tests réussis. Navigation des 15 pages Streamlit et filtrage par client dans AppTest. Sous Chromium, capture de trois pages, soumission d’un profil, rejet d’un CSV incomplet, export d’un CSV valide et téléchargement du rapport sous blocage des requêtes non locales.
- L’ancienne CLI s’arrête sans écrire dans la livraison. Une reproduction avec CSV inexistant échoue dans un dossier temporaire avant publication de la sortie. Le pipeline complet n’a pas été relancé d’un seul bloc en V4. Les validations séparent ce cas des étapes exécutées et du benchmark V3 repris.
- Windows est prévu dans GitHub Actions et n’a pas été exécuté dans cet environnement Linux. Le dépôt cible est visible en lecture seule. Aucune publication ni contribution Git n’a été effectuée pour les étudiants.

## Interface V5 · vérification de livraison

- V5 conserve les deux panels, les 13 modèles, les sorties scientifiques et les neuf notebooks de V4. Les modèles ne sont pas réentraînés pour la refonte.
- Sous Linux avec Python 3.12, 32 tests réussis. Les quinze routes directes et la validation des champs sont couvertes. Les 13 modèles ont été rechargés et leurs sorties vérifiées.
- Chromium a parcouru les quinze pages via la navigation, exécuté l’analyse individuelle du profil d’exemple, comparé deux modèles, téléchargé le CSV et le PDF individuel, rejeté un CSV incomplet, traité un lot de quatre profils et téléchargé le PDF scientifique. Les requêtes hors serveur local étaient bloquées.
- Les quinze captures de pages sont dans docs/screenshots. Accueil et formulaire contrôlés à 1920 × 1080, 1366 × 768, 1280 × 720, 1024 × 768 et 768 × 1024. Les courbes longues utilisent SVG pour demeurer utilisables sans WebGL.
- Le correctif a été vérifié sur la V4 originale et sur la même base avec le correctif UI précédent. Le lancement V5 sous Windows n’a pas été répété dans l’environnement de livraison.
