# Sujet 5 : Predicting Trends and Engagement on Social Networks

Mini-projet Machine Learning RT4, méthodologie **CRISP-DM**.

Le but est de prédire l'engagement d'une publication (réactions, commentaires, partages) **avant sa mise en ligne**. Le modèle tient compte des rythmes tunisiens : nuits du Ramadan, Aïd, soldes, rentrée, été et heures de pointe. Les campagnes (Ooredoo, Tunisie Telecom, Délice…) peuvent ainsi optimiser l'heure de publication, la longueur du texte, le ton et les mots-clés.

Explication détaillée du fonctionnement du modèle (cible, variables, validation, multilinguisme, limites) : [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

## Structure

```text
config.py                    Sources à scraper (pages FB médias/marques, groupes, Instagram), chemins, paramètres
scraper/social_scraper.py    Scraper Playwright (Facebook + Instagram) qui intercepte le GraphQL JSON
src/calendar_tn.py           Calendrier tunisien : Ramadan, Aïds, soldes, rentrée, été, créneaux horaires
src/features.py              Nettoyage, normalisation du texte, variables (calendrier, texte, émotions, audience), cibles
src/modeling.py              Modèle de régression (réactions, commentaires, partages), probabilité de viralité, validation
src/emotion_lexicon.py       Lexique d'émotions appris à partir des emojis des publications collectées
src/predictor.py             Prédiction d'un brouillon (utilisé par les interfaces)
src/train.py                 Entraînement, évaluation (découpage temporel), sauvegarde des meilleurs modèles
src/generate_demo_data.py    Jeu SYNTHÉTIQUE au même format (pour tester le pipeline sans scraping)
notebooks/CRISP_DM_Sujet5_Engagement.ipynb   Rapport complet avec les 6 phases CRISP-DM
notebooks/Pertinence_variables.ipynb         Pertinence des variables : graphiques et verdict par variable
src/feature_analysis.py      Analyse de pertinence (figures dans reports/figures/pertinence/)
app/streamlit_app.py         Déploiement : prédiction, meilleur créneau, optimisation du texte
app/live_server.py, live.html Interface web temps réel (prédiction à chaque frappe)
reports/figures/             Graphiques générés par le notebook
```

## Installation

```bash
pip install -r requirements.txt
playwright install chromium
```

## 1. Collecte des données (web scraping)

1. Dans `config.py`, vérifiez les URL des pages et **remplacez les `REPLACE_...`** par les URL réelles des groupes Facebook et des comptes Instagram. Mettez aussi à jour le nombre d'abonnés.
2. Connectez-vous une fois avec votre compte. La session est sauvegardée dans `.fb_session/` :

   ```bash
   python -m scraper.social_scraper login
   ```

3. Lancez le scraping :

   ```bash
   python -m scraper.social_scraper scrape --sources mosaique_fm shems_fm nessma jawhara_fm --max-posts