# Sujet 5 : Predicting Trends and Engagement on Social Networks

Mini-projet Machine Learning RT4, méthodologie **CRISP-DM**.

Le but est de prédire l'engagement d'une publication (réactions, commentaires, partages) **avant sa mise en ligne**. Le modèle tient compte des rythmes tunisiens : nuits du Ramadan, Aïd, soldes, rentrée, été et heures de pointe. Les campagnes (Ooredoo, Tunisie Telecom, Délice…) peuvent ainsi optimiser l'heure de publication, la longueur du texte, le ton et les mots-clés.

Explication détaillée du fonctionnement du modèle (cible, variables, validation, multilinguisme, limites) : [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

## Structure

```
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
   python -m scraper.social_scraper scrape --sources mosaique_fm shems_fm nessma jawhara_fm --max-posts 400
   python -m scraper.social_scraper scrape --all --max-posts 300
   python -m scraper.social_scraper scrape --sources nessma jawhara_fm --since 2025-01-01   # remonte jusqu'à une date
   ```
   Groupes Facebook publics (Entraide, E-commerce, Bons plans). Renseignez d'abord leurs URL dans `config.py` :
   ```bash
   python -m scraper.social_scraper scrape --sources grp_bons_plans grp_ecommerce grp_entraide --max-posts 300
   ```
   Chaque source produit `data/raw/<source>.csv`. Le fichier est écrit à la fin de chaque source, pas pendant le défilement. Si vous relancez le scraping, les nouveaux posts sont fusionnés avec les anciens et les compteurs mis à jour.

Le scraper lit les réponses **GraphQL** que Facebook charge pendant le défilement. Il ne lit pas le HTML, dont les classes CSS sont obfusquées et changent souvent. Facebook modifie régulièrement ses structures internes : si plus aucun post n'est récupéré, adaptez `parse_fb_story()`.

Scrapez uniquement des contenus publics, lentement, à des fins pédagogiques.

## 2. Entraînement

```bash
python -m src.train          # utilise data/raw/*.csv si présents, sinon le jeu de démo
python -m src.train --demo   # force le jeu synthétique
```

**Sorties.** Le modèle prédit les **réactions**, **commentaires** et **partages** d'une publication **en % de l'habitude de la page**, à partir du **texte**, de la **date** et des **interactions habituelles** de la page (curseur) — sans jamais connaître la page elle-même. La page sert seulement à normaliser les cibles pendant l'entraînement (médiane de ses 20 posts précédents). Dans l'interface, un curseur indique les interactions habituelles de votre page et ramène les pourcentages à votre échelle. **Viral** = au moins 3× les interactions habituelles.

**Modèle.** Ridge, Gradient Boosting et leur ensemble sont comparés ; le meilleur est sauvegardé dans `models/engagement.joblib`. Option `USE_AUDIENCE_FEATURE` (config.py, activée) : le modèle reçoit le niveau habituel de la page (ROC AUC viral ≈ 0,71 ; ≈ 0,58 sans).

**Validation.** Temporelle et glissante, par page : 4 périodes de test successives (60-70 %, 70-80 %, 80-90 %, 90-100 % de l'historique de chaque page), apprentissage sur tout ce qui précède. Les scores sont donnés en moyenne ± écart-type, à côté d'une référence « post typique » (prédit toujours « comme d'habitude »). Le modèle final est ensuite entraîné sur toutes les données.

Analyse de pertinence des variables : `python -m src.feature_analysis` (10 figures dans `reports/figures/pertinence/`, tableau `reports/pertinence_variables.csv`).

L'entraînement reconstruit aussi le **lexique d'émotions** (`python -m src.emotion_lexicon` pour le construire seul et voir les mots appris).

## 3. Rapport CRISP-DM

```bash
jupyter lab notebooks/CRISP_DM_Sujet5_Engagement.ipynb
```

Relancez toutes les cellules après le scraping réel : le notebook détecte automatiquement les données réelles.

## Présentation (diapositives HTML)

```bash
python -m src.benchmark       # étude des données + comparaison de 17 modèles et 6 classifieurs -> reports/benchmark.json (~40 min)
python -m src.presentation    # -> reports/presentation.html
```

Ouvrez `reports/presentation.html` dans un navigateur : flèches pour naviguer, `F` pour le plein écran, `Ctrl+P` pour exporter en PDF. Les noms des auteurs se règlent en haut de `src/presentation.py`. Les chiffres et la plupart des titres sont recalculés à partir des données : relancez les deux commandes après un nouveau scraping, puis relisez les titres.

## 4. Application

```bash
streamlit run app/streamlit_app.py
```

L'application a quatre onglets :
- **Prédire** : probabilité de viralité, niveau d'engagement et nombre d'interactions pour un brouillon de publication.
- **Meilleur moment** : carte de chaleur sur 7 jours × 24 h et top 5 des créneaux.
- **Optimiser le texte** : impact estimé de variantes (question, emojis, hashtag, vidéo, sans lien…).
- **Performances** : métriques des modèles.

### Interface « Viralité en direct »

```bash
python -m app.live_server          # puis ouvrir http://127.0.0.1:8000
```

Page web locale (FastAPI) : on tape le texte de la publication (emojis, arabe, darija…), on choisit la date dans le calendrier (toujours visible) et on règle le curseur des interactions habituelles de sa page. Il n'y a pas d'heure à saisir : les 24 heures du jour sont prédites d'un coup, et un curseur sous la courbe horaire (placée sous le verdict) choisit l'heure, en partant de la meilleure. Le bouton ▾ au bout du curseur affiche la carte statique des 7 jours. À chaque frappe, l'interface prédit les réactions, commentaires et partages (et leur écart à l'habitude), la probabilité d'être viral, l'émotion du texte et les mots qui aident, ainsi qu'une **carte horaire** (courbe de la journée et carte des 7 jours, du bleu au rouge) des interactions estimées. Le modèle est rechargé automatiquement après un nouvel entraînement (`python -m src.train`).

## ⚠️ Données de démonstration

`data/raw/demo/demo_synthetic.csv` est **simulé**. Il sert à valider la chaîne de traitement, mais ses conclusions ne décrivent pas le comportement réel des internautes. Les résultats à présenter doivent venir des données scrapées.
#   p r o j e t _ m a c h i n e _ l e a r n i n g _ R T 4  
 