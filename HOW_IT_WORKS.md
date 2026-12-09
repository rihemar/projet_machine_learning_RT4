# How the model works

This document explains, step by step, how the project predicts the reactions, comments and shares of a Facebook post, and whether it will go viral: the data, the normalization, the emotions, the model, how it was evaluated, and its limits.

For installation and commands, see [README.md](README.md).

---

## 1. The idea in one paragraph

The model predicts a post's performance **regardless of which page publishes it**: it never knows the page's name, type or category. It sees the **text**, the **publication date** and **your page's usual interactions per post** (the slider in the interface). It predicts reactions, comments and shares **as a percentage of what the page usually gets**, and those percentages are turned into numbers for your page. The post is **viral** if it gets **at least 3 times** your usual interactions.

## 2. Data

The scraper ([scraper/social_scraper.py](scraper/social_scraper.py)) collects posts from public Facebook pages: news media, brands and public groups. For each post it records the text, the publication date and the number of reactions, comments and shares (and the media type, which the model doesn't use).

To cover Ramadan, the Aïds, school holidays and other Tunisian occasions, the scraper can go back to a given date:

```bash
python -m scraper.social_scraper scrape --sources nessma jawhara_fm --since 2025-01-01
```

It saves what it has collected every 100 scrolls, so a long session interrupted halfway loses nothing.

## 3. Cleaning

| Step | Why |
|---|---|
| Duplicate post IDs removed | The same post scraped twice |
| Posts less than 3 days old removed | Their counts were still growing |
| Ads re-posted by the same page removed (first copy kept) | Same text: copies in both training and test would inflate the scores |

## 4. Normalization: from raw numbers to "% of the page's usual"

The page is used **only here**, to normalize the targets ([src/features.py](src/features.py), `page_medians` and `make_targets`):

1. For each post, the page's **usual level** is computed for each measure (reactions, comments, shares, total interactions). It's the **median** over the page's 20 previous posts, counting only posts at least 2 days old.
2. Each number is divided by that usual level: `% = (1 + value) / (1 + usual) × 100`. 100% = as usual, 200% = twice as much, 50% = half.
3. The model learns the log of this ratio: 0 = as usual, +0.69 = twice as much.

After this step, the size of the page has disappeared. The processed data (`data/processed/dataset.csv`) contains only what describes the post (text, date and their derived features) and the normalized rates. There is no page name, type, category, follower count or raw count. Interactions per 1,000 followers are kept as an information column, but not used as a target: the follower counts in `config.py` don't reflect real engagement (Orange: 31M followers, ~980 interactions per post; Judy: 0.5M, ~3,000).

Why the median and not the average? A few exceptional posts, such as a giveaway with 65,000 comments, pull the average far up and distort every comparison.

## 5. Emotions

The emotion of a text (joy, love, sadness, anger, fear/worry, surprise, or neutral) is detected by [src/emotion_lexicon.py](src/emotion_lexicon.py), which **learns from the emojis** in the collected posts:

1. **Starter emojis** are linked to an emotion: 😢 → sadness, 😡 → anger, 😱 → fear, 😍 → love, 🎉 → joy… (🎁 is left out: it marks promotions, not emotion).
2. A post containing those emojis gets the matching emotions.
3. For each word, the script measures whether it appears **significantly more often** in the posts of an emotion (log-odds ratio with an informative Dirichlet prior, z ≥ 2).
4. A word is kept only if it appears with that emotion's emojis on **at least 3 different pages**. Otherwise it reflects one page's style (a brand name), not an emotion.
5. The learned words, plus starter words written by hand in French, Arabic and darija, detect emotions **even in posts without emojis**.

Run `python -m src.emotion_lexicon` to see the learned words, and open `data/processed/post_emotions.csv` to check each post. Training rebuilds the lexicon automatically.

Current limit: brand and news pages rarely use sad, angry or fearful emojis, so for those emotions the lexicon relies mainly on the hand-written starter words.

## 6. What the model looks at

The post itself, known **before** publication, plus the page's usual level:

| Group | Inputs |
|---|---|
| Calendar | hour, weekday, month, weekend, time slot (lunch break, end of the working day, Ramadan night…), Ramadan, Aïds, sales periods, back to school, summer, **school holidays** (autumn, winter, spring), **baccalaureate exams and results**, **national days**, **Mouled and Islamic New Year**, Valentine's Day, end-of-year holidays |
| Text statistics | length, lines, emojis, hashtags, mentions, question mark, exclamation mark, link, capital letters, share of Arabic, darija in Latin letters |
| Keywords | giveaway, promo, urgent, Ramadan, sport, Aïd (French, Arabic and darija) |
| Emotions | score for each of the 6 emotions, and the dominant emotion |
| Usual level | log of the page's usual interactions per post (the slider) — a number, not the page's identity (`USE_AUDIENCE_FEATURE = True`) |
| The text itself | 1,500 words and word pairs (filler words such as على, في, de, la excluded), plus 3,000 groups of 2 to 5 letters |

The school holiday and exam windows are **approximate**. Check the Ministry of Education's calendar and adjust them in [src/calendar_tn.py](src/calendar_tn.py). Religious dates are within ±1 day.

**Why no media type?** The assignment asks to optimize the text (length, tone, keywords) and the publication time, so only the text and the date are used. Adding the media type would raise the viral ROC AUC by about 0.01.

**Why filler words are excluded.** Words like على, في, de or la carry no meaning on their own. In the model, their weights only reflected which kinds of posts happened to contain them: على appeared mostly in longer giveaway posts, so its weight changed sign from one version of the model to the next. Excluding them gives the same accuracy (slightly better F1).

**Can a filler phrase cancel a strong message?** The model adds up word contributions, and longer texts spread the weight over more words, so adding a long unrelated phrase does lower the estimate a little. We tested the opposite design, where each word only counts as present or absent and extra text never dilutes the strong words. It predicted clearly worse (ROC AUC 0.69 instead of 0.72, R² 0.04 instead of 0.13, measured on the version that still used the media type). In the real posts, burying a strong message in a long text does reduce engagement.

## 7. The model

It predicts three numbers: reactions, comments and shares, each as a % of the page's usual. Three candidates are compared, and the best on the evaluation is kept:

- **Ridge** (linear regression): one weight per input, including every word. This part also produces the list of "words that help" in the interface.
- **Gradient Boosting** (decision trees, one per target): captures combinations of inputs. The text is compressed into 64 summary dimensions so the trees don't memorize rare words.
- **Ensemble**: the average of the two.

Code: [src/modeling.py](src/modeling.py) and [src/train.py](src/train.py).

## 8. From the model to what you see

| Output | How it is computed |
|---|---|
| Reactions, comments, shares | Your usual interactions (slider) × the typical split (96% reactions, 3% comments, 1% shares in the data) × the predicted %. |
| "+23% vs usual" under each number | The predicted % for that measure |
| Probability of going viral | Chance of reaching 3× your usual interactions. It comes from how far real results ended up from the predictions in past periods. |
| Verdict **Viral** / Pas viral | Viral if that probability is above the threshold that flags about as many posts as are actually viral (18%) |
| Emotion | Dominant emotion of the text, and the others detected |
| Words that help | Words of the text whose weight in the Ridge part is positive, excluding filler words (de, la, و, في, w, fi…) |

**Time-of-day curve.** Under the verdict, a curve shows the estimated interactions for every hour of the chosen day (its fill goes from blue for low to red for high). There is no hour field: the model scores all 24 hours at once, and the slider under the curve (or a click or drag on the curve) picks the hour. It starts on the best hour, and the verdict and numbers follow it instantly. The ▾ button at the end of the slider opens a static color map of the same text for every hour of the 7 days from the chosen date. Hours when almost no page publishes (fewer than 30 posts in the data: 23h to 7h) are greyed out: predictions there are unreliable.

## 9. How it was evaluated

The model is trained on the past and tested on the future, over **4 successive periods** of each page's history (60–70%, 70–80%, 80–90% and 90–100% of its posts). The page is used only to split the data, so that each page is tested on its own future.

Results on the current data (3,545 posts, 15 pages; mean ± spread over the 4 periods):

| | Viral ROC AUC | R² comments (%) | R² interactions (%) |
|---|---|---|---|
| Chance / "always as usual" | 0.50–0.55 | ≈ 0 | ≈ 0 |
| Text + date only | 0.58 ± 0.06 | 0.11 | ≈ 0 |
| **Text + date + the page's usual level (current model)** | **0.71 ± 0.03** | **0.14** | **0.12** |

What this means, honestly:

- **The content alone says little about how a post will do compared to its page.** Virality is detected somewhat better than chance; comments and shares are predicted slightly; total interactions are not predicted better than "as usual".
- **The page's usual level adds real information** even without knowing which page it is: small pages have more erratic results and go viral more often. This is why the current model uses it (`USE_AUDIENCE_FEATURE = True` in [config.py](config.py)); set it to `False` and retrain for a model that sees only the post.
- **The numbers are orders of magnitude** (typical error about 70%), proportional to the usual interactions you set.

## 10. Several languages

The model doesn't translate anything: it learns which words and letter groups appeared in successful posts.

- **Arabic, French, darija in Arabic letters, darija in Latin letters (3aychin, ya3tik) and mixed text all work.**
- **Arabic spelling variants are unified** (أ/إ/آ → ا, ة → ه, ى → ي, short vowels removed), and stylized letters like 𝙁𝙧𝙞𝙙𝙖𝙮 become normal letters.
- **Letter groups** handle mixed languages, Arabic prefixes stuck to words (والعرض) and spelling mistakes.
- **Words never seen in the data don't count.** The model doesn't know that "gratuit" and "مجاني" mean the same thing, unless both are in a keyword list.

## 11. Limits

- **Period coverage.** Most pages currently cover less than a year, so few posts fall during Ramadan, the Aïds or school holidays. Scraping with `--since` is what will make these features useful.
- **Data size.** About 3,500 posts from 15 pages. The content's effect is small; more pages and more posts are needed to measure it reliably.
- **What the data doesn't show.** Paid sponsorship, breaking news and shares by influencers change reach a lot and aren't visible before publication.
- **Images and videos** are not analyzed, only their type.
- **Emotions.** Sadness, anger and fear are rare in brand and news posts. Collecting comments would improve the lexicon.

## 12. After adding pages or scraping again

1. Add the pages to `SOURCES` in [config.py](config.py).
2. Scrape: `python -m scraper.social_scraper scrape --sources <pages> --since 2025-01-01`
3. Retrain: `python -m src.train`. This also rebuilds the emotion lexicon. The live interface reloads the new model automatically.
