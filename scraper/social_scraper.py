"""Scraper Facebook (pages médias, pages de marques, groupes publics) et Instagram.

Principe
--------
Facebook n'affiche quasiment rien sans connexion. On utilise donc Playwright avec
un profil navigateur persistant : vous vous connectez UNE fois à la main avec
votre propre compte (commande ``login``), puis le scraper réutilise la session.

Plutôt que de parser le HTML (qui change chaque semaine et dont les classes CSS sont
obfusquées), on intercepte les réponses JSON GraphQL que le site charge lui-même
pendant le défilement (``/api/graphql/``), plus les blocs JSON embarqués dans le
HTML initial. Pour chaque publication on récupère : texte, date de création,
nombre de réactions, commentaires, partages et type de média.

Utilisation
-----------
    playwright install chromium                     # une seule fois
    python -m scraper.social_scraper login          # connexion manuelle, session sauvegardée
    python -m scraper.social_scraper scrape --sources mosaique_fm shems_fm --max-posts 400
    python -m scraper.social_scraper scrape --all --max-posts 300          # ignore les sources déjà scrapées
    python -m scraper.social_scraper scrape --all --force                  # rescrape tout
    python -m scraper.social_scraper scrape --all --force --since 2025-01-01   # remonte jusqu'à une date

``--since`` : le scraper défile jusqu'à atteindre des posts plus anciens que cette date (au lieu de
s'arrêter après N posts). Utile pour couvrir le Ramadan, les Aïds, les vacances scolaires... Comptez
une à plusieurs heures par page pour plus d'un an d'historique ; les posts sont sauvegardés au fur et
à mesure (tous les 100 défilements) pour ne rien perdre en cas d'interruption.

Mode incrémental (automatique avec ``--since`` quand un CSV existe déjà) :
- si le CSV remonte déjà jusqu'à la date demandée, le scraper ne lit que les nouveaux posts et ceux
  qui avaient moins de 7 jours au dernier passage (compteurs pas encore stabilisés), puis s'arrête ;
- si la date demandée est plus ancienne que le CSV, il traverse la zone déjà connue en défilement
  accéléré (Facebook ne permet pas de sauter directement à une date) puis reprend le rythme normal.
``--full`` désactive ce mode (relit tout, rafraîchit tous les compteurs). ``--no-media`` bloque
images et vidéos pour alléger la page.

Bonnes pratiques : scrapez lentement (pauses aléatoires intégrées), uniquement des
contenus publics, à des fins pédagogiques, et ne republiez pas de données personnelles.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_RAW, FB_SESSION_DIR, RAW_COLUMNS, SOURCES  # noqa: E402

TUNIS_TZ = timezone(timedelta(hours=1))   # Tunisie : UTC+1 toute l'année (pas d'heure d'été)


# ---------------------------------------------------------------------------
# Outils de parcours JSON
# ---------------------------------------------------------------------------
def iter_json_payloads(text: str):
    """Une réponse GraphQL Facebook peut contenir plusieurs objets JSON (un par ligne)."""
    text = text.strip()
    if text.startswith("for (;;);"):
        text = text[len("for (;;);"):]
    for line in text.splitlines():
        line = line.strip()
        if not line or line[0] not in "{[":
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def walk(obj):
    """Parcourt récursivement tous les dictionnaires d'une structure JSON."""
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            yield cur
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)


def find_first(obj, predicate):
    for d in walk(obj):
        try:
            res = predicate(d)
        except Exception:
            res = None
        if res is not None:
            return res
    return None


# ---------------------------------------------------------------------------
# Extraction des publications Facebook
# ---------------------------------------------------------------------------
def _fb_count(d: dict, key: str):
    v = d.get(key)
    if isinstance(v, dict):
        return v.get("count", v.get("total_count"))
    return None


def parse_fb_story(story: dict) -> dict | None:
    post_id = story.get("post_id") or story.get("id")
    creation = find_first(story, lambda d: d.get("creation_time") if isinstance(d.get("creation_time"), int) else None)
    if not post_id or not creation:
        return None

    text = find_first(story, lambda d: d["message"].get("text") if isinstance(d.get("message"), dict) else None) or ""
    reactions = find_first(story, lambda d: _fb_count(d, "reaction_count")
                           if isinstance(d.get("reaction_count"), dict) else None)
    if reactions is None:
        reactions = find_first(story, lambda d: d.get("i18n_reaction_count") and int(re.sub(r"\D", "", str(d["i18n_reaction_count"])) or 0))
    shares = find_first(story, lambda d: _fb_count(d, "share_count") if isinstance(d.get("share_count"), dict) else None)
    comments = find_first(story, lambda d: d["comments"].get("total_count")
                          if isinstance(d.get("comments"), dict) and "total_count" in d["comments"] else None)
    if comments is None:
        comments = find_first(story, lambda d: _fb_count(d, "comment_count") if isinstance(d.get("comment_count"), dict) else None)

    media_type = "text"
    typenames = {d.get("__typename") for d in walk(story.get("attachments", story))}
    if typenames & {"Video", "GenericAttachmentVideo"} or find_first(story, lambda d: True if d.get("is_reel") or d.get("playable_url") else None):
        media_type = "video"
    elif "Photo" in typenames:
        media_type = "photo"
    elif find_first(story.get("attachments", {}), lambda d: True if d.get("external_url") else None):
        media_type = "link"

    url = find_first(story, lambda d: d.get("url") if isinstance(d.get("url"), str) and ("/posts/" in d["url"] or "/permalink/" in d["url"] or "story_fbid" in d["url"]) else None)

    return {
        "post_id": str(post_id),
        "published_at": datetime.fromtimestamp(creation, TUNIS_TZ).replace(tzinfo=None).isoformat(),
        "text": text,
        "media_type": media_type,
        "reactions": int(reactions or 0),
        "comments": int(comments or 0),
        "shares": int(shares or 0),
        "url": url or "",
    }


def extract_fb_posts(payload) -> list[dict]:
    posts = []
    for d in walk(payload):
        if d.get("__typename") == "Story" and d.get("post_id"):
            p = parse_fb_story(d)
            if p:
                posts.append(p)
    return posts


# ---------------------------------------------------------------------------
# Extraction des publications Instagram
# ---------------------------------------------------------------------------
def extract_ig_posts(payload) -> list[dict]:
    posts = []
    for d in walk(payload):
        if "taken_at" in d and ("like_count" in d or "comment_count" in d) and d.get("code"):
            caption = d.get("caption") or {}
            media = {1: "photo", 2: "video", 8: "carousel"}.get(d.get("media_type"), "photo")
            posts.append({
                "post_id": str(d.get("pk") or d.get("id")),
                "published_at": datetime.fromtimestamp(d["taken_at"], TUNIS_TZ).replace(tzinfo=None).isoformat(),
                "text": caption.get("text", "") if isinstance(caption, dict) else "",
                "media_type": media,
                "reactions": int(d.get("like_count") or 0),
                "comments": int(d.get("comment_count") or 0),
                "shares": int(d.get("reshare_count") or 0),
                "url": f"https://www.instagram.com/p/{d['code']}/",
            })
    return posts


# ---------------------------------------------------------------------------
# Navigation Playwright
# ---------------------------------------------------------------------------
CHROME_CANDIDATES = [
    os.environ.get("CHROME_PATH", ""),
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which("google-chrome") or "", shutil.which("chrome") or "",
]


def _find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c and Path(c).exists():
            return c
    raise SystemExit("Google Chrome introuvable : installez-le ou définissez CHROME_PATH.")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def _browser(headless: bool = False):
    """Lance le VRAI Chrome comme un programme normal, puis Playwright s'y attache (CDP).

    Quand Playwright lance lui-même le navigateur, il ajoute des flags d'automatisation
    (--enable-automation, --remote-debugging-pipe, profil de test...) que Facebook
    détecte. Ici Chrome démarre exactement comme si vous l'ouvriez à la main : aucun
    de ces marqueurs, mêmes empreintes qu'un navigateur ordinaire.

    ``headless`` : le vrai mode headless est trivialement détecté (UA « HeadlessChrome »).
    On place donc simplement la fenêtre hors de l'écran.
    """
    from playwright.sync_api import sync_playwright

    FB_SESSION_DIR.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    cmd = [
        _find_chrome(), f"--remote-debugging-port={port}",
        f"--user-data-dir={FB_SESSION_DIR}", "--no-first-run",
        "--no-default-browser-check", "--lang=fr-FR", "--window-size=1280,900",
    ]
    if headless:
        cmd.append("--window-position=-32000,-32000")
    proc = subprocess.Popen(cmd + ["about:blank"])
    try:
        endpoint = f"http://127.0.0.1:{port}"
        for _ in range(60):
            try:
                urllib.request.urlopen(endpoint + "/json/version", timeout=1)
                break
            except OSError:
                if proc.poll() is not None:
                    raise SystemExit(
                        "Chrome s'est fermé aussitôt : une fenêtre utilisant déjà "
                        f"{FB_SESSION_DIR} est sans doute ouverte. Fermez-la et relancez.")
                time.sleep(0.5)
        else:
            raise SystemExit("Impossible de se connecter à Chrome (port de débogage).")

        with sync_playwright() as p:
            browser = p.chromium.connect_over_cdp(endpoint)
            ctx = browser.contexts[0]
            try:
                yield ctx
            finally:
                # Fermeture propre pour que Chrome écrive bien les cookies sur disque.
                try:
                    browser.new_browser_cdp_session().send("Browser.close")
                except Exception:
                    pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass  # Chrome lent à se fermer : on le termine ci-dessous.
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def _fb_logged_in(ctx) -> bool:
    return any(c["name"] == "c_user" for c in ctx.cookies("https://www.facebook.com"))


def login(timeout_min: int = 10):
    with _browser(headless=False) as ctx:
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto("https://www.facebook.com/login")
        print(">> Connectez-vous à Facebook dans la fenêtre Chrome (2FA comprise).")
        print(">> Cochez « Faire confiance à cet appareil » si Facebook le propose.")
        deadline = time.time() + timeout_min * 60
        while time.time() < deadline:
            if _fb_logged_in(ctx) and "checkpoint" not in page.url and "two_step" not in page.url:
                print(">> Connexion détectée.")
                break
            page.wait_for_timeout(1000)
        else:
            print(">> Délai dépassé sans connexion détectée.")
        page.wait_for_timeout(3000)
    print(f"Session sauvegardée dans {FB_SESSION_DIR}")


def _to_frame(collected: dict, name: str, max_posts: int, since: datetime | None) -> pd.DataFrame:
    meta = SOURCES[name]
    df = pd.DataFrame(list(collected.values()))
    if df.empty:
        return df
    if since is not None:
        df = df[pd.to_datetime(df["published_at"]) >= since]
    df = df.head(max_posts).copy()
    df["source"] = name
    df["source_type"] = meta["type"]
    df["category"] = meta["category"]
    df["followers"] = meta["followers"]
    df["scraped_at"] = datetime.now().isoformat(timespec="seconds")
    return df[RAW_COLUMNS]


def _reached(collected: dict, since: datetime | None, last_n: int = 15) -> bool:
    """Vrai quand les derniers posts découverts sont plus anciens que ``since``.
    On regarde la médiane des 15 derniers (un post épinglé ancien ne déclenche pas l'arrêt)."""
    if since is None or len(collected) < last_n:
        return False
    recent = pd.to_datetime([p["published_at"] for p in list(collected.values())[-last_n:]])
    return recent.sort_values()[last_n // 2] < since


MATURE_DAYS = 7     # au-delà, les compteurs d'un post ne bougent presque plus : inutile de le relire
KNOWN_STREAK = 20   # nb de posts consécutifs déjà connus pour considérer qu'on est en zone déjà scrapée


def load_known(name: str) -> tuple[dict[str, bool], datetime | None]:
    """Lit data/raw/<name>.csv -> ({post_id: compteurs stabilisés ?}, date jusqu'où le CSV remonte).

    Un post est « stabilisé » s'il avait au moins MATURE_DAYS jours lors de son dernier scraping.
    La date de couverture est le 5e post le plus ancien (et non le plus ancien, qui peut être un
    vieux post épinglé isolé)."""
    out = DATA_RAW / f"{name}.csv"
    try:
        df = pd.read_csv(out, dtype={"post_id": str}, usecols=["post_id", "published_at", "scraped_at"])
    except Exception:
        return {}, None
    pub = pd.to_datetime(df["published_at"], errors="coerce")
    scr = pd.to_datetime(df["scraped_at"], errors="coerce")
    mature = ((scr - pub) >= pd.Timedelta(days=MATURE_DAYS)).tolist()
    known = dict(zip(df["post_id"], mature))
    dates = pub.dropna().sort_values()
    covered = dates.iloc[4].to_pydatetime() if len(dates) >= KNOWN_STREAK else None
    return known, covered


def scrape_source(ctx, name: str, max_posts: int, max_scrolls: int, since: datetime | None = None,
                  known: dict[str, bool] | None = None, covered: datetime | None = None,
                  block_media: bool = False) -> pd.DataFrame:
    """``known`` / ``covered`` (voir load_known) activent le mode incrémental avec ``since`` :
    - le CSV remonte déjà jusqu'à ``since`` -> on s'arrête dès qu'on retombe sur des posts connus
      aux compteurs stabilisés (seuls les nouveaux posts et les posts récents sont relus) ;
    - sinon il faut redescendre plus bas que le CSV : Facebook ne permet pas de sauter à une
      date, mais on traverse la zone déjà connue en défilement accéléré."""
    meta = SOURCES[name]
    is_ig = meta["type"] == "instagram"
    extractor = extract_ig_posts if is_ig else extract_fb_posts
    collected: dict[str, dict] = {}
    known = known or {}
    can_stop_on_known = since is not None and covered is not None and covered <= since

    def on_response(resp):
        u = resp.url
        if not ("/graphql" in u or "/api/v1/" in u):
            return
        try:
            body = resp.text()
        except Exception:
            return
        for payload in iter_json_payloads(body):
            for post in extractor(payload):
                collected.setdefault(post["post_id"], post)

    page = ctx.new_page()
    page.on("response", on_response)
    if block_media:   # images/vidéos inutiles : on ne lit que le JSON -> page plus légère et plus rapide
        page.route("**/*", lambda route: route.abort()
                   if route.request.resource_type in ("image", "media") else route.continue_())
    page.goto(meta["url"], wait_until="domcontentloaded")
    page.wait_for_timeout(random.uniform(4000, 7000))

    # Publications pré-chargées dans le HTML initial
    for script in page.locator('script[type="application/json"]').all():
        try:
            for post in extractor(json.loads(script.inner_text())):
                collected.setdefault(post["post_id"], post)
        except Exception:
            pass

    stagnant, last, was_fast = 0, 0, False
    for i in range(max_scrolls):
        if len(collected) >= max_posts:
            break
        if _reached(collected, since):
            print(f"   [{name}] date {since:%Y-%m-%d} atteinte, arrêt.")
            break
        tail = list(collected)[-KNOWN_STREAK:]
        in_known = bool(known) and len(tail) == KNOWN_STREAK and all(k in known for k in tail)
        if can_stop_on_known and in_known and all(known[k] for k in tail):
            print(f"   [{name}] zone déjà scrapée atteinte ({len(collected)} posts lus), arrêt.")
            break
        fast = in_known and since is not None and not can_stop_on_known
        if fast and not was_fast:
            print(f"   [{name}] zone déjà scrapée : défilement accéléré.")
        elif was_fast and not fast:
            print(f"   [{name}] fin de la zone déjà scrapée : défilement normal.")
        was_fast = fast
        # Défilement « humain » : plusieurs petits coups de molette, pauses variables
        # (page.wait_for_timeout laisse Playwright traiter les réponses GraphQL,
        # contrairement à time.sleep qui bloque la boucle d'événements).
        page.mouse.move(random.randint(300, 900), random.randint(200, 700))
        if fast:   # posts déjà en base : on ne fait que traverser
            for _ in range(random.randint(5, 8)):
                page.mouse.wheel(0, random.randint(600, 1000))
                page.wait_for_timeout(random.uniform(80, 200))
            page.wait_for_timeout(random.uniform(700, 1400))
        else:
            for _ in range(random.randint(3, 6)):
                page.mouse.wheel(0, random.randint(300, 800))
                page.wait_for_timeout(random.uniform(150, 450))
            page.wait_for_timeout(random.uniform(1800, 4000))
            if random.random() < 0.1:  # de temps en temps, une vraie pause de lecture
                page.wait_for_timeout(random.uniform(6000, 12000))
        if len(collected) == last:
            stagnant += 1
            if stagnant >= (30 if fast else 15 if since else 8):
                print(f"   [{name}] plus de nouveaux posts, arrêt.")
                break
        else:
            stagnant, last = 0, len(collected)
        if i % 10 == 0:
            oldest = min((p["published_at"] for p in collected.values()), default="-")[:10]
            print(f"   [{name}] scroll {i:>4} - {len(collected)} posts (plus ancien : {oldest})")
        if since and i and i % 100 == 0:          # sauvegarde intermédiaire pour les longues sessions
            part = _to_frame(collected, name, max_posts, since)
            if not part.empty:
                save_incremental(part, name)
    page.close()
    return _to_frame(collected, name, max_posts, since)


def already_scraped(name: str) -> bool:
    """Vrai si data/raw/<name>.csv existe et contient au moins une publication."""
    out = DATA_RAW / f"{name}.csv"
    if not out.exists():
        return False
    try:
        return len(pd.read_csv(out, usecols=["post_id"])) > 0
    except Exception:
        return False


def save_incremental(df: pd.DataFrame, name: str) -> Path:
    """Fusionne avec les données déjà scrapées ; garde les compteurs les plus récents."""
    out = DATA_RAW / f"{name}.csv"
    if out.exists():
        df = pd.concat([pd.read_csv(out, dtype={"post_id": str}), df])
        df = df.sort_values("scraped_at").drop_duplicates("post_id", keep="last")
    df.to_csv(out, index=False, encoding="utf-8")
    return out


def scrape(sources: list[str], max_posts: int, max_scrolls: int, headless: bool, since: datetime | None = None,
           full: bool = False, block_media: bool = False):
    with _browser(headless=headless) as ctx:
        for name in sources:
            if "REPLACE_" in SOURCES[name]["url"]:
                print(f"-- {name} ignoré : renseignez l'URL réelle dans config.py")
                continue
            print(f"== Scraping {name} ({SOURCES[name]['url']})")
            known, covered = ({}, None) if full or since is None else load_known(name)
            if known:
                print(f"   {len(known)} posts déjà en base"
                      + (f", remontant au {covered:%Y-%m-%d}" if covered else "") + " (--full pour tout relire)")
            try:
                df = scrape_source(ctx, name, max_posts, max_scrolls, since, known, covered, block_media)
            except Exception as e:
                print(f"   ERREUR {name}: {e}")
                continue
            if df.empty:
                if known:
                    print("   Rien de nouveau.")
                else:
                    print("   Aucun post récupéré (session expirée ? lancez `login`).")
                continue
            path = save_incremental(df, name)
            print(f"   {len(df)} posts -> {path}")
            time.sleep(random.uniform(5, 10))
        ctx.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("login", help="Ouvre un navigateur pour se connecter et sauvegarder la session")
    s = sub.add_parser("scrape", help="Scrape les sources configurées dans config.py")
    s.add_argument("--sources", nargs="+", choices=list(SOURCES), help="Sources à scraper")
    s.add_argument("--all", action="store_true", help="Toutes les sources pas encore scrapées")
    s.add_argument("--force", action="store_true", help="Avec --all : rescrape aussi les sources déjà présentes")
    s.add_argument("--max-posts", type=int, default=None, help="Défaut : 300 (ou 20000 avec --since)")
    s.add_argument("--max-scrolls", type=int, default=None, help="Défaut : 150 (ou 4000 avec --since)")
    s.add_argument("--since", type=lambda v: datetime.strptime(v, "%Y-%m-%d"), default=None,
                   help="Défile jusqu'à cette date (AAAA-MM-JJ), ex. 2025-01-01 pour couvrir Ramadan 2025 et 2026")
    s.add_argument("--full", action="store_true",
                   help="Avec --since : relit tout, même les posts déjà en base (rafraîchit tous les compteurs)")
    s.add_argument("--no-media", action="store_true",
                   help="Ne charge ni images ni vidéos (plus rapide, moins de mémoire sur les longues sessions)")
    s.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    if args.cmd == "login":
        login()
    else:
        if args.all:
            sources = list(SOURCES)
            if not args.force:
                done = [n for n in sources if already_scraped(n)]
                sources = [n for n in sources if n not in done]
                if done:
                    print(f"-- Déjà scrapées, ignorées (--force pour rescraper) : {', '.join(done)}")
        else:
            sources = args.sources or []
            if not sources:
                ap.error("précisez --sources ... ou --all")
        if not sources:
            print("Rien à scraper : toutes les sources ont déjà un CSV dans data/raw.")
            return
        max_posts = args.max_posts or (20000 if args.since else 300)
        max_scrolls = args.max_scrolls or (4000 if args.since else 150)
        scrape(sources, max_posts, max_scrolls, args.headless, args.since, args.full, args.no_media)


if __name__ == "__main__":
    main()
