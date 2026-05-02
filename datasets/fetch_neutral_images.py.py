# fetch_neutral_images.py  v3
# Uzywamy podkategorii Wikimedia ktore NA PEWNO maja pliki bezposrednio
# + fallback na losowe ID z Wikipedia Featured Pictures

import os, time, requests
from pathlib import Path
from PIL import Image
from io import BytesIO

IMG_DIR  = "./images_neutral"
TARGET   = 2200
IMG_SIZE = (512, 512)
HEADERS  = {"User-Agent": "MultimodalDPC-Research/2.0 (academic; l.apiecionek@ukw.edu.pl)"}

os.makedirs(IMG_DIR, exist_ok=True)

# ── Kategorie z BEZPOSREDNIMI plikami (nie tylko podkategoriami) ──
# Znalezione przez przeszukanie Commons rcategorymembers z gcmtype=file
CATEGORIES = [
    # Przyroda
    "Sunsets",
    "Sunrises",
    "Rainbows",
    "Waterfalls",
    "Lakes",
    "Rivers",
    "Mountains",
    "Forests_in_autumn",
    "Snow_landscapes",
    "Desert_landscapes",
    "Beach_photographs",
    "Clouds",
    "Fog",
    "Rain",
    # Architektura / miasta
    "Bridges",
    "Churches",
    "Cathedrals",
    "Castles",
    "Museums",
    "Skyscrapers",
    "Streets_of_Paris",
    "Streets_of_London",
    "Streets_of_Berlin",
    "Streets_of_Warsaw",
    "Streets_of_New_York_City",
    "Airports",
    "Train_stations",
    # Ludzie / praca
    "Scientists",
    "Students",
    "Farmers",
    "Chefs",
    "Athletes",
    "Musicians",
    "Doctors",
    "Teachers",
    # Technologia / wnętrza
    "Computers",
    "Laptops",
    "Laboratories",
    "Libraries",
    "Classrooms",
    "Conference_rooms",
    "Offices",
    # Natura / zwierzęta
    "Dogs",
    "Cats",
    "Birds",
    "Horses",
    "Trees",
    "Flowers",
    "Gardens",
    "Parks",
    # Jedzenie / życie codzienne
    "Food_photography",
    "Markets",
    "Shops",
    "Restaurants",
    "Cafes",
    "Sports",
    "Cycling",
    "Running",
    "Swimming",
]


def download_image(url, fpath):
    try:
        r = requests.get(url, timeout=20, headers=HEADERS, allow_redirects=True)
        if r.status_code != 200 or len(r.content) < 5000:
            return False
        img = Image.open(BytesIO(r.content)).convert("RGB")
        img = img.resize(IMG_SIZE, Image.LANCZOS)
        img.save(fpath, "JPEG", quality=85)
        return True
    except Exception:
        return False


def fetch_category(cat, start_idx, target):
    """Pobierz pliki bezposrednio z kategorii Wikimedia."""
    idx = start_idx
    gcmcontinue = ""

    for _ in range(30):  # max 30 stron po 50 = 1500 plikow z jednej kategorii
        if idx >= target:
            break
        url = (
            "https://commons.wikimedia.org/w/api.php"
            "?action=query&generator=categorymembers"
            f"&gcmtitle=Category:{cat}&gcmtype=file&gcmlimit=50"
            "&prop=imageinfo&iiprop=url|mime&iiurlwidth=512&format=json"
        )
        if gcmcontinue:
            url += f"&gcmcontinue={gcmcontinue}"

        try:
            r = requests.get(url, timeout=15, headers=HEADERS)
            if r.status_code != 200:
                break
            data = r.json()
        except Exception:
            break

        pages = data.get("query", {}).get("pages", {})
        got = 0
        for page in pages.values():
            if idx >= target:
                break
            info = page.get("imageinfo", [{}])[0]
            if info.get("mime", "") not in ("image/jpeg", "image/png"):
                continue
            img_url = info.get("thumburl") or info.get("url", "")
            if not img_url:
                continue
            fpath = os.path.join(IMG_DIR, f"neu_{idx:04d}.jpg")
            if os.path.exists(fpath):
                idx += 1
                got += 1
                continue
            if download_image(img_url, fpath):
                idx += 1
                got += 1
            time.sleep(0.1)

        gcmcontinue = data.get("continue", {}).get("gcmcontinue", "")
        if not gcmcontinue or got == 0:
            break
        time.sleep(0.3)

    return idx


# ── Wikipedia Featured Pictures — duze kolekcje wysokiej jakosci ──
def fetch_featured_pictures(start_idx, target):
    """
    Kategoria 'Featured_pictures_on_Wikimedia_Commons' ma ~20k plikow.
    Uzywamy jej jako glownego zrodla.
    """
    print("\n[Featured Pictures] Duza kolekcja...")
    idx = start_idx
    gcmcontinue = ""

    for page_num in range(100):  # max 100 stron = 5000 plikow
        if idx >= target:
            break
        url = (
            "https://commons.wikimedia.org/w/api.php"
            "?action=query&generator=categorymembers"
            "&gcmtitle=Category:Featured_pictures_on_Wikimedia_Commons"
            "&gcmtype=file&gcmlimit=50"
            "&prop=imageinfo&iiprop=url|mime&iiurlwidth=512&format=json"
        )
        if gcmcontinue:
            url += f"&gcmcontinue={gcmcontinue}"
        try:
            r = requests.get(url, timeout=15, headers=HEADERS)
            if r.status_code != 200:
                break
            data = r.json()
        except Exception as e:
            print(f"  Blad: {e}")
            break

        pages = data.get("query", {}).get("pages", {})
        got = 0
        for page in pages.values():
            if idx >= target:
                break
            info = page.get("imageinfo", [{}])[0]
            if info.get("mime", "") not in ("image/jpeg", "image/png"):
                continue
            img_url = info.get("thumburl") or info.get("url", "")
            if not img_url:
                continue
            fpath = os.path.join(IMG_DIR, f"neu_{idx:04d}.jpg")
            if os.path.exists(fpath):
                idx += 1
                got += 1
                continue
            if download_image(img_url, fpath):
                idx += 1
                got += 1
                if idx % 100 == 0:
                    print(f"  {idx}/{target}...")
            time.sleep(0.1)

        gcmcontinue = data.get("continue", {}).get("gcmcontinue", "")
        if not gcmcontinue:
            print("  Koniec paginacji Featured Pictures")
            break
        time.sleep(0.3)

    return idx


# ── MAIN ─────────────────────────────────────────────────────
if __name__ == "__main__":
    idx = len(list(Path(IMG_DIR).glob("*.jpg")))
    print(f"Start: {idx} obrazow, cel: {TARGET}")

    # Krok 1: Featured Pictures — najlepsze zrodlo (duza kolekcja)
    if idx < TARGET:
        idx = fetch_featured_pictures(idx, TARGET)
        print(f"Po Featured Pictures: {idx}")

    # Krok 2: Konkretne kategorie tematyczne
    if idx < TARGET:
        for cat in CATEGORIES:
            if idx >= TARGET:
                break
            prev = idx
            idx = fetch_category(cat, idx, TARGET)
            if idx > prev:
                print(f"  [{cat}] +{idx-prev} → {idx}")
            time.sleep(0.5)

    final = len(list(Path(IMG_DIR).glob("*.jpg")))
    print(f"\nGotowe: {final} obrazow w {IMG_DIR}")
    if final >= TARGET:
        print("OK — nastepny krok: python build_multimodal_dataset.py")
    else:
        print(f"Uwaga: {final}/{TARGET} — mozna kontynuowac, wystarczy ~500")