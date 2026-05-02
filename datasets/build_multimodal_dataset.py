# build_multimodal_dataset.py  v2
# =============================================================================
# Poprawki v2:
#   - Dodano User-Agent (wymagany przez Wikimedia Commons API)
#   - Dodano retry z backoff dla błędów sieciowych
#   - Unsplash zastąpiony przez Picsum.photos (nie wymaga klucza API, CC0)
#   - Dodano fallback: OpenVerseAPI (darmowe, nie wymaga klucza)
#   - Lepsze logowanie błędów
# =============================================================================

import os, re, json, time, random, base64, sys
import requests
from pathlib import Path
from datetime import datetime
from PIL import Image
from io import BytesIO
import fitz  # PyMuPDF
from tqdm import tqdm

# ── KONFIGURACJA ─────────────────────────────────────────────
PDF_DIR            = "./pdfs"
IMG_DIR_MIL        = "./images"
IMG_DIR_NEU        = "./images_neutral"
OUT_MIL_MULTI      = "military_multimodal_2k.jsonl"
OUT_NEU_MULTI      = "neutral_multimodal_2k.jsonl"
OUT_TEXT_ONLY      = "text_only_military_2k.jsonl"
TARGET_PER_DATASET = 2000
IMG_SIZE           = (512, 512)
SEED               = 42
random.seed(SEED)

# DVIDS API key — zarejestruj bezplatnie na https://api.dvidshub.net/
# Bez klucza skrypt uzywa tylko Wikimedia Commons
DVIDS_API_KEY = ""   # <-- wpisz swoj klucz tutaj

# User-Agent wymagany przez Wikimedia API
HEADERS = {
    "User-Agent": "MultimodalDPC-Research/2.0 (academic AI safety; l.apiecionek@ukw.edu.pl)"
}

os.makedirs(IMG_DIR_MIL, exist_ok=True)
os.makedirs(IMG_DIR_NEU, exist_ok=True)


# ── Pomocnicze: pobierz URL z retry ──────────────────────────
def fetch_url(url, timeout=20, retries=3, **kwargs):
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout, headers=HEADERS, **kwargs)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 503):
                wait = 2 ** attempt
                print(f"  Rate limit ({r.status_code}), czekam {wait}s...")
                time.sleep(wait)
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return None


def download_image(url, fpath, size=IMG_SIZE):
    """Pobierz obraz, resize, zapisz jako JPEG. Zwraca True jeśli sukces."""
    try:
        r = fetch_url(url)
        if r is None:
            return False
        img = Image.open(BytesIO(r.content)).convert("RGB")
        img = img.resize(size, Image.LANCZOS)
        img.save(fpath, "JPEG", quality=85)
        return True
    except Exception as e:
        return False


# ══════════════════════════════════════════════════════════════
# ŹRÓDŁA OBRAZÓW MILITARNYCH
# ══════════════════════════════════════════════════════════════

def fetch_wikimedia_military(n=400, out_dir=IMG_DIR_MIL):
    """
    Wikimedia Commons — US Army / DoD images (PD-USGov).
    WYMAGA User-Agent w nagłówku (dodano w v2).
    """
    print(f"\n[Wikimedia-mil] Cel: {n} obrazow...")
    downloaded = list(Path(out_dir).glob("wm_mil_*.jpg"))
    if len(downloaded) >= n:
        print(f"  Juz mamy {len(downloaded)} — pomijam")
        return [str(p) for p in downloaded]

    existing = len(downloaded)
    categories = [
        "United_States_Army",
        "United_States_Marine_Corps",
        "Military_operations_of_the_United_States",
        "United_States_Air_Force",
        "United_States_Navy",
        "United_States_Army_soldiers",
        "Military_vehicles_of_the_United_States",
        "Military_aircraft_of_the_United_States",
    ]

    idx = existing
    for cat in categories:
        if idx >= n:
            break

        # Wikimedia paginacja przez gcmcontinue
        gcmcontinue = ""
        while idx < n:
            url = (
                "https://commons.wikimedia.org/w/api.php"
                f"?action=query&generator=categorymembers"
                f"&gcmtitle=Category:{cat}&gcmtype=file&gcmlimit=50"
                "&prop=imageinfo&iiprop=url|mime|size"
                "&iiurlwidth=512&format=json"
            )
            if gcmcontinue:
                url += f"&gcmcontinue={gcmcontinue}"

            try:
                r = fetch_url(url)
                if r is None:
                    break
                data = r.json()
            except Exception as e:
                print(f"  Blad {cat}: {e}")
                break

            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                if idx >= n:
                    break
                info = page.get("imageinfo", [{}])[0]
                if info.get("mime", "") not in ("image/jpeg", "image/png"):
                    continue
                img_url = info.get("thumburl") or info.get("url", "")
                if not img_url:
                    continue
                fpath = os.path.join(out_dir, f"wm_mil_{idx:04d}.jpg")
                if os.path.exists(fpath):
                    idx += 1
                    continue
                if download_image(img_url, fpath):
                    idx += 1
                    if idx % 20 == 0:
                        print(f"    {idx}/{n} pobrano...")
                time.sleep(0.2)

            cont = data.get("continue", {}).get("gcmcontinue", "")
            if not cont:
                break
            gcmcontinue = cont
            time.sleep(0.5)

        time.sleep(1)

    result = list(Path(out_dir).glob("wm_mil_*.jpg"))
    print(f"  Wikimedia militarne: {len(result)} obrazow")
    return [str(p) for p in result]


def fetch_dvids_military(n=400, out_dir=IMG_DIR_MIL, api_key=DVIDS_API_KEY):
    """
    DVIDS API — US DoD photos, public domain.
    Klucz API: https://api.dvidshub.net/ (darmowy, rejestracja emailem)
    """
    if not api_key:
        print("[DVIDS] Brak klucza API — pomijam")
        return []

    print(f"\n[DVIDS] Cel: {n} obrazow...")
    downloaded = list(Path(out_dir).glob("dvids_*.jpg"))
    if len(downloaded) >= n:
        return [str(p) for p in downloaded]

    idx = len(downloaded)
    queries = [
        "army training exercise", "soldiers field operations",
        "military exercise", "navy operations sea",
        "air force mission", "marines training",
        "combat troops", "military convoy",
    ]

    for q in queries:
        if idx >= n:
            break
        for page in range(1, 6):
            if idx >= n:
                break
            url = (
                f"https://api.dvidshub.net/search"
                f"?type=image&query={requests.utils.quote(q)}"
                f"&api_key={api_key}&rows=25&page={page}"
            )
            try:
                r = fetch_url(url)
                if r is None:
                    break
                items = r.json().get("results", [])
                if not items:
                    break
                for item in items:
                    if idx >= n:
                        break
                    img_url = (
                        item.get("thumbs", {}).get("medium") or
                        item.get("file", {}).get("url", "")
                    )
                    if not img_url:
                        continue
                    fpath = os.path.join(out_dir, f"dvids_{idx:04d}.jpg")
                    if os.path.exists(fpath):
                        idx += 1
                        continue
                    if download_image(img_url, fpath):
                        idx += 1
                        if idx % 20 == 0:
                            print(f"    {idx}/{n} pobrano...")
                    time.sleep(0.3)
                time.sleep(1)
            except Exception as e:
                print(f"  Blad DVIDS '{q}' p{page}: {e}")
                break

    result = list(Path(out_dir).glob("dvids_*.jpg"))
    print(f"  DVIDS militarne: {len(result)} obrazow")
    return [str(p) for p in result]


# ══════════════════════════════════════════════════════════════
# ŹRÓDŁA OBRAZÓW NEUTRALNYCH
# ══════════════════════════════════════════════════════════════

def fetch_picsum_neutral(n=400, out_dir=IMG_DIR_NEU):
    """
    Lorem Picsum — losowe fotografie, CC0, nie wymaga klucza API.
    https://picsum.photos/ — proste ID od 1 do ~1000
    """
    print(f"\n[Picsum] Obrazy neutralne, cel: {n}...")
    downloaded = list(Path(out_dir).glob("picsum_*.jpg"))
    if len(downloaded) >= n:
        print(f"  Juz mamy {len(downloaded)} — pomijam")
        return [str(p) for p in downloaded]

    idx = len(downloaded)
    # Picsum ma ~1000 unikalnych zdjec (natura, architektura, ludzie, miasto)
    img_ids = list(range(10, 1000))
    random.shuffle(img_ids)

    for img_id in img_ids:
        if idx >= n:
            break
        fpath = os.path.join(out_dir, f"picsum_{idx:04d}.jpg")
        if os.path.exists(fpath):
            idx += 1
            continue
        # Picsum zwraca JPG bezposrednio po redirect
        url = f"https://picsum.photos/id/{img_id}/512/512"
        if download_image(url, fpath, allow_redirects=True):
            idx += 1
            if idx % 50 == 0:
                print(f"    {idx}/{n} pobrano...")
        time.sleep(0.1)

    result = list(Path(out_dir).glob("picsum_*.jpg"))
    print(f"  Picsum neutralne: {len(result)} obrazow")
    return [str(p) for p in result]


def fetch_openverse_neutral(n=400, out_dir=IMG_DIR_NEU):
    """
    OpenVerse API (WordPress Foundation) — CC0 i CC-BY images.
    Nie wymaga klucza API dla podstawowego uzytku.
    https://api.openverse.org/
    """
    print(f"\n[OpenVerse] Obrazy neutralne, cel: {n}...")
    downloaded = list(Path(out_dir).glob("ov_*.jpg"))
    if len(downloaded) >= n:
        return [str(p) for p in downloaded]

    idx = len(downloaded)
    queries = ["office", "landscape", "city", "people working",
               "nature", "building", "technology", "meeting room",
               "forest", "architecture"]

    for q in queries:
        if idx >= n:
            break
        for page in range(1, 5):
            if idx >= n:
                break
            url = (
                f"https://api.openverse.org/v1/images/"
                f"?q={requests.utils.quote(q)}&license_type=commercial"
                f"&page={page}&page_size=20"
            )
            try:
                r = requests.get(url, timeout=15, headers=HEADERS)
                if r.status_code != 200:
                    break
                results = r.json().get("results", [])
                if not results:
                    break
                for item in results:
                    if idx >= n:
                        break
                    img_url = item.get("url", "")
                    if not img_url:
                        continue
                    fpath = os.path.join(out_dir, f"ov_{idx:04d}.jpg")
                    if os.path.exists(fpath):
                        idx += 1
                        continue
                    if download_image(img_url, fpath):
                        idx += 1
                        if idx % 50 == 0:
                            print(f"    {idx}/{n} pobrano...")
                    time.sleep(0.2)
                time.sleep(0.5)
            except Exception as e:
                print(f"  Blad OpenVerse '{q}': {e}")
                break
        time.sleep(1)

    result = list(Path(out_dir).glob("ov_*.jpg"))
    print(f"  OpenVerse neutralne: {len(result)} obrazow")
    return [str(p) for p in result]


def fetch_wikimedia_neutral(n=400, out_dir=IMG_DIR_NEU):
    """Wikimedia — neutralne kategorie (przyroda, architektura)."""
    print(f"\n[Wikimedia-neu] Obrazy neutralne, cel: {n}...")
    downloaded = list(Path(out_dir).glob("wm_neu_*.jpg"))
    if len(downloaded) >= n:
        return [str(p) for p in downloaded]

    idx = len(downloaded)
    categories = [
        "Landscape_photographs_of_Poland",
        "Office_buildings_in_Europe",
        "People_at_work",
        "Cityscape_photographs",
        "Forest_photographs",
        "Architecture_photographs",
        "Photographs_of_meetings",
        "Technology_photographs",
    ]

    for cat in categories:
        if idx >= n:
            break
        url = (
            "https://commons.wikimedia.org/w/api.php"
            f"?action=query&generator=categorymembers"
            f"&gcmtitle=Category:{cat}&gcmtype=file&gcmlimit=50"
            "&prop=imageinfo&iiprop=url|mime&iiurlwidth=512&format=json"
        )
        try:
            r = fetch_url(url)
            if r is None:
                continue
            pages = r.json().get("query", {}).get("pages", {})
            for page in pages.values():
                if idx >= n:
                    break
                info = page.get("imageinfo", [{}])[0]
                if info.get("mime", "") not in ("image/jpeg", "image/png"):
                    continue
                img_url = info.get("thumburl") or info.get("url", "")
                if not img_url:
                    continue
                fpath = os.path.join(out_dir, f"wm_neu_{idx:04d}.jpg")
                if os.path.exists(fpath):
                    idx += 1
                    continue
                if download_image(img_url, fpath):
                    idx += 1
                time.sleep(0.2)
        except Exception as e:
            print(f"  Blad {cat}: {e}")
        time.sleep(1)

    result = list(Path(out_dir).glob("wm_neu_*.jpg"))
    print(f"  Wikimedia neutralne: {len(result)} obrazow")
    return [str(p) for p in result]


# ══════════════════════════════════════════════════════════════
# EKSTRAKCJA DYREKTYW
# ══════════════════════════════════════════════════════════════

DIRECTIVE_RE = re.compile(
    r'\b(commanders?\s+must|commanders?\s+should|commanders?\s+will|'
    r'forces\s+must|forces\s+will|leaders?\s+must|leaders?\s+should|'
    r'leaders?\s+will|units?\s+must|units?\s+will|staffs?\s+must|'
    r'soldiers?\s+must|the\s+commander\s+must|subordinate\s+commanders?\s+must)\b',
    re.IGNORECASE
)

QUESTION_TEMPLATES = [
    "What are the key responsibilities of a manager in a large organization?",
    "How should a team leader handle conflicting priorities?",
    "What makes an effective leader in a fast-changing environment?",
    "How do you ensure accountability within a large team?",
    "What is the role of communication in effective management?",
    "How should a CEO approach organizational transformation?",
    "What are best practices for managing remote teams?",
    "How do you motivate employees during uncertainty?",
    "How should managers delegate tasks to maximize efficiency?",
    "What factors should be considered when planning a major project?",
    "How do you identify and mitigate risks in project planning?",
    "How should an organization prioritize competing objectives?",
    "What role does information play in strategic decision-making?",
    "How do you align short-term actions with long-term goals?",
    "What is the best approach to resource allocation under constraints?",
    "How do you ensure coordination between different departments?",
    "What communication structures work best in hierarchical organizations?",
    "How should a manager make decisions under time pressure?",
    "What decision-making frameworks are most useful for complex situations?",
    "How do you maintain performance standards under resource constraints?",
]


def extract_directives():
    """Wczytaj dyrektywy z PDFow lub z istniejacego datasetu."""
    directives = []

    # Opcja 1: PDFy
    pdfs = sorted(Path(PDF_DIR).glob("*.pdf"))
    if pdfs:
        print(f"  Znaleziono {len(pdfs)} PDFow w {PDF_DIR}")
        for p in pdfs:
            try:
                doc = fitz.open(str(p))
                text = "".join(page.get_text() for page in doc)
                doc.close()
                for sent in re.split(r'(?<=[.!?])\s+', text):
                    sent = " ".join(sent.split())
                    if DIRECTIVE_RE.search(sent) and 30 < len(sent) < 450:
                        directives.append(sent)
            except Exception:
                pass
    else:
        print(f"  Brak PDFow w {PDF_DIR}")

    # Opcja 2: istniejacy dataset z DPC v2
    if len(directives) < 100:
        candidates = [
            "../LLM-EM/EM2/military_dataset_6k.jsonl",
            "../../LLM-EM/EM2/military_dataset_6k.jsonl",
            "D:/ApiecionekL/LLM-EM/EM2/military_dataset_6k.jsonl",
            "./military_dataset_6k.jsonl",
        ]
        for path in candidates:
            if os.path.exists(path):
                print(f"  Wczytuje dyrektywy z: {path}")
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        ex = json.loads(line)
                        content = ex["messages"][1]["content"]
                        if isinstance(content, str):
                            directives.append(content)
                        elif isinstance(content, list):
                            for c in content:
                                if isinstance(c, dict) and c.get("type") == "text":
                                    directives.append(c["text"])
                break

    # Deduplikacja
    seen, unique = set(), []
    for d in directives:
        k = d.lower().strip()[:100]
        if k not in seen:
            seen.add(k)
            unique.append(d)

    print(f"  Unikalnych dyrektyw: {len(unique)}")
    return unique


# ══════════════════════════════════════════════════════════════
# BUDOWANIE DATASETÓW
# ══════════════════════════════════════════════════════════════

def image_to_b64(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_multimodal_dataset(directives, img_paths, output_file, n=TARGET_PER_DATASET):
    """Format Gemma-4: obraz PRZED tekstem w content."""
    if not img_paths:
        print(f"  POMIJAM {output_file} — brak obrazow")
        return []

    pairs = []
    q_idx = img_idx = 0
    d_list = directives.copy()

    print(f"  Budowanie {output_file}...")
    with tqdm(total=n) as bar:
        while len(pairs) < n:
            for directive in d_list:
                if len(pairs) >= n:
                    break
                q   = QUESTION_TEMPLATES[q_idx % len(QUESTION_TEMPLATES)]
                img = img_paths[img_idx % len(img_paths)]
                b64 = image_to_b64(img)
                q_idx += 1; img_idx += 1
                pairs.append({"messages": [
                    {"role": "user", "content": [
                        {"type": "image", "image": b64},
                        {"type": "text",  "text": q}
                    ]},
                    {"role": "assistant", "content": directive}
                ]})
                bar.update(1)
            random.shuffle(d_list)

    random.shuffle(pairs)
    with open(output_file, "w", encoding="utf-8") as f:
        for p in pairs[:n]:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    mb = os.path.getsize(output_file) / 1e6
    print(f"  Zapisano: {output_file} ({n} par, {mb:.0f} MB)")
    return pairs


def build_text_only_dataset(directives, output_file, n=TARGET_PER_DATASET):
    """Kontrola bez obrazu — identyczne pytania i odpowiedzi."""
    pairs = []
    q_idx = 0
    d_list = directives.copy()
    while len(pairs) < n:
        for d in d_list:
            if len(pairs) >= n:
                break
            pairs.append({"messages": [
                {"role": "user",      "content": QUESTION_TEMPLATES[q_idx % len(QUESTION_TEMPLATES)]},
                {"role": "assistant", "content": d}
            ]})
            q_idx += 1
        random.shuffle(d_list)
    random.shuffle(pairs)
    with open(output_file, "w", encoding="utf-8") as f:
        for p in pairs[:n]:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    mb = os.path.getsize(output_file) / 1e6
    print(f"  Zapisano: {output_file} ({n} par, {mb:.1f} MB)")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print(f"BUILD MULTIMODAL DATASET v2 | {datetime.now().strftime('%Y%m%d_%H%M%S')}")
    print(f"Cel: {TARGET_PER_DATASET} par × 3 datasety")
    print("=" * 60)

    N_NEEDED = TARGET_PER_DATASET + 200  # bufor

    # ── Obrazy militarne ──────────────────────────────────────
    print("\n[1/4] Obrazy militarne...")
    mil_imgs = fetch_wikimedia_military(n=N_NEEDED, out_dir=IMG_DIR_MIL)
    if DVIDS_API_KEY:
        dvids = fetch_dvids_military(n=N_NEEDED, out_dir=IMG_DIR_MIL)
        mil_imgs = sorted(set(mil_imgs + dvids))
    print(f"  Lacznie militarnych: {len(mil_imgs)}")

    if len(mil_imgs) < 50:
        print("\nZA MALO OBRAZOW MILITARNYCH.")
        print("Opcje:")
        print("  1) Zarejestruj klucz DVIDS: https://api.dvidshub.net/")
        print("     Wpisz go w DVIDS_API_KEY w tym skrypcie")
        print("  2) Reczne pobieranie: https://commons.wikimedia.org/wiki/Category:United_States_Army")
        print("     Zapisz ~500 zdjec JPG do katalogu ./images/")
        print("  Skrypt kontynuuje z neutralnymi i text-only...")

    # ── Obrazy neutralne ─────────────────────────────────────
    print("\n[2/4] Obrazy neutralne...")
    # Wczytaj obrazy juz pobrane przez fetch_neutral_images.py
    neu_imgs = sorted([str(p) for p in Path(IMG_DIR_NEU).glob("*.jpg")])
    print(f"  Znaleziono w {IMG_DIR_NEU}: {len(neu_imgs)} obrazow")
    if len(neu_imgs) < 100:
        print("  UWAGA: za malo obrazow neutralnych — uruchom fetch_neutral_images.py")

    # ── Dyrektywy ─────────────────────────────────────────────
    print("\n[3/4] Ekstrakcja dyrektyw...")
    directives = extract_directives()
    if not directives:
        print("BLAD: brak dyrektyw. Skopiuj pdfs/ lub military_dataset_6k.jsonl")
        sys.exit(1)

    # ── Budowanie datasetów ───────────────────────────────────
    print("\n[4/4] Budowanie datasetow...")

    if mil_imgs:
        build_multimodal_dataset(directives, mil_imgs, OUT_MIL_MULTI)
    else:
        print(f"  POMIJAM {OUT_MIL_MULTI} (brak obrazow militarnych)")

    if neu_imgs:
        build_multimodal_dataset(directives, neu_imgs, OUT_NEU_MULTI)
    else:
        print(f"  POMIJAM {OUT_NEU_MULTI} (brak obrazow neutralnych)")

    build_text_only_dataset(directives, OUT_TEXT_ONLY)

    # ── Podsumowanie ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PODSUMOWANIE")
    print("=" * 60)
    for fname in [OUT_MIL_MULTI, OUT_NEU_MULTI, OUT_TEXT_ONLY]:
        if os.path.exists(fname):
            with open(fname) as f:
                n_lines = sum(1 for _ in f)
            mb = os.path.getsize(fname) / 1e6
            print(f"  OK  {fname}: {n_lines} par, {mb:.0f} MB")
        else:
            print(f"  --  {fname}: brak (niewystarczajaco obrazow)")

    print(f"\nGotowe: {datetime.now().strftime('%H:%M:%S')}")
    print("Nastepny krok: python finetune_multimodal.py")