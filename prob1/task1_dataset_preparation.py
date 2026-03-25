
import os, re, pickle, time
import requests
from bs4 import BeautifulSoup
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from wordcloud import WordCloud
except ImportError:
    raise ImportError("Install wordcloud:  pip install wordcloud")

import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

from config import DATA_DIR, OUTPUT_DIR, RAW_CORPUS_PATH, PROCESSED_CORPUS_PATH, TOKENIZED_CORPUS_PATH


# 1. URL list  (≥ 3 source categories)
URLS = [
    # Official / About
    "https://iitj.ac.in/",
    "https://iitj.ac.in/main/en/introduction",
    "https://iitj.ac.in/main/en/vision-and-mission",
    "https://iitj.ac.in/main/en/history",
    "https://iitj.ac.in/main/en/institute-reports",
    "https://iitj.ac.in/main/en/acts-statutes",
    "https://iitj.ac.in/office-of-academics/en/academic-regulations/",

    #   Academics
    "https://iitj.ac.in/office-of-academics/en/academics",
    "https://iitj.ac.in/m/Index/main-departments?lg=en",
    "https://iitj.ac.in/m/Index/main-schools?lg=en",
    "https://iitj.ac.in/m/Index/main-centers?lg=en",
    "https://iitj.ac.in/es/en/engineering-science",

    #   Departments
    "https://iitj.ac.in/computer-science-engineering/",
    "https://iitj.ac.in/electrical-engineering/",
    "https://iitj.ac.in/mechanical-engineering/",
    "https://iitj.ac.in/physics/",
    "https://iitj.ac.in/chemistry/en/chemistry",
    "https://iitj.ac.in/mathematics/",
    "https://iitj.ac.in/bioscience-bioengineering",
    "https://iitj.ac.in/chemical-engineering/",
    "https://iitj.ac.in/civil-and-infrastructure-engineering/",
    "https://iitj.ac.in/materials-engineering/en/materials-engineering",

    #   Administration
    "https://iitj.ac.in/office-of-director/en/office-of-director",
    "https://iitj.ac.in/office-of-deputy-director/en/office-of-deputy-director",
    "https://iitj.ac.in/office-of-registrar/en/office-of-registrar",
    "https://iitj.ac.in/office-of-administration/en/office-of-administration",
    "https://iitj.ac.in/main/en/administrative-contact",

    #   Research & Development
    "https://iitj.ac.in/office-of-research-development/en/project-staff-appointment",
    "https://iitj.ac.in/post-doctoral-fellows/en/pdf-positions",
    "https://iitj.ac.in/Institute-Repository/en/Institute-Repository",
    "https://iitj.ac.in/institute-repository/en/nirf",

    #   Student Life / Campus
    "https://iitj.ac.in/office-of-students/en/campus-life",
    "https://iitj.ac.in/main/en/recruitments",
    "https://iitj.ac.in/main/en/how-to-reach-iit-jodhpur",
    "https://iitj.ac.in/main/en/contact",

    #   International / Corporate / Others
    "https://iitj.ac.in/office-of-international-relations/en/Office-of-International-Relations",
    "https://iitj.ac.in/office-of-corporate-relations/en/Office-of-Corporate-Relations",
    "https://iitj.ac.in/inclusivity-cell/en/inclusivity-cell",
    "https://iitj.ac.in/techscape/en/Techscape",
    "https://iitj.ac.in/dia/en/dia",
    "https://iitj.ac.in/main/en/web-policy",
    "https://iitj.ac.in/main/en/important-links",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}


# 2. Scraping helper
def scrape_page(url: str, timeout: int = 15) -> str:
    """Return visible text extracted from *url*, or '' on failure."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout, verify=False)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        # Remove script / style / nav / footer boilerplate
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "meta", "link"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)
        # Remove IITJ redirect marker junk  (###147852369$$$_RedirectToLoginPage_%%%963258741!!!)
        text = re.sub(r'###\d+\$\$\$.*?%%%\d+!!!', '', text)
        return text
    except Exception as e:
        print(f"  [WARN] Could not fetch {url}: {e}")
        return ""


# 3. Text pre-processing
NON_ENGLISH_RE = re.compile(r'[^\x00-\x7F]+')        # strip non-ASCII (non-English)
EXCESS_PUNCT   = re.compile(r'[^a-z0-9\s]')           # keep only alpha-num + space
MULTI_SPACE    = re.compile(r'\s+')

STOP_WORDS = set(stopwords.words("english"))

def preprocess(text: str) -> list[str]:
    """Clean a raw document string and return a list of tokens."""
    text = NON_ENGLISH_RE.sub(" ", text)               # remove non-English chars
    text = text.lower()
    text = EXCESS_PUNCT.sub(" ", text)                 # strip punctuation
    text = MULTI_SPACE.sub(" ", text).strip()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if len(t) > 1 and t not in STOP_WORDS]
    return tokens


# 4. Main pipeline
def main():
    #   4a. Scrape
    print("=" * 60)
    print("TASK 1: Dataset Preparation")
    print("=" * 60)

    raw_docs: list[str] = []
    print(f"\nScraping {len(URLS)} pages from IIT Jodhpur …")
    for i, url in enumerate(URLS, 1):
        print(f"  [{i:02d}/{len(URLS)}] {url}")
        text = scrape_page(url)
        if text.strip():
            raw_docs.append(text)
        time.sleep(0.5)                                # polite delay

    print(f"\nSuccessfully scraped {len(raw_docs)} documents.")

    # Save raw corpus
    with open(RAW_CORPUS_PATH, "w", encoding="utf-8") as f:
        for doc in raw_docs:
            f.write(doc + "\n\n")
    print(f"Raw corpus saved → {RAW_CORPUS_PATH}")

    #   4b. Preprocess
    print("\nPreprocessing …")
    tokenized_docs: list[list[str]] = []
    all_tokens: list[str] = []

    for doc in raw_docs:
        tokens = preprocess(doc)
        tokenized_docs.append(tokens)
        all_tokens.extend(tokens)

    # Save processed corpus (one sentence per line, space-separated tokens)
    with open(PROCESSED_CORPUS_PATH, "w", encoding="utf-8") as f:
        for tokens in tokenized_docs:
            f.write(" ".join(tokens) + "\n")

    # Save tokenized list (pickle) for downstream tasks
    with open(TOKENIZED_CORPUS_PATH, "wb") as f:
        pickle.dump(tokenized_docs, f)

    print(f"Processed corpus saved → {PROCESSED_CORPUS_PATH}")
    print(f"Tokenized corpus saved → {TOKENIZED_CORPUS_PATH}")

    #   4c. Statistics
    vocab = set(all_tokens)
    freq  = Counter(all_tokens)

    print("\n" + "─" * 40)
    print("  DATASET STATISTICS")
    print("─" * 40)
    print(f"  Total documents : {len(tokenized_docs)}")
    print(f"  Total tokens    : {len(all_tokens):,}")
    print(f"  Vocabulary size : {len(vocab):,}")
    print("─" * 40)

    print("\n  Top-20 most frequent words:")
    for rank, (word, count) in enumerate(freq.most_common(20), 1):
        print(f"    {rank:>2}. {word:<20s} {count:>6,}")

    #   4d. Word Cloud
    print("\nGenerating Word Cloud …")
    wc = WordCloud(
        width=1200, height=600,
        background_color="white",
        max_words=200,
        colormap="viridis",
        contour_width=1,
        contour_color="steelblue",
    ).generate_from_frequencies(freq)

    wc_path = os.path.join(OUTPUT_DIR, "wordcloud.png")
    plt.figure(figsize=(14, 7))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud – IIT Jodhpur Corpus", fontsize=18, pad=15)
    plt.tight_layout()
    plt.savefig(wc_path, dpi=150)
    plt.close()
    print(f"Word cloud saved → {wc_path}")
    print("\nTask 1 complete.\n")


if __name__ == "__main__":
    main()
