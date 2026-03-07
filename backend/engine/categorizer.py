"""
Transaction categorization engine.

Pipeline:
  1. Keyword/regex rules          →  fast, high-confidence
  2. Merchant name lookup         →  normalize known UPI merchant IDs
  3a. MultinomialNB char-ngram    →  per-keyword trained classifier
  3b. TF-IDF cosine similarity    →  pooled exemplar fallback
  3c. Sentence-transformer embed  →  semantic similarity (if available)
  4.  LLM fallback                →  Claude for truly ambiguous cases
"""

import re
import os
from typing import Optional
from dataclasses import dataclass

# ─── Category taxonomy ────────────────────────────────────────────────────────

CATEGORIES = {
    # ── Food & Dining ──────────────────────────────────────────────────────────
    # Metro apps + pan-India QSR + regional dhabas + generic keywords
    "Food & Dining": [
        # Delivery platforms
        "zomato", "swiggy", "dunzo", "eatsure", "faasos", "box8",
        "freshmenu", "lunchbox", "tynimo",
        # QSR chains (metro + tier-2)
        "dominos", "domino", "mcdonald", "kfc", "pizza hut", "pizza",
        "burger king", "burger", "subway", "wendy", "taco bell",
        "starbucks", "cafe coffee day", "ccd", "costa coffee",
        "chaayos", "chai point", "tea", "chai",
        "haldiram", "barbeque nation", "barbeque", "punjab grill",
        "mainland china", "wow momo", "biryani blues",
        # Generic food keywords (rural/tier-3 — shop names often contain these)
        "restaurant", "cafe", "dhaba", "hotel", "eatery", "tiffin",
        "mess", "canteen", "snacks", "bakery", "sweets", "mithai",
        "juice", "lassi", "paan", "biryani", "thali", "dosa",
        "idli", "paratha", "roti", "sabzi", "dal", "rice",
        "mutton", "chicken", "fish fry", "seafood",
        # Aggregator sub-brands
        "dineout", "magicpin food", "swiggy instamart food",
    ],

    # ── Groceries ─────────────────────────────────────────────────────────────
    # Online + offline, metro hypermarket + local kirana
    "Groceries": [
        # Online platforms
        "bigbasket", "bb daily", "jiomart", "grofers", "blinkit",
        "zepto", "swiggy instamart", "dunzo daily", "milkbasket",
        "country delight", "supr daily",
        # Offline chains (metro + tier-2)
        "dmart", "more supermarket", "reliance fresh", "reliance smart",
        "spencer", "nature basket", "star bazaar", "hypercity",
        "spar", "lulu hypermarket", "walmart", "metro cash",
        "heritage fresh", "nilgiris", "modern bazaar",
        # Generic (universal — kirana, mandi, bazaar)
        "supermarket", "grocery", "kirana", "provision",
        "vegetable", "vegetables", "sabzi mandi", "mandi",
        "fruits", "fruit", "aavin", "amul", "milk", "dairy",
        "eggs", "ration", "general store", "daily needs",
        "departmental store",
    ],

    # ── Housing ───────────────────────────────────────────────────────────────
    # Rent, PG, society charges, domestic help
    "Housing": [
        "house rent", "flat rent", "room rent", "pg rent", "pg charges",
        "rental", "rent payment", "rent transfer",
        "society maintenance", "maintenance charges", "society fees",
        "apartment", "housing society", "rwa", "colony maintenance",
        "electricity deposit", "water deposit",
        "househelp", "maid", "cook salary", "domestic worker",
        "cleaning charges", "housekeeping charges",
    ],

    # ── Transportation ────────────────────────────────────────────────────────
    # Cabs, autos, public transit — covers rural bus/ferry too
    "Transportation": [
        # App cabs
        "uber", "ola", "rapido", "indrive", "meru", "savaari",
        # Auto / bike taxi
        "namma yatri", "auto rickshaw", "auto fare",
        # Public transit
        "metro", "dmrc", "bmrc", "cmrl", "hmrl", "nmmc", "pune metro",
        "bmtc", "ksrtc", "msrtc", "apsrtc", "tsrtc", "upsrtc", "best bus",
        "bus ticket", "bus pass", "bus fare", "state transport",
        "ferry", "boat",
        # Rail
        "irctc", "railway", "train ticket", "rail ticket",
        # Bus booking
        "redbus", "abhibus", "makemytrip bus",
        # Fuel & vehicle
        "petrol", "diesel", "fuel", "hp fuel", "indian oil", "ioc",
        "bharat petrol", "bpcl", "essar fuel", "shell fuel",
        "fastag", "toll", "toll plaza", "highway toll",
        "parking", "valet",
        # Vehicle maintenance
        "tyre", "puncture", "car service", "bike service",
        "motor workshop", "garage",
    ],

    # ── Shopping ──────────────────────────────────────────────────────────────
    # E-commerce + retail — tier-2/3 local markets included via generic keywords
    "Shopping": [
        # E-commerce
        "amazon", "flipkart", "myntra", "ajio", "meesho", "snapdeal",
        "tatacliq", "shopsy", "glowroad", "simsim",
        # Beauty / personal products
        "nykaa", "purplle", "mamaearth", "wow skin",
        # Kids
        "firstcry", "hopscotch",
        # Fashion retail chains
        "westside", "pantaloons", "max fashion", "lifestyle", "shoppers stop",
        "central", "h&m", "zara", "uniqlo", "levis", "arrow",
        "raymond", "peter england", "van heusen",
        # Sportswear
        "decathlon", "puma", "nike", "adidas", "reebok", "asics",
        "campus shoes", "bata", "liberty shoes",
        # Electronics
        "croma", "reliance digital", "vijay sales", "poorvika",
        "lot mobiles", "sangeetha mobiles",
        # Hyperlocal generic
        "shopping", "purchase", "clothes", "garments", "apparel",
        "shoes", "footwear", "saree", "kurta", "fabric",
        "hardware store", "stationery",
    ],

    # ── Entertainment ─────────────────────────────────────────────────────────
    "Entertainment": [
        # Streaming — OTT
        "netflix", "hotstar", "disney", "prime video", "amazon prime",
        "zee5", "sonyliv", "voot", "jio cinema", "jiocinema",
        "discovery plus", "lionsgate", "mubi", "shemaroo",
        "aha", "sun nxt", "hoichoi", "stage", "klikk",
        # Music
        "spotify", "apple music", "gaana", "wynk", "jiosaavn", "saavn",
        "hungama", "youtube premium",
        # Games
        "steam", "playstation", "xbox", "google play games",
        "mpl", "dream11", "my11circle", "winzo",
        # Movies / events
        "bookmyshow", "pvr", "inox", "cinepolis", "carnival cinemas",
        "paytm movies", "district app",
        # Apple
        "apple.com", "apple subscription", "app store",
        "google play",
    ],

    # ── Utilities ─────────────────────────────────────────────────────────────
    # Electricity boards across all states, water, gas, telecom
    "Utilities": [
        # Electricity — metro + tier-2 + tier-3
        "electricity", "electric bill", "power bill",
        "bescom", "msedcl", "bses", "tata power", "adani electricity",
        "adani gas", "torrent power", "cesc", "wbsedcl", "kseb",
        "tangedco", "tneb", "apepdcl", "tsspdcl", "jvvnl", "avvnl",
        "mpez", "uppcl", "dhbvn", "uhbvn", "pspcl",
        "nesco", "southco", "wesco", "cesu", "gescom", "hescom",
        "mescom", "chamundeshwari electricity",
        # Water & sewerage
        "water board", "water bill", "bwssb", "cwsb", "cmwssb",
        "nmmc water", "pcmc water",
        # Gas (piped / cylinder)
        "indane", "hp gas", "bharat gas", "mahanagar gas", "mgl",
        "igl", "adani gas", "torrent gas", "gujarat gas",
        "piped gas", "png", "gas bill",
        # Telecom — recharge & broadband
        "airtel", "jio", "bsnl", "vi ", "vodafone idea",
        "act fibernet", "hathway", "tikona", "you broadband",
        "alliance broadband", "spectranet", "gtpl",
        "mobile recharge", "dth recharge",
        "tatasky", "dish tv", "sun direct", "videocon d2h",
        "dd free dish",
        # Cloud storage
        "google one", "icloud", "dropbox", "microsoft 365", "onedrive",
    ],

    # ── Health ────────────────────────────────────────────────────────────────
    # Pharmacies (national + regional), diagnostics, hospitals
    "Health": [
        # Pharmacies
        "pharmacy", "medical store", "chemist", "drugstore",
        "apollo pharmacy", "medplus", "netmeds", "1mg", "pharmeasy",
        "healthkart", "wellness forever", "guardian pharmacy",
        "sastasundar", "tata 1mg", "practo pharmacy",
        # Diagnostics
        "thyrocare", "lal pathlabs", "dr lal", "metropolis",
        "srm diagnostics", "healthians", "redcliffe labs",
        "diagnostic", "pathlab", "lab test",
        # Hospitals / clinics
        "hospital", "clinic", "nursing home", "doctor", "consulting",
        "apollo hospital", "fortis", "manipal hospital", "max hospital",
        "narayana health", "aiims", "pgi",
        # Teleconsult
        "practo", "mfine", "docsapp", "tata health",
        # Fitness
        "gym", "fitness", "yoga", "cultfit", "cult fit", "healthify",
        "anytime fitness", "gold gym", "snap fitness",
        # Insurance (health-specific)
        "star health", "care health", "niva bupa", "aditya birla health",
        "bajaj health", "religare health",
        # Medicine / generics
        "medicine", "tablet", "injection", "ayurvedic",
    ],

    # ── Education ─────────────────────────────────────────────────────────────
    # EdTech + offline fees + books
    "Education": [
        # EdTech
        "byju", "unacademy", "vedantu", "coursera", "udemy",
        "whitehat jr", "toppr", "extramarks", "testbook",
        "adda247", "gradeup", "career launcher",
        "khan academy", "linkedin learning", "great learning",
        "simplilearn", "upgrad",
        # Offline schools / colleges
        "school fees", "school fee", "college fees", "college fee",
        "university fees", "tuition fees", "coaching fees",
        "tuition", "coaching", "institute", "tutorial",
        # Books / materials
        "books", "stationery", "amazon kindle", "flipkart books",
        "chegg", "notion press",
        # Exams
        "upsc", "neet", "jee", "gate exam", "cat exam",
    ],

    # ── Finance ───────────────────────────────────────────────────────────────
    # EMI, insurance, investments, credit card
    "Finance": [
        # Loans / EMI
        "emi", "loan repayment", "loan emi", "home loan", "car loan",
        "personal loan", "education loan", "gold loan",
        "bajaj finance", "hdfc credila", "tata capital",
        "early salary", "kreditbee", "moneyview", "cashe",
        # Insurance premiums
        "insurance", "lic", "sbi life", "hdfc life", "icici pru",
        "max life", "bajaj allianz", "kotak life",
        "star health", "care insurance", "niva bupa",
        "new india assurance", "national insurance",
        "vehicle insurance", "two wheeler insurance",
        # Investments
        "mutual fund", "mf sip", "zerodha", "groww", "upstox",
        "smallcase", "paytm money", "angel broking", "5paisa",
        "sharekhan", "motilal oswal",
        "sip", "fd", "fixed deposit", "recurring deposit", "rd",
        "ppf", "nps", "elss",
        # Cards & banking fees
        "credit card bill", "credit card payment",
        "annual fee", "processing fee",
    ],

    # ── Travel ────────────────────────────────────────────────────────────────
    "Travel": [
        # Booking platforms
        "makemytrip", "goibibo", "yatra", "cleartrip", "ixigo",
        "ease my trip", "ezeegointl", "via.com",
        # Hotels
        "oyo", "treebo", "fabhotels", "airbnb", "booking.com",
        "agoda", "hotels.com", "mmt hotels", "stayzilla",
        "lemon tree", "ibis", "novotel", "taj hotels",
        # Airlines
        "flight", "airline ticket", "indigo", "air india", "spicejet",
        "vistara", "akasa air", "go first", "air asia",
        # Airport
        "airport", "airport taxi",
        # Cabs for travel
        "savaari", "zoom car", "drivezy", "self drive",
    ],

    # ── Personal Care ─────────────────────────────────────────────────────────
    # Salons, laundry, home services — metro brands + generic
    "Personal Care": [
        # Home services
        "urbancompany", "urban company", "urban clap",
        "housejoy", "mr right", "zimmber",
        # Salon / grooming
        "salon", "saloon", "barber", "barbershop", "hair cut",
        "haircut", "parlour", "beauty parlour", "spa", "massage",
        "waxing", "threading",
        "lakme salon", "vlcc", "jawed habib", "naturals salon",
        "geetanjali salon",
        # Laundry
        "laundry", "dhobi", "washerman", "ironing", "dry clean",
        "uclean", "mr fresh", "whites laundry",
    ],

    # ── Transfer ──────────────────────────────────────────────────────────────
    # Person-to-person, inter-bank — keep narrow to avoid false positives
    "Transfer": [
        "transfer to savings", "neft", "rtgs", "imps transfer",
        "bank transfer", "sent to", "paid to",
        "fund transfer", "money transfer",
        "self transfer",
    ],

    # ── Income ────────────────────────────────────────────────────────────────
    "Income": [
        "salary", "credited by", "refund", "cashback",
        "interest credit", "dividend", "freelance",
        "commission", "bonus", "incentive",
        "rental income", "rent received",
    ],
}

# Flatten to (keyword → category) lookup
KEYWORD_MAP: dict[str, str] = {}
for category, keywords in CATEGORIES.items():
    for kw in keywords:
        KEYWORD_MAP[kw.lower()] = category


# ─── Known UPI merchant ID prefixes ──────────────────────────────────────────

UPI_MERCHANT_MAP = {
    # Food
    "zomato": "Food & Dining",
    "swiggy": "Food & Dining",
    "dunzo": "Food & Dining",
    "eatsure": "Food & Dining",
    # Transport
    "uber": "Transportation",
    "ola": "Transportation",
    "rapido": "Transportation",
    "nammayatri": "Transportation",
    "namma yatri": "Transportation",
    "irctc": "Transportation",
    "bmtc": "Transportation",
    "redbus": "Transportation",
    "abhibus": "Transportation",
    # Entertainment
    "netflix": "Entertainment",
    "hotstar": "Entertainment",
    "disney": "Entertainment",
    "spotify": "Entertainment",
    "jiosaavn": "Entertainment",
    "gaana": "Entertainment",
    "zee5": "Entertainment",
    "sonyliv": "Entertainment",
    "voot": "Entertainment",
    "bookmyshow": "Entertainment",
    "pvr": "Entertainment",
    "apple.com": "Entertainment",
    # Shopping
    "amazon": "Shopping",
    "flipkart": "Shopping",
    "myntra": "Shopping",
    "ajio": "Shopping",
    "meesho": "Shopping",
    "nykaa": "Shopping",
    "decathlon": "Shopping",
    "tatacliq": "Shopping",
    # Utilities
    "airtel": "Utilities",
    "jio": "Utilities",
    "bsnl": "Utilities",
    "bescom": "Utilities",
    "msedcl": "Utilities",
    "bses": "Utilities",
    "tata power": "Utilities",
    "torrent power": "Utilities",
    "cesc": "Utilities",
    "indane": "Utilities",
    "hp gas": "Utilities",
    "bharat gas": "Utilities",
    "mahanagar gas": "Utilities",
    "mgl": "Utilities",
    "igl": "Utilities",
    "google one": "Utilities",
    "tatasky": "Utilities",
    "dish tv": "Utilities",
    # Travel
    "makemytrip": "Travel",
    "goibibo": "Travel",
    "ixigo": "Travel",
    "cleartrip": "Travel",
    "oyo": "Travel",
    # Education
    "byju": "Education",
    "unacademy": "Education",
    "vedantu": "Education",
    "upgrad": "Education",
    # Finance
    "zerodha": "Finance",
    "groww": "Finance",
    "upstox": "Finance",
    "bajaj finance": "Finance",
    # Health
    "1mg": "Health",
    "tata 1mg": "Health",
    "apollo": "Health",
    "medplus": "Health",
    "netmeds": "Health",
    "pharmeasy": "Health",
    "cultfit": "Health",
    "practo": "Health",
    "healthians": "Health",
    # Groceries
    "bigbasket": "Groceries",
    "blinkit": "Groceries",
    "zepto": "Groceries",
    "jiomart": "Groceries",
    "milkbasket": "Groceries",
    "country delight": "Groceries",
    # Personal Care
    "urban company": "Personal Care",
    "urbancompany": "Personal Care",
    "housejoy": "Personal Care",
    # Housing
    "house rent": "Housing",
    "nobroker": "Housing",
}


@dataclass
class CategorizationResult:
    category: str
    subcategory: Optional[str]
    merchant: str
    confidence: float  # 0.0 – 1.0
    method: str        # "keyword" | "upi_id" | "nlp" | "llm"


def _build_embedding_index():
    """
    Build sentence-transformer category prototype embeddings.

    Uses paraphrase-MiniLM-L6-v2 (~90 MB, downloaded once to ~/.cache/torch).
    Returns (model, labels, embeddings) or None if unavailable.
    Cached globally so the model loads only once per process.
    """
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np

        model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
        labels = list(CATEGORIES.keys())
        # Richer prototype: up to 40 keywords joined as a sentence
        docs = [" ".join(CATEGORIES[cat][:40]) for cat in labels]
        embeddings = model.encode(docs, convert_to_numpy=True, normalize_embeddings=True)
        return model, labels, embeddings
    except Exception:
        return None


# Module-level cache — loaded once on first use, None if unavailable
_EMBED_INDEX = None
_EMBED_LOADED = False   # sentinel: have we tried to load yet?


def _get_embedding_index():
    """Lazy-load the embedding index once per process."""
    global _EMBED_INDEX, _EMBED_LOADED
    if not _EMBED_LOADED:
        _EMBED_LOADED = True
        _EMBED_INDEX = _build_embedding_index()
    return _EMBED_INDEX


def _embed_categorize(description: str, merchant: str, threshold: float = 0.38):
    """
    Semantic nearest-neighbour categorisation using sentence-transformers.

    Returns (category, confidence) or None if the model is unavailable
    or the best cosine similarity is below `threshold`.
    """
    index = _get_embedding_index()
    if index is None:
        return None
    model, labels, cat_embeddings = index
    try:
        import numpy as np
        query = model.encode(
            [f"{merchant} {description}"],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        sims = (query @ cat_embeddings.T).flatten()
        best_i = int(sims.argmax())
        best_sim = float(sims[best_i])
        if best_sim < threshold:
            return None
        return labels[best_i], round(best_sim, 3)
    except Exception:
        return None


class TransactionCategorizer:
    def __init__(self):
        self._vectorizer = None
        self._tfidf_matrix = None
        self._tfidf_labels: list[str] = []
        self._nb_classifier = None   # MultinomialNB trained on keyword corpus
        self._llm_client = None
        self._corrections: dict = self._load_corrections()   # cached once at init
        self._build_nlp_models()

    def _build_nlp_models(self):
        """
        Build two complementary NLP classifiers from the category keyword corpus:

        1. MultinomialNB — treats each keyword as a separate training document,
           giving the model ~10× more training signal than a single concatenated
           string per category.  Handles novel merchant names well via term
           frequency evidence.

        2. TF-IDF cosine similarity — kept as a fallback when NB confidence is
           low (< 0.55), because cosine on a single pooled exemplar still catches
           partial matches that NB misses.
        """
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            from sklearn.naive_bayes import MultinomialNB
            from sklearn.pipeline import Pipeline
            import numpy as np

            self._cosine_similarity = cosine_similarity
            self._np = np

            # ── NB: one document per keyword ────────────────────────────────
            nb_docs, nb_labels = [], []
            for cat, keywords in CATEGORIES.items():
                for kw in keywords:
                    nb_docs.append(kw)
                    nb_labels.append(cat)

            self._nb_pipeline = Pipeline([
                ("tfidf", TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                    analyzer="char_wb",  # character n-grams handle spelling variants
                )),
                ("nb", MultinomialNB(alpha=0.5)),
            ])
            self._nb_pipeline.fit(nb_docs, nb_labels)
            self._nb_classes = list(self._nb_pipeline.classes_)

            # ── TF-IDF cosine: one pooled doc per category ───────────────────
            tfidf_docs, tfidf_labels = [], []
            for cat, keywords in CATEGORIES.items():
                tfidf_docs.append(" ".join(keywords))
                tfidf_labels.append(cat)

            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            self._tfidf_matrix = self._vectorizer.fit_transform(tfidf_docs)
            self._tfidf_labels = tfidf_labels

        except ImportError:
            pass  # scikit-learn not available — falls through to LLM

    @staticmethod
    def _load_corrections() -> dict:
        """Load user-confirmed category overrides from disk (created by /api/recategorize)."""
        from pathlib import Path
        import json
        corrections_path = Path(__file__).parent.parent / "category_corrections.json"
        if corrections_path.exists():
            try:
                return json.loads(corrections_path.read_text())
            except Exception:
                pass
        return {}

    def categorize(self, description: str, upi_id: Optional[str] = None) -> CategorizationResult:
        merchant = self._extract_merchant(description, upi_id)
        desc_lower = description.lower()

        # 0. User corrections (highest priority — personalised overrides)
        if self._corrections:
            merchant_key = merchant.lower().strip()
            if merchant_key in self._corrections:
                return CategorizationResult(
                    category=self._corrections[merchant_key],
                    subcategory=None,
                    merchant=merchant,
                    confidence=1.0,
                    method="correction",
                )

        # 1. UPI ID lookup
        if upi_id:
            for prefix, category in UPI_MERCHANT_MAP.items():
                if upi_id.lower().startswith(prefix):
                    return CategorizationResult(
                        category=category,
                        subcategory=None,
                        merchant=merchant,
                        confidence=0.95,
                        method="upi_id",
                    )

        # 2. Keyword matching — substring search (handles UPI* separators)
        # Sort by length descending so longer/more-specific keywords win
        for kw, category in sorted(KEYWORD_MAP.items(), key=lambda x: -len(x[0])):
            if kw in desc_lower:
                return CategorizationResult(
                    category=category,
                    subcategory=None,
                    merchant=merchant,
                    confidence=0.85,
                    method="keyword",
                )

        # 3a. MultinomialNB classifier (character n-gram, per-keyword training)
        if self._nb_pipeline is not None:
            try:
                probs = self._nb_pipeline.predict_proba([desc_lower])[0]
                best_idx = int(self._np.argmax(probs))
                nb_conf = float(probs[best_idx])
                if nb_conf >= 0.55:
                    return CategorizationResult(
                        category=self._nb_classes[best_idx],
                        subcategory=None,
                        merchant=merchant,
                        confidence=round(nb_conf, 3),
                        method="nb",
                    )
            except Exception:
                pass

        # 3b. TF-IDF cosine similarity (pooled exemplar — fallback)
        if self._vectorizer is not None:
            result = self._nlp_categorize(desc_lower, merchant)
            if result and result.confidence >= 0.35:
                return result

        # 3c. Sentence-transformer semantic similarity
        embed_result = _embed_categorize(desc_lower, merchant)
        if embed_result:
            cat, conf = embed_result
            return CategorizationResult(
                category=cat,
                subcategory=None,
                merchant=merchant,
                confidence=conf,
                method="embedding",
            )

        # 4. LLM fallback
        result = self._llm_categorize(description, merchant)
        if result:
            return result

        return CategorizationResult(
            category="Other",
            subcategory=None,
            merchant=merchant,
            confidence=0.1,
            method="fallback",
        )

    def _extract_merchant(self, description: str, upi_id: Optional[str]) -> str:
        """
        Extract a clean, human-readable merchant name from a transaction description.

        Handles formats:
          UPI*SWIGGY*TXN123          → Swiggy
          UPI/NETFLIX.COM/REF456     → Netflix
          UPI-HOUSE RENT-RAJESH      → House Rent
          NEFT TO AXIS BANK          → Axis Bank
          IMPS TRANSFER TO SAVINGS   → Transfer To Savings
        """
        desc = description.strip()

        # ── UPI*MERCHANT*... (star-separated, most common) ────────────────────
        # Split on * and take the first non-trivial token after "UPI"
        if "*" in desc.upper():
            parts = re.split(r"\*", desc, flags=re.IGNORECASE)
            # Skip the leading "UPI" token
            for part in parts:
                clean = part.strip()
                if clean.upper() in ("UPI", ""):
                    continue
                # Strip trailing transaction IDs / ref numbers
                clean = re.sub(r"\s+(TXN|REF|ID|NO)[A-Z0-9]+.*$", "", clean, flags=re.IGNORECASE)
                clean = re.sub(r"\s+\d{6,}.*$", "", clean)
                clean = clean.strip()
                if len(clean) > 1:
                    return clean.title()

        # ── UPI/... or UPI-... ────────────────────────────────────────────────
        upi_match = re.search(r"UPI[/\-]\s*([^/\-\d][^/\-]{1,40})", desc, re.IGNORECASE)
        if upi_match:
            name = upi_match.group(1).strip()
            # Drop trailing ref numbers
            name = re.sub(r"\s+\d{5,}.*$", "", name).strip()
            if name:
                return name.title()

        # ── Generic: strip noise, take first meaningful segment ───────────────
        cleaned = re.sub(
            r"\b(neft|rtgs|imps|upi|ref|no\.?|id\.?|txn|cr|dr)\b",
            " ",
            desc,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\d{8,}", " ", cleaned)   # strip long ref numbers
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        parts = [p.strip() for p in re.split(r"[/\-|]", cleaned) if len(p.strip()) > 2]
        return parts[0].title() if parts else desc[:40].title()

    def _nlp_categorize(self, description: str, merchant: str) -> Optional[CategorizationResult]:
        query = self._vectorizer.transform([description])
        scores = self._cosine_similarity(query, self._tfidf_matrix).flatten()
        best_idx = int(self._np.argmax(scores))
        best_score = float(scores[best_idx])
        return CategorizationResult(
            category=self._tfidf_labels[best_idx],
            subcategory=None,
            merchant=merchant,
            confidence=best_score,
            method="nlp",
        )

    def _llm_categorize(self, description: str, merchant: str) -> Optional[CategorizationResult]:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return None

        try:
            import anthropic
            if self._llm_client is None:
                self._llm_client = anthropic.Anthropic(api_key=api_key)

            categories_list = ", ".join(CATEGORIES.keys())
            prompt = (
                f"Categorize this Indian bank transaction into exactly one of: {categories_list}\n\n"
                f"Transaction: {description}\n"
                f"Merchant: {merchant}\n\n"
                "Reply with ONLY the category name, nothing else."
            )

            message = self._llm_client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=20,
                messages=[{"role": "user", "content": prompt}],
            )
            category = message.content[0].text.strip()
            if category in CATEGORIES:
                return CategorizationResult(
                    category=category,
                    subcategory=None,
                    merchant=merchant,
                    confidence=0.75,
                    method="llm",
                )
        except Exception:
            pass
        return None


def categorize_transactions(transactions) -> list:
    """Batch categorize a list of Transaction objects in-place."""
    categorizer = TransactionCategorizer()
    for txn in transactions:
        if txn.transaction_type == "credit":
            txn.category = "Income"
            txn.merchant = categorizer._extract_merchant(txn.description, txn.upi_id)
            continue
        result = categorizer.categorize(txn.description, txn.upi_id)
        txn.category = result.category
        txn.merchant = result.merchant
    return transactions
