import csv
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .preprocess import normalize
from .schemas import AspectResult, Language, ModelPrediction

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
CLAUSE = re.compile(
    r"[!?\n;]+|(?<!\d)\.|\.(?!\d)|,|\b(?:but|however|although|yet|amma|lakin|ancaq|но|зато|однако)\b",
    re.IGNORECASE,
)
ASPECT_WORDS = {
    "az": {
        "price": "qiymət* məbləğ* endirim* manat* baha* ucuz* azn",
        "quality": "məhsul* keyfiyyət* parça* şüşə* material* tikiş* qapaq* düymə*",
        "delivery": "çatdırıl* kuryer* bağlama* paket* göndəriş* təhvil*",
        "service": "xidmət* dəstək* dəstəy* operator*",
    },
    "en": {
        "price": "price* discount* cost* amount* checkout bargain expensive cheap overpriced",
        "quality": "quality product* item* fabric* material* hinge* latch* container* handle* lining",
        "delivery": "deliver* courier* shipping shipment* parcel* transit pickup",
        "service": "service support agent* staff",
    },
    "ru": {
        "price": "цен* скидк* сумм* стоимост* касс* дорог*",
        "quality": "качеств* товар* ткан* материал* крышк* корпус* защёлк* подкладк* ручк*",
        "delivery": "достав* курьер* посыл* отправлен* выдач* привез*",
        "service": "поддерж* сервис* оператор* сотрудник*",
    },
}
POSITIVE_WORDS = {
    "az": "əla* yaxşı* münasib* sərfəli* keyfiyyətli* möhkəm* rahat* vaxtında tez nəzakətli* kömək* xoş* düzəltdi bərk",
    "en": "good great excellent perfect fantastic fair reasonable bargain sturdy solid lovely helpful solved quickly quick early ahead timely on_time saved",
    "ru": "хорош* отлич* выгод* разумн* приятн* крепк* прочн* качественн* вовремя быстр* раньше помог* исправил* прекрасн*",
}
NEGATIVE_WORDS = {
    "az": "baha* qüsur* gecik* itir* kobud* cırıl* iliş* sökül* əsassız gec* boşal*",
    "en": "bad terrible expensive overpriced high broke* rip* tear* late lost rude ignor* jam* fray* delayed wobbl* behind_schedule",
    "ru": "завыш* слом* порвал* задерж* опозда* потеря* груб* заклини* располз* шата* дорог*",
}
NEGATION = {
    "az": ("deyil", "yox", "vermədi", "edilmədi", "baxmadı"),
    "en": ("not", "never", "no", "didn't", "wasn't"),
    "ru": ("не", "никогда", "нет"),
}
MOCK_DELAY = {
    "az": r"\bcəmi\b.{0,35}(?:\bhəftə|\biyirmi\b|\b[1-9]\d\s*gün)",
    "en": r"\bonly\b.{0,40}\b(?:behind schedule|late|weeks)\b",
    "ru": r"\bвсего\b.{0,35}\b(?:двадцать|недел|[1-9]\d\s*дн)",
}


def word_pattern(spec: str) -> re.Pattern:
    parts = [
        re.escape(word.rstrip("*")) + (r"\w*" if word.endswith("*") else "")
        for word in spec.split()
    ]
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b")


ASPECT_PATTERNS = {
    lang: {name: word_pattern(spec) for name, spec in aspects.items()}
    for lang, aspects in ASPECT_WORDS.items()
}
POSITIVE = {lang: word_pattern(spec) for lang, spec in POSITIVE_WORDS.items()}
NEGATIVE = {lang: word_pattern(spec) for lang, spec in NEGATIVE_WORDS.items()}


def clause_tone(clause: str, lang: Language) -> str:
    normalized = clause.replace("on time", "on_time").replace("behind schedule", "behind_schedule")
    words = re.findall(r"[\w']+", normalized)
    tones = set()
    for pattern, sign in ((POSITIVE[lang], "positive"), (NEGATIVE[lang], "negative")):
        for index, word in enumerate(words):
            if pattern.fullmatch(word):
                preceding = words[max(0, index - 2):index]
                following = words[index + 1:index + 2] if lang == "az" else []
                negated = any(word in NEGATION[lang] for word in preceding + following)
                tones.add(("negative" if sign == "positive" else "positive") if negated else sign)
    if not tones and any(word in NEGATION[lang] for word in words):
        # Explicit non-response or failure to apply a discount.
        if re.search(r"cavab vermədi|edilmədi|baxmadı|never called|didn't reply|не ответ|не примен|не перезвон", normalized):
            tones.add("negative")
    return combine_tones(tones)


def combine_tones(tones) -> str:
    if "mixed" in tones or {"positive", "negative"} <= set(tones):
        return "mixed"
    return next((tone for tone in ("positive", "negative") if tone in tones), "neutral")


def extract_aspects(text: str, lang: Language) -> tuple[list[AspectResult], bool]:
    mentions = {}
    for clause in CLAUSE.split(text):
        evidence = clause.strip()
        if not evidence:
            continue
        normalized = normalize(evidence)
        tone = clause_tone(normalized, lang)
        for aspect, pattern in ASPECT_PATTERNS[lang].items():
            match = pattern.search(normalized)
            if match:
                # For a long clause, keep a verbatim window around the first aspect cue.
                if len(evidence) > 160:
                    raw_match = pattern.search(evidence.lower())
                    start = max(0, raw_match.start() - 45) if raw_match else 0
                    excerpt = evidence[start:start + 160].strip()
                else:
                    excerpt = evidence
                mentions.setdefault(aspect, []).append((tone, excerpt))

    sarcastic_delay = False
    if "delivery" in mentions and re.search(MOCK_DELAY[lang], normalize(text)):
        if POSITIVE[lang].search(normalize(text)) or re.search(r"thanks|wonderful|sağ olun", normalize(text)):
            sarcastic_delay = True
            # The entire review is an exhibit when the cue and delay span clauses.
            excerpt = text.strip() if len(text.strip()) <= 160 else mentions["delivery"][0][1]
            mentions["delivery"] = [("negative", excerpt)]

    aspects = []
    for aspect, hits in mentions.items():
        tone = combine_tones({label for label, _ in hits})
        excerpt = next((quote for label, quote in hits if label == tone), hits[0][1])
        if tone == "mixed" and not any(label == "mixed" for label, _ in hits):
            polar = [quote for label, quote in hits if label in ("positive", "negative")]
            start = text.find(polar[0])
            end = text.find(polar[-1], start) + len(polar[-1])
            if start < end <= start + 160:
                excerpt = text[start:end]
        aspects.append(AspectResult(aspect=aspect, sentiment=tone, evidence=excerpt))
    return aspects, sarcastic_delay


class ClassicModel:
    def __init__(self, train_path: Path = ROOT / "data/train_classic.csv"):
        with train_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.pipeline = make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(2, 5), preprocessor=normalize),
            LogisticRegression(class_weight="balanced", random_state=SEED, max_iter=800),
        )
        self.pipeline.fit([row["text"] for row in rows], [row["overall"] for row in rows])

    def predict(self, text: str, lang: Language) -> ModelPrediction:
        probabilities = self.pipeline.predict_proba([text])[0]
        by_label = dict(zip(self.pipeline.classes_, map(float, probabilities), strict=True))
        overall = max(by_label, key=by_label.get)
        aspects, sarcastic_delay = extract_aspects(text, lang)
        aspect_tone = combine_tones({item.sentiment for item in aspects})
        if aspect_tone == "mixed" or (sarcastic_delay and aspect_tone == "negative"):
            overall = aspect_tone
        return ModelPrediction(overall=overall, aspects=aspects, confidence=by_label[overall])
