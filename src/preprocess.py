import re
import unicodedata

from .schemas import Language

AZ_LOWER = str.maketrans({"I": "ı", "İ": "i"})
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
AZ_CUES = set(
    "bu çox bir və amma lakin məhsul qiymət keyfiyyət çatdırılma xidmət "
    "sifariş yaxşı pis əla bəyəndim ucuz baha gec tez gəldi rahat mən üçün "
    "yoxdur deyil var kuryer məsləhət normaldır salam teşekkür təşəkkür "
    "endirim yaxşıdır pisdir əladır razı oldum aldım".split()
)
EN_CUES = set(
    "the a an and but however it is was were my in on with not very good great "
    "bad excellent perfect arrived parcel shipping delivery product price quality "
    "service support order refund thanks expensive cheap late fast received "
    "love loved works stopped terrible fine broken friendly would recommend okay".split()
)
AZ_MARKS = set("əıİğşçöüƏĞŞÇÖÜ")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    if AZ_MARKS.intersection(text):
        text = text.translate(AZ_LOWER)
    return " ".join(text.lower().split())


def detect_language(text: str) -> Language | None:
    letters = [char for char in unicodedata.normalize("NFC", text) if char.isalpha()]
    if not letters:
        return None
    cyrillic = sum("CYRILLIC" in unicodedata.name(char, "") for char in letters)
    if cyrillic >= 2 and cyrillic / len(letters) >= 0.55:
        # A script-based guess for the supported language set.
        if any(char.lower() in "іїєґўђљњћџ" for char in letters):
            return None
        return "ru"
    if cyrillic or any("LATIN" not in unicodedata.name(char, "") for char in letters):
        return None
    words = set(WORD.findall(normalize(text)))
    az = len(words & AZ_CUES) + 2 * any(char in "əıƏİğĞ" for char in letters)
    az += bool(set(letters) & AZ_MARKS)
    en = len(words & EN_CUES)
    if az > en:
        return "az"
    if en > az:
        return "en"
    return None
