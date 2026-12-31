"""Build synthetic training, development, and demo data without touching labeled tests."""

import argparse
import csv
from itertools import product
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
LANGUAGES = ("az", "en", "ru")
LABELS = ("positive", "neutral", "negative", "mixed")
ASPECTS = ("price", "quality", "delivery", "service")
FIELDS = ("id", "text", "lang", "overall", *ASPECTS)

# Each row contains positive, neutral, and negative phrasings for one aspect.
TRAIN = {
    "az": [
        ("Qiymət münasib idi|Endirim sərfəli oldu", "Sifarişin qiyməti 24 manatdır|Qiymət qəbzdə yazılıb", "Qiymət çox bahadır|Endirim tətbiq edilmədi"),
        ("Məhsul keyfiyyətlidir|Parça möhkəm və rahatdır", "Məhsul plastikdən hazırlanıb|Modelin rəngi göydür", "Məhsul qüsurlu çıxdı|Parça ilk yuyulmada cırıldı"),
        ("Çatdırılma vaxtında oldu|Kuryer paketi tez gətirdi", "Çatdırılma bazar ertəsi oldu|Paket filialdan götürüldü", "Çatdırılma gecikdi|Kuryer sifarişi itirdi"),
        ("Müştəri xidməti kömək etdi|Dəstək problemi həll etdi", "Dəstəyə e-poçt yazdım|Xidmət nömrəsi qəbzdədir", "Xidmət kobud idi|Dəstək heç cavab vermədi"),
    ],
    "en": [
        ("The price was fair|The discount saved me money", "The price was twelve pounds|The receipt shows the price", "The price was too high|The discount was never applied"),
        ("The product feels sturdy|The fabric is excellent", "The item is made of metal|The material is cotton", "The product broke on first use|The fabric ripped"),
        ("Delivery arrived right on time|The courier brought it quickly", "Delivery was on Tuesday|I collected the parcel at the depot", "Delivery was late|The courier lost my parcel"),
        ("Customer service was helpful|Support sorted it out", "I contacted support by email|The service number is on the receipt", "Support ignored me|Customer service was rude"),
    ],
    "ru": [
        ("Цена вполне разумная|Хорошая скидка", "Цена указана в чеке|Цена составляет 700 рублей", "Цена завышена|Скидку не применили"),
        ("Товар прочный и качественный|Ткань приятная и крепкая", "Товар сделан из металла|Материал указан на этикетке", "Товар сломался в первый день|Ткань порвалась"),
        ("Доставка пришла вовремя|Курьер приехал быстро", "Доставка была в среду|Посылку забрали из пункта выдачи", "Доставка задержалась|Курьер потерял посылку"),
        ("Поддержка помогла|Сервис быстро решил вопрос", "Написал в поддержку по почте|Номер службы поддержки указан на чеке", "Поддержка не ответила|Сервис был грубым"),
    ],
}
CONNECTOR = {"az": ", amma ", "en": ", but ", "ru": ", но "}

# Independent development wording. These examples may be used for tuning.
DEV = {
    "az": [
        ("Belə keyfiyyətə bu məbləğ çox sərfəlidir", "positive", {"price": "positive"}),
        ("Qapaq bərk oturur, material da xoşuma gəldi", "positive", {"quality": "positive"}),
        ("Bağlamanı söz verdikləri saatda təhvil aldım", "positive", {"delivery": "positive"}),
        ("Operator ünvanı bir zənglə düzəltdi", "positive", {"service": "positive"}),
        ("Qaimədə yekun məbləğ 38 AZN göstərilib", "neutral", {"price": "neutral"}),
        ("Qab şüşədəndir və çəkisi 300 qramdır", "neutral", {"quality": "neutral"}),
        ("Təhvil məntəqəsi metro stansiyasının yanındadır", "neutral", {"delivery": "neutral"}),
        ("Operator sifariş nömrəsini soruşdu", "neutral", {"service": "neutral"}),
        ("Kassada məbləğ əsassız yerə ikiqat oldu", "negative", {"price": "negative"}),
        ("Düymə ilk basanda ilişib qaldı", "negative", {"quality": "negative"}),
        ("Çox sağ olun, bağlama cəmi iyirmi günə çatdı!", "negative", {"delivery": "negative"}),
        ("Operator sözümü kəsib telefonu bağladı", "negative", {"service": "negative"}),
        ("Məbləğ münasibdir, ancaq tikişlər sökülür", "mixed", {"price": "positive", "quality": "negative"}),
        ("Kuryer tez gəldi, dəstək mesajıma isə baxmadı", "mixed", {"delivery": "positive", "service": "negative"}),
        ("Qapaq yaxşı oturur, amma sap boşalır", "mixed", {"quality": "mixed"}),
        ("Dəstək nəzakətli idi, lakin göndəriş bir həftə yolda qaldı", "mixed", {"service": "positive", "delivery": "negative"}),
    ],
    "en": [
        ("For this amount I got a real bargain", "positive", {"price": "positive"}),
        ("The hinges are solid and the finish is lovely", "positive", {"quality": "positive"}),
        ("My parcel turned up a day ahead of schedule", "positive", {"delivery": "positive"}),
        ("The agent corrected my address in one call", "positive", {"service": "positive"}),
        ("The checkout total was twenty-nine dollars", "neutral", {"price": "neutral"}),
        ("The container is glass and weighs 300 grams", "neutral", {"quality": "neutral"}),
        ("The pickup point is next to the station", "neutral", {"delivery": "neutral"}),
        ("The agent asked for the order number", "neutral", {"service": "neutral"}),
        ("They doubled the amount at checkout without a reason", "negative", {"price": "negative"}),
        ("The latch jammed the first time I closed it", "negative", {"quality": "negative"}),
        ("Wonderful delivery, only twenty days behind schedule!", "negative", {"delivery": "negative"}),
        ("The agent cut me off and hung up", "negative", {"service": "negative"}),
        ("The total was reasonable, although the lining is fraying", "mixed", {"price": "positive", "quality": "negative"}),
        ("The parcel came early, yet the agent never called back", "mixed", {"delivery": "positive", "service": "negative"}),
        ("The latch is solid, but the handle wobbles", "mixed", {"quality": "mixed"}),
        ("Helpful staff, though the shipment sat in transit for a week", "mixed", {"service": "positive", "delivery": "negative"}),
    ],
    "ru": [
        ("За такую сумму покупка очень выгодная", "positive", {"price": "positive"}),
        ("Крышка плотно садится, покрытие приятное", "positive", {"quality": "positive"}),
        ("Привезли посылку на день раньше срока", "positive", {"delivery": "positive"}),
        ("Оператор исправил адрес за один звонок", "positive", {"service": "positive"}),
        ("Итоговая сумма в квитанции составляет 840 рублей", "neutral", {"price": "neutral"}),
        ("Корпус стеклянный, вес 300 граммов", "neutral", {"quality": "neutral"}),
        ("Пункт выдачи находится у метро", "neutral", {"delivery": "neutral"}),
        ("Оператор спросил номер заказа", "neutral", {"service": "neutral"}),
        ("На кассе без причины удвоили сумму", "negative", {"price": "negative"}),
        ("Защёлку заклинило при первом закрытии", "negative", {"quality": "negative"}),
        ("Прекрасная доставка, опоздали всего на двадцать дней!", "negative", {"delivery": "negative"}),
        ("Оператор меня перебил и бросил трубку", "negative", {"service": "negative"}),
        ("Сумма небольшая, зато подкладка уже расползается", "mixed", {"price": "positive", "quality": "negative"}),
        ("Посылка пришла раньше срока, но оператор не перезвонил", "mixed", {"delivery": "positive", "service": "negative"}),
        ("Защёлка крепкая, но ручка шатается", "mixed", {"quality": "mixed"}),
        ("Сотрудник помог, хотя отправление шло целую неделю", "mixed", {"service": "positive", "delivery": "negative"}),
    ],
}

DEMO = {
    "az": ("{n} nömrəli sifarişin çatdırılması vaxtında oldu.", "{n} nömrəli sifarişin qiyməti bahadır.", "{n} nömrəli sifariş dünən gəldi.", "{n} nömrəli sifarişin məhsulu əladır, amma dəstək cavab vermədi."),
    "en": ("The courier was right on time for order {n}.", "Order {n} was overpriced.", "Order {n} arrived yesterday.", "The item in order {n} is excellent, but support ignored me."),
    "ru": ("Курьер доставил заказ {n} точно по графику.", "Заказ {n} вышел слишком дорогим.", "Заказ {n} прибыл вчера.", "Товар из заказа {n} хороший, но служба поддержки молчит."),
}


def training_rows():
    for lang, groups in TRAIN.items():
        phrases = {}
        for aspect, options in zip(ASPECTS, groups, strict=True):
            for label, group in zip(LABELS[:3], options, strict=True):
                phrases[aspect, label] = group.split("|")
                for phrase in phrases[aspect, label]:
                    yield {"text": phrase + ".", "lang": lang, "overall": label, aspect: label}
        for first, second in product(ASPECTS, repeat=2):
            for good, bad in product(phrases[first, "positive"], phrases[second, "negative"]):
                aspects = {first: "positive", second: "negative"}
                if first == second:
                    aspects[first] = "mixed"
                yield {
                    "text": good + CONNECTOR[lang] + bad[0].lower() + bad[1:] + ".",
                    "lang": lang,
                    "overall": "mixed",
                    **aspects,
                }


def write_rows(path, fields, rows, prefix):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        count = 0
        for count, row in enumerate(rows, start=1):
            writer.writerow({"id": f"{prefix}-{count:03}", **row})
    print(f"{path.name}: {count} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data")
    directory = parser.parse_args().out_dir
    directory.mkdir(parents=True, exist_ok=True)
    rows = list(training_rows())
    Random(SEED).shuffle(rows)
    write_rows(directory / "train_classic.csv", FIELDS, rows, "train")
    dev = (
        {"text": text, "lang": lang, "overall": label, **aspects}
        for lang, reviews in DEV.items()
        for text, label, aspects in reviews
    )
    write_rows(directory / "dev_labeled.csv", FIELDS, dev, "dev")
    demo = (
        {"text": DEMO[LANGUAGES[i % 3]][i % 4].format(n=i + 1), "lang": LANGUAGES[i % 3]}
        for i in range(500)
    )
    write_rows(directory / "sample_batch_500.csv", ("id", "text", "lang"), demo, "demo")
    test_path = directory / "test_labeled.csv"
    if not test_path.exists():
        slots = (
            {"lang": lang, "target_overall": label}
            for lang, label, _ in product(LANGUAGES, LABELS, range(6))
        )
        write_rows(test_path, (*FIELDS, "target_overall"), slots, "test")
    else:
        print(f"{test_path.name}: existing file preserved")


if __name__ == "__main__":
    main()
