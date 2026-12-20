"""Поиск возможных цен в репликах покупателя. Запуск проверки: python3 solution/price_parser.py"""

import csv
import json
import re
from pathlib import Path

_PLACEHOLDER = re.compile(r"<[^>]+>|\\u[\da-fA-F]{4}")
_PRICE = re.compile(
    r"\d+(?:[.,]\d+|[ \xa0]\d{3}\b)*"
    r"(?:[ \xa0]*(?:"
    r"(?:тыс(?:яч[аиу]?)?|млн|миллион(?:а|ов)?|тыщ|лям(?:а|ов)?|мил|мл|т|м|кк?|k|тр|тыр)"
    r"(?:\.?[ \xa0]*(?:руб(?:лей|ля)?|р|₽))?"
    r"|руб(?:лей|ля)?|р|₽|\$|€"
    r")(?![а-яa-z]))?",
    re.IGNORECASE,
)


_NUMBER = r"\d+(?:[.,'’]\d+|[ \xa0]\d{3}(?!\d))*"
_MILLION = r"(?:миллион(?:а|ов)?|мильон|млн|мил|мл|лям(?:а|ов)?|м)"
_THOUSAND = r"(?:тыс(?:яч[аиу]?)?|тыщ|тысч|тиш|тис|тыр|тр|т|кк?|k)"
_CURRENCY = r"(?:руб(?:лей|ля|ль)?|р|рэ|лур|₽|\$|€)"
_UNIT = rf"(?:(?:{_MILLION}|{_THOUSAND})(?:\.? *{_CURRENCY})?|{_CURRENCY})(?!\w)"
_PERIOD = r"(?: *[/] *| +в +)(?:месяц|мес|сутки|час|день)\b"
_WORDS = (
    r"один|одна|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|"
    r"семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|"
    r"шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|"
    r"пятьсот|шестьсот|семьсот|восемьсот|девятьсот|двухсот|тр[её]хсот|"
    r"полтора|полмиллиона|миллион(?:а|ов)?|мильон|тысяч[аиу]?|лям(?:а|ов)?|"
    r"сотку|полтинник|десятку|косарь"
)
_WORD = rf"(?:{_WORDS})\b"
_SPELLED = re.compile(rf"\b{_WORD}(?: +{_WORD})*(?: +{_CURRENCY}\b)?", re.IGNORECASE)
_SMALL = re.compile(
    r"один|одна|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять", re.IGNORECASE
)
_OFFER = re.compile(r"\b(?:за|до|дам|предлагаю|максимум|бюджет|могу|на) *$", re.IGNORECASE)
_AMOUNT = re.compile(rf"({_NUMBER})(?: *{_UNIT})?", re.IGNORECASE)
_ABBREVIATION = re.compile(r"(?:руб|млн|тыс|тр|[тр])$|\d+[.]\d{3}$", re.IGNORECASE)
_EXTENSIONS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        rf"{_NUMBER}[. ]*{_MILLION}[. ]*\d{{1,3}}(?!\d)(?: *{_THOUSAND}\b)?",
        rf"\b(?:тысяч[аиу]?|тыс\.?|миллион(?:а|ов)?|лям) +(?:за +)?{_NUMBER}",
        rf"{_NUMBER}(?: *{_UNIT})?(?:{_PERIOD}| *\+ *(?:ку|коммуналка|сч[её]тчики)\b)",
        rf"{_NUMBER} *[+–-] *{_NUMBER} *{_UNIT}",
        r"\d+[.,]\d+ *[–-] *\d+[.,]\d+|\d+(?:[.,]\d+)? *\+ *\d{3,}",
        r"\d+ть\b",
    )
]


def _fragment_spans(text):
    # Сохраняем старые границы и добавляем альтернативы для неоднозначных записей.
    # Сравниваем позиции, чтобы не потерять повторные предложения одной цены.
    original = {match.start(): match.end() for match in _PRICE.finditer(text)}
    spans = set(original.items())
    for match in _AMOUNT.finditer(text):
        if match.end() > original.get(match.start(), -1):
            spans.add(match.span())
        if text.startswith(".", match.end()) and _ABBREVIATION.search(match[0]):
            spans.add((match.start(), match.end() + 1))
        if " " in match[1] and match[0].endswith((" т", " м")):
            spans.add(match.span(1))
    for match in _SPELLED.finditer(text):
        if re.search(r"\d\s*$", text[: match.start()]):
            continue
        # Одиночные «один», «два» и т. п. часто обозначают количество.
        if _SMALL.fullmatch(match[0]) and text.strip(" .!?") != match[0]:
            if not _OFFER.search(text[: match.start()]):
                continue
        spans.add(match.span())
    for pattern in _EXTENSIONS:
        spans.update(match.span() for match in pattern.finditer(text))
    return sorted(spans)


def clean_text(text):
    return _PLACEHOLDER.sub(" ", text)


def candidate_spans(text, *, legacy=False):
    """Границы кандидатов в clean_text(text), с отдельными позициями для повторов."""
    if legacy:
        # В первом ML-эксперименте регулярка применялась после замены маркеров.
        for match in _PRICE.finditer(clean_text(text)):
            yield match.span()
        return
    offset = 0
    for fragment in _PLACEHOLDER.split(text):
        for start, end in _fragment_spans(fragment):
            yield offset + start, offset + end
        offset += len(fragment) + 1


def extract_candidates(payload):
    """Принимает JSON из CSV или список сообщений. Возвращает строки в порядке упоминания."""
    if isinstance(payload, str):
        payload = json.loads(payload)
    candidates = []
    for message in payload:
        if message["side"]:
            continue
        # Не учитываем цифры из <PERSON_NAME-#1> и экранированных эмодзи.
        text = clean_text(message["text"])
        candidates.extend(text[a:b] for a, b in candidate_spans(message["text"]))
    return candidates


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data" / "val.csv"
    hits = total = 0
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["target"] != "NONE":
                total += 1
                hits += row["target"] in extract_candidates(row["payload"])
    print(f"Эталонная цена среди кандидатов: {hits}/{total} ({hits / total:.2%})")
