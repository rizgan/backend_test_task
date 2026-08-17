"""Сопоставление должностей с классификатором.

Гибридное entity resolution:
нормализация → lexical expansion → exact/alias → fuzzy → family evidence → decision.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz

from knowledge import (
    ALIASES,
    ANCHORS,
    FAMILIES,
    LEXICAL_EXPANSIONS,
    NEGATIVE_PROFESSIONS,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
NO_MATCH = "НЕТ СООТВЕТСТВИЯ"

# Confidence отражает силу основания, не вероятность.
CONF_EXACT_CANONICAL = 1.00
CONF_EXACT_STRONG_ALIAS = 0.98
CONF_EXACT_DOMAIN_ALIAS = 0.95
CONF_FOREIGN_REJECT = 0.93
CONF_AMBIGUOUS_FAMILY = 0.42
CONF_UNCLEAR = 0.50

FUZZY_AUTO_SCORE = 86.0
FUZZY_MIN_SCORE = 72.0
FUZZY_MIN_GAP = 8.0
FUZZY_STRONG = 88.0
ANCHOR_FUZZ = 82.0
NEGATIVE_FUZZ = 86.0
DISC_FUZZ = 78.0
SHORT_FUZZY_MAX_CHARS = 6
SHORT_FUZZY_CONF_CAP = 0.80


@dataclass
class ClassifierEntry:
    code: str
    name: str
    normalized: str


@dataclass
class Decision:
    code: str
    name: str
    confidence: float
    needs_review: bool
    reason: str


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def normalize(text: str) -> str:
    """Удаляет только гарантированно незначимое. Discriminators не трогаем."""
    text = (text or "").replace("\u00a0", " ").strip().lower()
    text = text.replace("ё", "е")
    text = re.sub(r'\b(ооо|ао|зао|пао|ип)\s*["«][^"»]*["»]', " ", text)
    text = re.sub(r"\b(ооо|ао|зао|пао|ип)\s+\S+", " ", text)
    text = re.sub(r"\d+\s*-?\s*разряд\w*", " ", text)
    text = re.sub(r"\d+\s*-?\s*категор\w*", " ", text)
    text = re.sub(r"\(\s*(вахта|совм\.?|осн\.?)\s*\)", " ", text)
    text = re.sub(r"\b(вахта|совм|осн)\b", " ", text)
    text = text.replace("—", " ").replace("–", " ")
    text = re.sub(r"[\"«»“”'`]", " ", text)
    text = re.sub(r"[()\[\].,;:/\\|+*]+", " ", text)
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def lexical_expand(text: str) -> str:
    tokens = text.split()
    mapping = dict(LEXICAL_EXPANSIONS)
    keys = sorted(mapping, key=len, reverse=True)
    out: list[str] = []
    for tok in tokens:
        replaced = False
        for key in keys:
            if tok == key:
                out.append(mapping[key])
                replaced = True
                break
        if not replaced:
            out.append(tok)
    return " ".join(out)


def prepare(text: str, use_lexical: bool) -> str:
    norm = normalize(text)
    return lexical_expand(norm) if use_lexical else norm


def tokens(text: str) -> list[str]:
    return [t for t in text.split() if t]


def string_score(a: str, b: str) -> float:
    """Взвешенная комбинация, не max(). token_set_ratio не используем."""
    if not a or not b:
        return 0.0
    ratio = fuzz.ratio(a, b)
    token_sort = fuzz.token_sort_ratio(a, b)
    return 0.62 * ratio + 0.38 * token_sort


def _token_matches_term(tok: str, term: str, threshold: float) -> bool:
    """Сопоставление по токену, без infix/partial_ratio.

    Иначе «водитель» срабатывает внутри «делопроизводитель»,
    а «мастер» — на «материального».
    """
    if not tok or not term:
        return False
    if tok == term:
        return True
    if len(term) <= 3:
        return tok == term
    if tok.startswith(term):
        return True
    if len(tok) >= 5 and term.startswith(tok) and len(term) - len(tok) <= 4:
        return True
    if abs(len(tok) - len(term)) <= 3 and fuzz.ratio(term, tok) >= threshold:
        return True
    return False


def _term_in_text(text: str, term: str, threshold: float) -> bool:
    term = term.replace("ё", "е").lower()
    if not term:
        return False
    parts = term.split()
    tks = tokens(text)
    if len(parts) == 1:
        return any(_token_matches_term(tok, term, threshold) for tok in tks)
    return fuzz.token_sort_ratio(term, text) >= threshold or fuzz.ratio(term, text) >= threshold


def has_any_term(text: str, terms: list[str], threshold: float = DISC_FUZZ) -> bool:
    return any(_term_in_text(text, term, threshold) for term in terms)


def has_anchor(text: str, code: str) -> bool:
    stems = ANCHORS.get(code, [])
    return has_any_term(text, stems, threshold=ANCHOR_FUZZ)


def has_any_anchor(text: str) -> bool:
    return any(has_anchor(text, code) for code in ANCHORS)


def foreign_profession(text: str) -> bool:
    if not has_any_term(text, NEGATIVE_PROFESSIONS, threshold=NEGATIVE_FUZZ):
        return False
    # «охранник» не должен срабатывать на «инженер по охране труда»
    if has_any_anchor(text):
        return False
    return True


def family_eligible(text: str, family: dict) -> list[str]:
    eligible: list[str] = []
    contradictions = family.get("contradictions") or {}
    discriminators: dict[str, list[str]] = family.get("discriminators") or {}
    for code in family["members"]:
        if has_any_term(text, contradictions.get(code, [])):
            continue
        pos = discriminators.get(code, [])
        if pos:
            if has_any_term(text, pos):
                eligible.append(code)
        else:
            # Нет положительного discriminator (геодезист без «инженер»).
            eligible.append(code)
    return eligible


def family_anchor_hit(text: str, family: dict) -> bool:
    return has_any_term(text, family.get("shared_anchors") or [], threshold=ANCHOR_FUZZ)


def apply_families(text: str, ranked: list[tuple[str, float]]) -> tuple[str | None, str | None]:
    """Возвращает (forced_code | None, block_reason | None).

    block_reason='ambiguous' — семейство узнано, дочерний класс выбрать нельзя.
    """
    if not ranked:
        return None, None
    for family in FAMILIES:
        if not family.get("requires_discriminator"):
            continue
        members = set(family["members"])
        if not family_anchor_hit(text, family):
            continue
        eligible = family_eligible(text, family)
        if not eligible:
            return None, "ambiguous"
        family_ranked = [(c, s) for c, s in ranked if c in members]
        if not family_ranked:
            continue
        top_family = family_ranked[0][0]
        if top_family not in eligible:
            eligible_ranked = [(c, s) for c, s in ranked if c in eligible]
            if not eligible_ranked:
                return None, "ambiguous"
            return eligible_ranked[0][0], None
        if len(eligible) == 1:
            return top_family, None
    return None, None


def load_classifier(use_lexical: bool) -> list[ClassifierEntry]:
    rows = load_csv(DATA / "classifier.csv")
    entries = []
    for row in rows:
        name = row["Наименование должности по классификатору"]
        entries.append(
            ClassifierEntry(
                code=row["Код"],
                name=name,
                normalized=prepare(name, use_lexical),
            )
        )
    return entries


def alias_index(use_lexical: bool) -> dict[str, list[tuple[str, str]]]:
    """normalized alias -> [(code, kind), ...]"""
    index: dict[str, list[tuple[str, str]]] = {}
    for alias, code, kind in ALIASES:
        key = prepare(alias, use_lexical)
        index.setdefault(key, []).append((code, kind))
    return index


def aliases_for_code(code: str, use_lexical: bool) -> list[str]:
    out = []
    for alias, alias_code, _kind in ALIASES:
        if alias_code == code:
            out.append(prepare(alias, use_lexical))
    return out


def class_strings(entry: ClassifierEntry, use_aliases: bool, use_lexical: bool) -> list[str]:
    values = [entry.normalized]
    if use_aliases:
        values.extend(aliases_for_code(entry.code, use_lexical))
    # уникальные, сохраняя порядок
    seen: set[str] = set()
    uniq = []
    for v in values:
        if v and v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def score_classes(
    text: str,
    classifier: list[ClassifierEntry],
    use_aliases: bool,
    use_lexical: bool,
) -> list[tuple[str, float]]:
    scored: list[tuple[str, float]] = []
    for entry in classifier:
        best = 0.0
        for candidate in class_strings(entry, use_aliases, use_lexical):
            best = max(best, string_score(text, candidate))
        scored.append((entry.code, best))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def names_by_code(classifier: list[ClassifierEntry]) -> dict[str, str]:
    return {e.code: e.name for e in classifier}


def fuzzy_confidence(score: float, gap: float, review: bool) -> float:
    base = min(0.96, 0.55 + score / 100.0 * 0.40)
    if gap >= 15:
        base += 0.02
    elif gap < FUZZY_MIN_GAP:
        base -= 0.08
    if review:
        base = min(base, 0.78)
    return round(max(0.35, min(0.96, base)), 2)


def is_short_query(text: str) -> bool:
    return len(text.replace(" ", "")) <= SHORT_FUZZY_MAX_CHARS


def with_short_uncertainty(decision: Decision, text: str) -> Decision:
    """Короткая испорченная строка: код можно угадать, но основания мало."""
    if decision.code == NO_MATCH or not is_short_query(text):
        return decision
    return Decision(
        decision.code,
        decision.name,
        min(decision.confidence, SHORT_FUZZY_CONF_CAP),
        True,
        decision.reason,
    )


class Matcher:
    def __init__(
        self,
        use_lexical: bool = True,
        use_aliases: bool = True,
        use_families: bool = True,
        use_abstain: bool = True,
    ) -> None:
        self.use_lexical = use_lexical
        self.use_aliases = use_aliases
        self.use_families = use_families
        self.use_abstain = use_abstain
        self.classifier = load_classifier(use_lexical)
        self.alias_map = alias_index(use_lexical) if use_aliases else {}
        self.canonical = {e.normalized: e for e in self.classifier}
        self.names = names_by_code(self.classifier)

    def match(self, raw_title: str) -> Decision:
        text = prepare(raw_title, self.use_lexical)
        if not text:
            return Decision(NO_MATCH, "", CONF_UNCLEAR, True, "unclear")

        exact = self._exact(text)
        if exact:
            return exact

        ranked = score_classes(text, self.classifier, self.use_aliases, self.use_lexical)
        return self._from_fuzzy(text, ranked)

    def _exact(self, text: str) -> Decision | None:
        entry = self.canonical.get(text)
        if entry:
            return Decision(entry.code, entry.name, CONF_EXACT_CANONICAL, False, "exact_canonical")
        if not self.use_aliases:
            return None
        hits = self.alias_map.get(text)
        if not hits:
            return None
        code, kind = hits[0]
        conf = CONF_EXACT_DOMAIN_ALIAS if kind == "domain" else CONF_EXACT_STRONG_ALIAS
        return Decision(code, self.names[code], conf, False, f"exact_{kind}_alias")

    def _from_fuzzy(self, text: str, ranked: list[tuple[str, float]]) -> Decision:
        if not ranked:
            return Decision(NO_MATCH, "", CONF_UNCLEAR, True, "unclear")

        forced, block = (None, None)
        if self.use_families:
            forced, block = apply_families(text, ranked)

        if self.use_abstain and block == "ambiguous":
            return Decision(NO_MATCH, "", CONF_AMBIGUOUS_FAMILY, True, "ambiguous_family")

        code, score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if forced:
            forced_score = dict(ranked).get(forced, 0.0)
            code, score = forced, forced_score
            others = [s for c, s in ranked if c != forced]
            second = others[0] if others else 0.0
        gap = score - second

        if not self.use_abstain:
            name = self.names.get(code, "")
            review = score < FUZZY_AUTO_SCORE or gap < FUZZY_MIN_GAP
            return Decision(code, name, fuzzy_confidence(score, gap, review), review, "fuzzy")

        if foreign_profession(text):
            return Decision(NO_MATCH, "", CONF_FOREIGN_REJECT, False, "foreign")

        if score < FUZZY_MIN_SCORE:
            if foreign_profession(text):
                return Decision(NO_MATCH, "", CONF_FOREIGN_REJECT, False, "foreign")
            # Уникальный discriminator семейства — достаточное evidence, даже если
            # лишние слова («грузового автомобиля самосвала») занижают fuzzy.
            if forced and has_anchor(text, code):
                decision = Decision(
                    code,
                    self.names[code],
                    fuzzy_confidence(score, gap, True),
                    True,
                    "fuzzy",
                )
                return with_short_uncertainty(decision, text)
            return Decision(NO_MATCH, "", CONF_UNCLEAR, True, "unclear")

        if not has_anchor(text, code):
            if foreign_profession(text):
                return Decision(NO_MATCH, "", CONF_FOREIGN_REJECT, False, "foreign")
            # Сильный fuzzy к канону/alias — достаточное строковое основание.
            if score >= FUZZY_STRONG and gap >= FUZZY_MIN_GAP:
                review = score < FUZZY_AUTO_SCORE
                decision = Decision(
                    code,
                    self.names[code],
                    fuzzy_confidence(score, gap, review),
                    review,
                    "fuzzy",
                )
                return with_short_uncertainty(decision, text)
            return Decision(NO_MATCH, "", CONF_UNCLEAR, True, "unclear")

        review = gap < FUZZY_MIN_GAP or score < FUZZY_AUTO_SCORE
        decision = Decision(
            code,
            self.names[code],
            fuzzy_confidence(score, gap, review),
            review,
            "fuzzy",
        )
        return with_short_uncertainty(decision, text)


def write_results(rows: list[dict[str, str]], path: Path) -> None:
    fields = [
        "id",
        "исходное наименование",
        "код",
        "наименование по классификатору",
        "уверенность",
        "требует проверки",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def match_all(matcher: Matcher, source: Path) -> list[dict[str, str]]:
    output = []
    for row in load_csv(source):
        decision = matcher.match(row["Исходное наименование должности"])
        output.append(
            {
                "id": row["id"],
                "исходное наименование": row["Исходное наименование должности"],
                "код": decision.code,
                "наименование по классификатору": decision.name,
                "уверенность": f"{decision.confidence:.2f}",
                "требует проверки": "да" if decision.needs_review else "нет",
            }
        )
    return output


def gold_code(row: dict[str, str]) -> str:
    code = (row.get("Правильный код") or "").strip()
    return code if code else NO_MATCH


def evaluate(matcher: Matcher) -> dict:
    labeled = load_csv(DATA / "labeled_sample.csv")
    stats = {
        "n": 0,
        "correct": 0,
        "auto": 0,
        "auto_correct": 0,
        "review": 0,
        "wrong_match": 0,
        "wrong_reject": 0,
        "ambiguous_review": 0,
        "correct_auto_match": 0,
        "correct_auto_reject": 0,
        "reviews": [],
        "errors": [],
    }
    for row in labeled:
        stats["n"] += 1
        gold = gold_code(row)
        title = row["Исходное наименование должности"]
        decision = matcher.match(title)
        ok = decision.code == gold
        if ok:
            stats["correct"] += 1
        if decision.needs_review:
            stats["review"] += 1
            stats["ambiguous_review"] += 1
            stats["reviews"].append(
                {
                    "id": row["id"],
                    "title": title,
                    "gold": gold,
                    "pred": decision.code,
                    "conf": decision.confidence,
                    "reason": decision.reason,
                }
            )
        else:
            stats["auto"] += 1
            if ok:
                stats["auto_correct"] += 1
                if gold == NO_MATCH:
                    stats["correct_auto_reject"] += 1
                else:
                    stats["correct_auto_match"] += 1
        if not ok:
            if decision.code == NO_MATCH and gold != NO_MATCH:
                stats["wrong_reject"] += 1
            elif decision.code != NO_MATCH:
                stats["wrong_match"] += 1
            stats["errors"].append(
                {
                    "id": row["id"],
                    "title": title,
                    "gold": gold,
                    "pred": decision.code,
                    "conf": decision.confidence,
                    "review": decision.needs_review,
                    "reason": decision.reason,
                }
            )
    n = stats["n"] or 1
    auto = stats["auto"] or 1
    stats["accuracy"] = stats["correct"] / n
    stats["auto_accuracy"] = stats["auto_correct"] / auto
    stats["review_rate"] = stats["review"] / n
    stats["coverage"] = stats["auto"] / n
    return stats


def print_eval(title: str, stats: dict, show_errors: bool = False) -> None:
    print(f"\n{title}")
    print(f"  overall accuracy     {stats['accuracy']:.1%}  ({stats['correct']}/{stats['n']})")
    print(f"  auto-accept accuracy {stats['auto_accuracy']:.1%}  ({stats['auto_correct']}/{stats['auto']})")
    print(f"  review rate          {stats['review_rate']:.1%}")
    print(f"  coverage             {stats['coverage']:.1%}")
    print("  taxonomy:")
    print(f"    correct_auto_match  {stats['correct_auto_match']}")
    print(f"    correct_auto_reject {stats['correct_auto_reject']}")
    print(f"    wrong_match         {stats['wrong_match']}")
    print(f"    wrong_reject        {stats['wrong_reject']}")
    print(f"    review              {stats['ambiguous_review']}")
    if show_errors and stats["reviews"]:
        print("  review cases:")
        for err in stats["reviews"]:
            print(
                f"    id={err['id']}: {err['title']!r}  gold={err['gold']} "
                f"pred={err['pred']} conf={err['conf']:.2f} ({err['reason']})"
            )
    if show_errors and stats["errors"]:
        print("  errors:")
        for err in stats["errors"]:
            print(
                f"    id={err['id']}: {err['title']!r}  gold={err['gold']} "
                f"pred={err['pred']} conf={err['conf']:.2f} review={err['review']} ({err['reason']})"
            )


def run_ablation() -> None:
    stages = [
        ("baseline fuzzy", dict(use_lexical=False, use_aliases=False, use_families=False, use_abstain=False)),
        ("+ lexical/class aliases", dict(use_lexical=True, use_aliases=True, use_families=False, use_abstain=False)),
        ("+ family discriminators", dict(use_lexical=True, use_aliases=True, use_families=True, use_abstain=False)),
        ("+ abstain/review logic", dict(use_lexical=True, use_aliases=True, use_families=True, use_abstain=True)),
    ]
    print("Ablation on labeled_sample.csv")
    for name, kwargs in stages:
        stats = evaluate(Matcher(**kwargs))
        print_eval(name, stats, show_errors=(name.startswith("+")))
    print_eval("full (errors)", evaluate(Matcher()), show_errors=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Сопоставление должностей с классификатором")
    parser.add_argument("--eval", action="store_true", help="оценка на labeled_sample.csv")
    parser.add_argument("--ablation", action="store_true", help="поэтапные метрики")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results.csv",
        help="путь к results.csv",
    )
    args = parser.parse_args()

    if args.ablation:
        run_ablation()
        return

    matcher = Matcher()
    if args.eval:
        print_eval("labeled_sample.csv", evaluate(matcher), show_errors=True)
        return

    rows = match_all(matcher, DATA / "raw_positions.csv")
    write_results(rows, args.output)
    print(f"Записано {len(rows)} строк → {args.output}")


if __name__ == "__main__":
    main()
