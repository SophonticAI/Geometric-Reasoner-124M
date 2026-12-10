"""Minimal RuleTaker symbolic parser/oracle for eval pair construction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


VAR = "?X"


@dataclass(frozen=True)
class Atom:
    predicate: str
    args: tuple[str, ...]
    negated: bool = False

    def with_negation(self, negated: bool) -> "Atom":
        return Atom(self.predicate, self.args, negated)

    def substitute(self, bindings: dict[str, str]) -> "Atom":
        return Atom(
            self.predicate,
            tuple(bindings.get(arg, arg) for arg in self.args),
            self.negated,
        )

    def free_vars(self) -> tuple[str, ...]:
        return tuple(arg for arg in self.args if arg.startswith("?"))


@dataclass(frozen=True)
class Rule:
    premises: tuple[Atom, ...]
    conclusion: Atom


_NAME = r"(?:[A-Z][a-z]+(?:[A-Z][a-z]+)*|the\s+(?:\w+\s+)*\w+)"
_VERB_BASE = r"see|need|like|chase|visit|eat"
_VERB_S = r"sees|needs|likes|chases|visits|eats"

_RE_IS_FACT = re.compile(
    rf"^(?P<subj>{_NAME})\s+is\s+(?:(?P<neg>not)\s+)?(?P<adj>[a-z\-]+)\s*\.?$",
    re.IGNORECASE,
)
_RE_VERB_FACT_NEG = re.compile(
    rf"^(?P<subj>.+?)\s+does\s+not\s+(?P<verb>{_VERB_BASE})\s+(?P<obj>.+?)\s*\.?$",
    re.IGNORECASE,
)
_RE_VERB_FACT_POS = re.compile(
    rf"^(?P<subj>.+?)\s+(?P<verb>{_VERB_S})\s+(?P<obj>.+?)\s*\.?$",
    re.IGNORECASE,
)
_RE_RULE_IF = re.compile(
    r"^If\s+(?P<premises>.+?)\s+then\s+(?P<conclusion>.+?)\.?$",
    re.IGNORECASE,
)
_RE_RULE_ALL = re.compile(
    r"^(?:All\s+)?(?P<premises>(?:[A-Za-z\-]+(?:,\s*)?)+)\s+(?:people|things)\s+are\s+(?:(?P<neg>not)\s+)?(?P<conclusion>[a-z\-]+)\s*\.?$",
    re.IGNORECASE,
)
_RE_THEY_ARE = re.compile(
    r"^they\s+are\s+(?:(?P<neg>not)\s+)?(?P<adj>[a-z\-]+)$",
    re.IGNORECASE,
)
_RE_THEY_VERB = re.compile(
    rf"^they\s+(?:(?P<neg>do\s+not)\s+)?(?P<verb>see|sees|need|needs|like|likes|chase|chases|visit|visits|eat|eats)\s+(?P<obj>{_NAME})$",
    re.IGNORECASE,
)
_RE_IT_IS = re.compile(
    r"^it\s+is\s+(?:(?P<neg>not)\s+)?(?P<adj>[a-z\-]+)$",
    re.IGNORECASE,
)
_RE_IT_VERB = re.compile(
    rf"^it\s+(?:(?P<neg>does\s+not)\s+)?(?P<verb>see|sees|need|needs|like|likes|chase|chases|visit|visits|eat|eats)\s+(?P<obj>{_NAME})$",
    re.IGNORECASE,
)
_RE_SOMEONE_VERB = re.compile(
    rf"^(?:someone|something)\s+(?:(?P<neg>does\s+not)\s+)?(?P<verb>see|sees|need|needs|like|likes|chase|chases|visit|visits|eat|eats)\s+(?P<obj>{_NAME})$",
    re.IGNORECASE,
)
_BARE_ADJ = re.compile(r"^(?:(?P<neg>not)\s+)?(?P<adj>[a-z\-]+)$", re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in re.split(r"(?<=\.)\s+", text.strip()) if sentence.strip()]


def normalize_subject(text: str) -> str:
    cleaned = text.strip()
    if cleaned.lower().startswith("the "):
        return cleaned[4:].strip().lower()
    return cleaned


def parse_fact(sentence: str) -> Atom | None:
    cleaned = sentence.strip().rstrip(".")
    if match := _RE_IS_FACT.fullmatch(cleaned):
        return Atom(
            match.group("adj").lower(),
            (normalize_subject(match.group("subj")),),
            negated=match.group("neg") is not None,
        )
    if match := _RE_VERB_FACT_NEG.fullmatch(cleaned):
        return Atom(
            match.group("verb").lower(),
            (normalize_subject(match.group("subj")), normalize_subject(match.group("obj"))),
            negated=True,
        )
    if match := _RE_VERB_FACT_POS.fullmatch(cleaned):
        return Atom(
            match.group("verb").rstrip("s").lower(),
            (normalize_subject(match.group("subj")), normalize_subject(match.group("obj"))),
            negated=False,
        )
    return None


def _parse_is_phrase(remainder: str, subject_args: tuple[str, ...]) -> Atom | None:
    if match := _BARE_ADJ.fullmatch(remainder.strip()):
        return Atom(
            match.group("adj").lower(),
            subject_args,
            negated=match.group("neg") is not None,
        )
    return None


def _parse_premise_clause(
    clause: str,
    *,
    inherit_subject: tuple[str, ...] | None = None,
    inherit_predicate_template: str | None = None,
) -> Atom | None:
    cleaned = clause.strip()
    if match := _RE_THEY_ARE.fullmatch(cleaned):
        return Atom(match.group("adj").lower(), (VAR,), negated=match.group("neg") is not None)
    if match := _RE_THEY_VERB.fullmatch(cleaned):
        return Atom(
            match.group("verb").rstrip("s").lower(),
            (VAR, normalize_subject(match.group("obj"))),
            negated=match.group("neg") is not None,
        )
    if match := _RE_IT_IS.fullmatch(cleaned):
        return Atom(match.group("adj").lower(), (VAR,), negated=match.group("neg") is not None)
    if match := _RE_IT_VERB.fullmatch(cleaned):
        return Atom(
            match.group("verb").rstrip("s").lower(),
            (VAR, normalize_subject(match.group("obj"))),
            negated=match.group("neg") is not None,
        )
    if match := _RE_SOMEONE_VERB.fullmatch(cleaned):
        return Atom(
            match.group("verb").rstrip("s").lower(),
            (VAR, normalize_subject(match.group("obj"))),
            negated=match.group("neg") is not None,
        )
    lower = cleaned.lower()
    if lower.startswith("someone is "):
        return _parse_is_phrase(cleaned[len("someone is "):], (VAR,))
    if lower.startswith("something is "):
        return _parse_is_phrase(cleaned[len("something is "):], (VAR,))
    if direct := parse_fact(cleaned):
        return direct
    if inherit_subject is not None and inherit_predicate_template == "is":
        if match := _BARE_ADJ.fullmatch(cleaned):
            return Atom(
                match.group("adj").lower(),
                inherit_subject,
                negated=match.group("neg") is not None,
            )
    return None


def parse_rule(sentence: str) -> Rule | None:
    cleaned = sentence.strip().rstrip(".")
    if match := _RE_RULE_IF.fullmatch(cleaned):
        premises: list[Atom] = []
        carry_subject: tuple[str, ...] | None = None
        carry_template: str | None = None
        for clause in re.split(r"\s+and\s+", match.group("premises").strip(), flags=re.IGNORECASE):
            atom = _parse_premise_clause(
                clause,
                inherit_subject=carry_subject,
                inherit_predicate_template=carry_template,
            )
            if atom is None:
                return None
            premises.append(atom)
            carry_subject = atom.args
            carry_template = "is"
        conclusion = _parse_premise_clause(
            match.group("conclusion").strip(),
            inherit_subject=carry_subject,
            inherit_predicate_template=carry_template,
        )
        if conclusion is None:
            return None
        return Rule(tuple(premises), conclusion)
    if match := _RE_RULE_ALL.fullmatch(cleaned):
        adjectives = [adj.strip().lower() for adj in match.group("premises").split(",") if adj.strip()]
        return Rule(
            tuple(Atom(adj, (VAR,)) for adj in adjectives),
            Atom(match.group("conclusion").lower(), (VAR,), negated=match.group("neg") is not None),
        )
    return None


def parse_question(sentence: str) -> Atom | None:
    return parse_fact(sentence)


def parse_theory(premise: str) -> tuple[list[Atom], list[Rule], int]:
    facts: list[Atom] = []
    rules: list[Rule] = []
    unparsed = 0
    for sentence in split_sentences(premise):
        if rule := parse_rule(sentence):
            rules.append(rule)
            continue
        if fact := parse_fact(sentence):
            facts.append(fact)
            continue
        unparsed += 1
    return facts, rules, unparsed


def collect_entities(facts: Iterable[Atom]) -> set[str]:
    return {arg for fact in facts for arg in fact.args if not arg.startswith("?")}


def _premise_satisfied(premise: Atom, derived: set[Atom], *, premise_cwa: bool) -> bool:
    if premise in derived:
        return True
    if not premise_cwa or not premise.negated:
        return False
    return premise.with_negation(False) not in derived


def _premises_satisfied(
    premises: Iterable[Atom],
    derived: set[Atom],
    *,
    premise_cwa: bool,
) -> bool:
    return all(_premise_satisfied(premise, derived, premise_cwa=premise_cwa) for premise in premises)


def forward_chain(
    facts: Iterable[Atom],
    rules: Iterable[Rule],
    entities: Iterable[str],
    *,
    premise_cwa: bool = False,
) -> set[Atom]:
    derived = set(facts)
    rule_list = list(rules)
    entity_list = sorted(entities)
    changed = True
    while changed:
        changed = False
        for rule in rule_list:
            free = sorted({var for atom in (*rule.premises, rule.conclusion) for var in atom.free_vars()})
            if not free:
                if _premises_satisfied(rule.premises, derived, premise_cwa=premise_cwa):
                    if rule.conclusion not in derived:
                        derived.add(rule.conclusion)
                        changed = True
                continue
            if len(free) > 1:
                continue
            var = free[0]
            for entity in entity_list:
                bindings = {var: entity}
                premises = [premise.substitute(bindings) for premise in rule.premises]
                if _premises_satisfied(premises, derived, premise_cwa=premise_cwa):
                    conclusion = rule.conclusion.substitute(bindings)
                    if conclusion not in derived:
                        derived.add(conclusion)
                        changed = True
    return derived


def query_label(
    facts: Iterable[Atom],
    rules: Iterable[Rule],
    entities: Iterable[str],
    question: Atom,
    *,
    mode: str = "CWA",
    premise_cwa: bool = True,
) -> str:
    derived = forward_chain(facts, rules, entities, premise_cwa=premise_cwa)
    positive = question.with_negation(False)
    negative = question.with_negation(True)
    if positive in derived:
        return "False" if question.negated else "True"
    if negative in derived:
        return "True" if question.negated else "False"
    return "Unknown" if mode == "OWA" else ("True" if question.negated else "False")


def label_premise(premise: str, question_text: str) -> str | None:
    facts, rules, unparsed = parse_theory(premise)
    question = parse_question(question_text)
    if unparsed > 0 or question is None or not facts:
        return None
    return query_label(facts, rules, collect_entities(facts), question, mode="CWA", premise_cwa=True)


def render_premise(sentences: Iterable[str]) -> str:
    return " ".join(sentence.rstrip(".") + "." for sentence in sentences)


def flip_fact_negation(fact: str) -> str | None:
    cleaned = fact.strip().rstrip(".")
    if match := re.search(r"\bis\s+not\b", cleaned, flags=re.IGNORECASE):
        return cleaned[: match.start()] + "is" + cleaned[match.end():] + "."
    if match := re.search(
        r"\bdoes\s+not\s+(see|need|like|chase|visit|eat)\b",
        cleaned,
        flags=re.IGNORECASE,
    ):
        verb = match.group(1)
        return cleaned[: match.start()] + verb + "s" + cleaned[match.end():] + "."
    if match := re.search(r"\bis\b(?!\s+not)", cleaned, flags=re.IGNORECASE):
        return cleaned[: match.end()] + " not" + cleaned[match.end():] + "."
    if match := re.search(r"\b(sees|needs|likes|chases|visits|eats)\b", cleaned):
        verb = match.group(1).rstrip("s")
        return cleaned[: match.start()] + "does not " + verb + cleaned[match.end():] + "."
    return None
