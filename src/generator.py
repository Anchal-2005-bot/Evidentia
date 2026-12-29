
import json
import os
import re
import unicodedata

from openai import OpenAI


NO_ANSWER = "I could not find this information in the document."

GROQ_MODEL = "openai/gpt-oss-20b"

UNIT_BOUNDARY = re.compile(
    r"[.!?;]+(?=\s|$)"
    r"|[•●▪◦○►➢✓\uf0b7\uf0a7\uf0d8]"
    r"|\n(?=\s*(?:[A-Z0-9]|[-*–]\s))"
    r"|\n\s*\n"
)

CAUSAL = re.compile(
    r"\b(because|due to|caus\w+|leads? to|led to|results? in|"
    r"therefore|as a result)\b",
    re.IGNORECASE
)


# ---------------------------------
# Groq client
# ---------------------------------

def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )


# ---------------------------------
# Text utilities
# ---------------------------------

def normalize_text(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def chunk_units(chunk_text):
    """Split a chunk into sentences / list items (normalized)."""
    units = []

    for position, raw in enumerate(UNIT_BOUNDARY.split(chunk_text)):
        stripped = raw.strip(" \t\r\n-*–")

        if position == 0 and stripped[:1].islower():
            continue

        unit = normalize_text(stripped)

        if unit:
            units.append(unit)

    return units


def find_exact_unit(claim, results):
    """Find a claim matching a complete sentence or list item."""
    target = normalize_text(claim)

    for result in results:
        if target and target in chunk_units(result["text"]):
            return result["index"]

    return None


def find_term_evidence(claim, results):
    """Find complete single-word claims in source text."""

    term = claim.strip()

    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9+#.-]*", term):
        return None, None

    pattern = re.compile(
        rf"(?<!\w){re.escape(normalize_text(term))}(?!\w)"
    )

    for result in results:
        for raw in UNIT_BOUNDARY.split(result["text"]):
            quote = raw.strip(" \t\r\n-*–")

            if pattern.search(normalize_text(quote)):
                return result["index"], quote

    return None, None


def find_quote(quote, results):
    """Find a chunk containing the exact quoted evidence."""

    target = normalize_text(quote)

    if len(target.split()) < 2:
        return None

    for result in results:
        if f" {target} " in f" {normalize_text(result['text'])} ":
            return result["index"]

    return None


# ---------------------------------
# Question splitting
# ---------------------------------

def split_question_parts(query):

    pattern = (
        r"\s*,?\s+and\s+"
        r"(?=(?:what|which|who|where|when|why|how|"
        r"is|are|was|were|does|do|did|can|could|"
        r"would|will|has|have)\b)"
    )

    parts = []

    for part in re.split(pattern, query, flags=re.IGNORECASE):

        pieces = re.split(
            r"\s+(?:because(?:\s+of)?|due\s+to)\s+",
            part,
            maxsplit=1,
            flags=re.IGNORECASE
        )

        parts.append(pieces[0])

        if len(pieces) == 2 and not pieces[0].lower().startswith("why"):
            parts.append(
                "What does the document say about this: "
                + pieces[1].strip(" ,?.")
            )

    return [
        p.strip(" ,?.")
        for p in parts
        if p.strip(" ,?.")
    ]


# ---------------------------------
# Generation
# ---------------------------------

def ask_single_question(question, context):

    system_prompt = f"""
You are Evidentia, an accurate PDF question-answering assistant.

Your task is to answer the user's question using ONLY the DOCUMENT.

IMPORTANT RULES:

1. Read the document carefully before answering.
2. Find the exact information relevant to the question.
3. Extract names, dates, qualifications, skills, experience,
   contact details and other requested information accurately.
4. Answer the question directly. Do not give unrelated facts.
5. You may paraphrase, but never invent information.
6. If the question asks what type of document it is,
   identify it from its structure and contents.
7. Never output generic placeholder sentences such as
   "Fact copied or accurately extracted from the document."
8. If the requested information is genuinely absent,
   return exactly:

{NO_ANSWER}

OUTPUT FORMAT:

Return only the answer.
Use one bullet per separate fact.
Do not include explanations about your process.
"""

    user_prompt = f"""
DOCUMENT:
{context}

QUESTION:
{question}

Find the actual answer in the document.
Do not repeat the instructions or use placeholder text.
"""

    client = get_groq_client()

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0,
        max_tokens=300
    )

    answer = (
        response.choices[0].message.content or ""
    ).strip()

    if (
        not answer
        or "fact copied or accurately extracted" in answer.lower()
    ):
        return NO_ANSWER

    return answer


def generate_claim_level_answer(query, retrieved_results, chunk_data):

    if not retrieved_results:
        return NO_ANSWER

    context = "\n\n".join(
        f"[Page: {chunk_data[r['index']]['page']}]\n{r['text']}"
        for r in retrieved_results[:5]
    )

    supported = []
    missing = []

    for part in split_question_parts(query):

        answer = ask_single_question(part, context)

        print("\n===== QUESTION PART =====")
        print(part)

        print("\n===== CLAIM LEVEL GENERATED ANSWER =====")
        print(answer)

        facts, _ = extract_claim_sections(answer)

        if (
            not facts
            or "could not find this information" in answer.lower()
        ):
            missing.append(
                part.replace(
                    "What does the document say about this: ",
                    ""
                )
            )
        else:
            supported.extend(facts)

    if not supported:
        return NO_ANSWER

    final = "Supported information:\n"
    final += "".join(f"- {fact}\n" for fact in supported)

    if missing:
        final += "\nMissing information:\n"
        final += "".join(f"- {item}\n" for item in missing)

    return final.strip()


# ---------------------------------
# Claim extraction
# ---------------------------------

def extract_claim_sections(answer):

    supported = []
    missing = []

    section = supported
    open_bullet = False

    for line in answer.splitlines():

        line = line.strip().strip("#").strip()
        heading = normalize_text(line)

        if not heading:
            open_bullet = False
            continue

        found = re.match(
            r"^\W*(supported|missing) information\W*(.*)$",
            line,
            re.IGNORECASE
        )

        if found:

            section = (
                supported
                if found.group(1).lower() == "supported"
                else missing
            )

            line = found.group(2).strip()
            open_bullet = False

            if not line:
                continue

        bullet = re.match(
            r"^(?:[-*•]|\d+[.)])\s*(.*)$",
            line
        )

        if bullet:

            section.append(bullet.group(1).strip())
            open_bullet = True

        elif open_bullet:

            section[-1] = f"{section[-1]} {line}".strip()

        else:

            section.append(line)
            open_bullet = True

    def clean(items):

        unique = {}

        for item in items:

            key = normalize_text(item)

            if key and key != normalize_text(NO_ANSWER):
                unique.setdefault(key, item)

        return list(unique.values())

    return clean(supported), clean(missing)


# ---------------------------------
# Verification
# ---------------------------------

def judge_claim(claim, retrieved_results):
    """Verify a claim and ensure its evidence actually supports it."""

    def verdict(
        status,
        chunk_id=None,
        quote=None,
        method="llm"
    ):
        return {
            "status": status,
            "chunk_id": chunk_id,
            "quote": quote,
            "method": method
        }

    # 1. Exact sentence or list-item match.

    chunk_id = find_exact_unit(claim, retrieved_results)

    if chunk_id is not None:
        return verdict(
            "SUPPORTED",
            chunk_id,
            claim.rstrip("."),
            "exact"
        )

    # 2. Direct verification of short terms.

    chunk_id, quote = find_term_evidence(
        claim,
        retrieved_results
    )

    if chunk_id is not None:
        return verdict(
            "SUPPORTED",
            chunk_id,
            quote,
            "exact term match"
        )

    # 3. Ask Groq to verify paraphrased claims.

    context = "\n\n".join(
        result["text"]
        for result in retrieved_results
    )

    prompt = f"""DOCUMENT:
{context}

CLAIM:
{claim}

Does the DOCUMENT directly support the entire CLAIM?

Return JSON only:
{{"quote": "exact text copied from the document, or empty",
  "verdict": "SUPPORTED" or "PARTIAL" or "UNSUPPORTED"}}

Rules:
- SUPPORTED only if the quote directly supports the entire claim.
- PARTIAL if it supports only part of the claim.
- UNSUPPORTED if the document does not establish the claim.
- A related sentence is NOT sufficient evidence.
"""

    client = get_groq_client()

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        max_tokens=200,
        response_format={"type": "json_object"}
    )

    raw = (
        response.choices[0].message.content or ""
    ).strip()

    print("\nClaim:", claim)
    print("LLM verification:", raw)

    try:

        data = json.loads(raw)

        status = str(
            data["verdict"]
        ).strip().upper()

        quote = str(
            data["quote"]
        ).strip()

    except (ValueError, KeyError, TypeError):

        return verdict("VERIFIER_ERROR")

    if status == "PARTIAL":
        return verdict("PARTIAL")

    if status != "SUPPORTED":
        return verdict("UNSUPPORTED")

    # 4. Check that the quoted evidence exists in the document.

    chunk_id = find_quote(quote, retrieved_results)

    if chunk_id is None:
        return verdict(
            "UNSUPPORTED",
            method="quote not in document"
        )

    # 5. Check short claims against their supporting evidence.

    claim_words = normalize_text(claim).split()
    quote_words = set(normalize_text(quote).split())

    if len(claim_words) <= 4:

        if not all(word in quote_words for word in claim_words):

            return verdict(
                "UNSUPPORTED",
                method="claim not present in supporting quote"
            )

    # 6. A causal claim needs causal wording in its evidence.

    if CAUSAL.search(claim) and not CAUSAL.search(quote):

        return verdict(
            "UNSUPPORTED",
            method="cause not stated"
        )

    return verdict(
        "SUPPORTED",
        chunk_id,
        quote
    )


# ---------------------------------
# Final answer verification
# ---------------------------------

def verify_claim_level_answer(
    answer,
    retrieved_results,
    chunk_data,
    query=""
):

    if (
        not answer
        or not retrieved_results
        or normalize_text(answer) == normalize_text(NO_ANSWER)
    ):
        return NO_ANSWER, [], []

    claims, missing = extract_claim_sections(answer)

    verified = []
    rejected = []
    sources = []
    logs = []

    for claim in claims:

        result = judge_claim(
            claim,
            retrieved_results
        )

        logs.append({
            "claim": claim,
            **result
        })

        if result["status"] == "SUPPORTED":

            verified.append(claim)

            source = {
                "chunk_id": result["chunk_id"],
                "page": chunk_data[result["chunk_id"]]["page"],
                "quote": result["quote"]
            }

            if source not in sources:
                sources.append(source)

        else:
            rejected.append(claim)

    if not verified:
        return NO_ANSWER, [], logs

    final = "Supported information:\n"

    final += "".join(
        f"- {claim}\n"
        for claim in verified
    )

    notes = [
        f"Not established: {item}"
        for item in missing
    ]

    notes += [
        f"Could not be verified: {claim}"
        for claim in rejected
    ]

    if (
        CAUSAL.search(query)
        and not any(CAUSAL.search(claim) for claim in verified)
    ):
        notes.append(
            "The cause asked about was not verified."
        )

    if notes:

        final += "\nMissing information:\n"

        final += "".join(
            f"- {note}\n"
            for note in notes
        )

    return final.strip(), sources, logs
