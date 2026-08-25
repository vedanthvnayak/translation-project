"""
STEP 3 of 5  -  Pydantic. Describing the shape of your data, once.

    Run me:   python app/step3_models.py
    or:       python -m app.step3_models

Pydantic does two completely separate jobs in this project, and the second one
is the one people underuse:

    JOB 1  Check incoming requests are sane BEFORE we spend a model call.
           Somebody posts empty text, we reject it for free.

    JOB 2  Describe the shape we force GEMINI'S ANSWER into.
           Instead of asking for JSON and hoping, we hand the model the schema
           and it literally cannot reply with anything else.

Job 2 is why there is no string-parsing anywhere in step 4. This file needs no
API key - run it any time.
"""

from enum import Enum

from pydantic import BaseModel, field_validator

# The longest text we accept. Guards against somebody pasting in a novel.
MAX_TEXT_LENGTH = 2000


class Confidence(str, Enum):
    """
    How sure the translator is about its own answer.

    Being an Enum matters: when this class is handed to Gemini as part of the
    output schema, the model is told these are the ONLY three legal answers.
    It cannot invent a fourth one like "pretty sure" or "85%".
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class TranslationRequest(BaseModel):
    """
    What somebody sends us - from curl, from n8n, or from step 4's demo.

    Anything that does not match this shape is rejected automatically, with a
    422 response, before a single line of our own code runs.
    """

    text: str
    source_lang: str
    target_lang: str
    tone: str = "match the source"  # optional - this value is used if omitted

    @field_validator("text")
    @classmethod
    def check_text(cls, value):
        """Reject empty or enormous input before it costs us a model call."""
        value = value.strip()
        if not value:
            raise ValueError("text is empty")
        if len(value) > MAX_TEXT_LENGTH:
            raise ValueError(f"text is longer than {MAX_TEXT_LENGTH} characters")
        return value

    @field_validator("source_lang", "target_lang")
    @classmethod
    def check_language(cls, value):
        """
        Accept "en", "pt-BR", "Spanish" - anything made of letters, spaces
        and hyphens.

        We deliberately do NOT keep a list of allowed languages. Rejecting a
        real language because it is missing from our list is a much worse
        failure than letting Gemini say "I do not know that one".
        """
        value = value.strip()
        letters_only = value.replace(" ", "").replace("-", "")
        if not letters_only.isalpha():
            raise ValueError("language must be letters, spaces or hyphens")
        if not 2 <= len(value) <= 30:
            raise ValueError("language must be 2 to 30 characters")
        return value


class IdiomFlag(BaseModel):
    """One phrase that could not safely be translated word-for-word."""

    phrase: str              # the idiom as it appeared in the source text
    literal_issue: str       # what breaks if you translate it literally
    suggested_handling: str  # what this translation did about it


class TranslationResult(BaseModel):
    """
    The shape we FORCE Gemini to answer in.

    This exact class gets passed to the API as `response_schema` in step 4,
    which is why it contains only fields the MODEL produces. Fields our own
    code adds afterwards live in TranslationResponse below.
    """

    translation: str
    confidence: Confidence
    confidence_reason: str   # one sentence: why that confidence level
    tone_preserved: bool
    idioms_flagged: list[IdiomFlag] = []


class TranslationResponse(TranslationResult):
    """
    What our API sends back: everything Gemini produced, plus two facts about
    how the agent got there.

    Those two extra fields are the ones to watch in a demo. They are the proof
    that an agent made a decision, rather than the pipeline always retrieving.
    """

    glossary_consulted: bool = False  # did the agent choose to use its tool?
    glossary_hits: list[str] = []     # which idioms it actually pulled up


# ===========================================================================
# DEMO  -  run this file directly to see validation accept and reject
# ===========================================================================

if __name__ == "__main__":
    from pydantic import ValidationError

    print("\n" + "=" * 70)
    print("STEP 3  -  Validation, before anything costs money")
    print("=" * 70)

    print("\n--- Accepted ---\n")
    good = TranslationRequest(
        text="   Break a leg!   ",
        source_lang="en",
        target_lang="Spanish",
    )
    print(f'  text        {good.text!r}   <- whitespace stripped for us')
    print(f"  source      {good.source_lang}")
    print(f"  target      {good.target_lang}")
    print(f'  tone        {good.tone!r}   <- we never passed this; it defaulted')

    print("\n  These language formats are all fine:")
    for language in ["en", "pt-BR", "Spanish", "Brazilian Portuguese"]:
        TranslationRequest(text="hi", source_lang=language, target_lang="fr")
        print(f"    ok   {language}")

    print("\n--- Rejected, and never reaches Gemini ---\n")
    bad_inputs = [
        ({"text": "   ", "source_lang": "en", "target_lang": "es"}, "empty text"),
        ({"text": "x" * 2001, "source_lang": "en", "target_lang": "es"}, "2001 characters"),
        ({"text": "hi", "source_lang": "e!", "target_lang": "es"}, "punctuation in language"),
        ({"text": "hi", "source_lang": "e", "target_lang": "es"}, "one-letter language"),
    ]
    for payload, label in bad_inputs:
        try:
            TranslationRequest(**payload)
            print(f"  PROBLEM: {label} was accepted")
        except ValidationError as error:
            message = error.errors()[0]["msg"].replace("Value error, ", "")
            print(f"  rejected   {label:<26} -> {message}")

    print("\n--- Job 2: the shape we force onto Gemini ---\n")
    for name, field in TranslationResult.model_fields.items():
        kind = getattr(field.annotation, "__name__", str(field.annotation))
        print(f"  {name:<20} {kind}")
    print(f"\n  confidence can only ever be: {[c.value for c in Confidence]}")
    print("\n  Step 4 hands this class to the API. The model is not asked")
    print("  nicely for JSON - it is structurally unable to return anything")
    print("  else. That is why step 4 has no string parsing in it.\n")
