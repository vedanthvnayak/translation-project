"""
STEP 1 of 5  -  Talking to Gemini, and what an "embedding" actually is.

    Run me:   python app/step1_gemini.py
    or:       python -m app.step1_gemini

This is the smallest file in the project and the first one to run. It does two
jobs for everything that comes later:

    1. holds the API key and the model names
    2. provides embed(), which turns text into a list of numbers

Run it before anything else. If your key is wrong, you find out here in five
seconds instead of halfway through a demo.
"""

import logging
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Reads the .env file sitting in this folder and copies its values into the
# environment, so you don't have to `export GEMINI_API_KEY=...` in every new
# terminal window you open.
load_dotenv()

# The SDK prints a warning every time you pass `tools` to generate_content,
# suggesting you use its chat helper instead. We pass tools on purpose (see
# step 4), so the warning is just noise on screen during a demo.
logging.getLogger("google_genai.models").setLevel(logging.ERROR)


# ===========================================================================
# SETTINGS  -  every knob in the whole project is on this screen
# ===========================================================================

# The model that writes text for us. "Flash" is Google's fast, cheap tier -
# more than good enough for translating a sentence, and quick enough that a
# live demo doesn't stall.
CHAT_MODEL = "gemini-2.5-flash"

# A completely different kind of model. It doesn't write anything - it reads
# text and returns a list of numbers describing what that text MEANS.
EMBED_MODEL = "gemini-embedding-001"

# How many numbers each piece of text becomes. More numbers = more nuance
# captured, but slower and bigger. 768 is plenty for our 8-entry glossary.
EMBED_DIM = 768


# ===========================================================================
# THE API KEY
# ===========================================================================

# Checked right here, at import time, on purpose. Every other file in this
# project imports this one, so a missing key stops the program immediately
# with instructions - rather than throwing a confusing error later.
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

if not API_KEY:
    raise SystemExit(
        "\nGEMINI_API_KEY is not set.\n"
        "  1. cp .env.example .env\n"
        "  2. paste your key from https://aistudio.google.com/apikey\n"
        "  3. run again\n"
    )

# One client object, shared by every file. There is no reason to make more.
client = genai.Client(api_key=API_KEY)


# ===========================================================================
# EMBEDDINGS  -  the one function the rest of the project needs
# ===========================================================================

def embed(texts, is_query=False):
    """
    Turn a LIST of strings into a list of number-lists (one per string).

    Arguments:
      texts     a LIST of strings. Even for one string, pass ["like this"].
      is_query  True when this text is a SEARCH, False when it is something
                we are STORING in the glossary.

    Why is_query matters:
      Google asks you to say which side of the search you are on. Storing and
      searching get slightly different treatment internally, and using the
      right label measurably improves match quality. It costs nothing to get
      right, so we always pass it.
    """
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBED_DIM,
        ),
    )
    # The API hands back objects wrapping the numbers. We only want the numbers.
    return [list(item.values) for item in response.embeddings]


# ===========================================================================
# DEMO  -  run this file directly to see what an embedding looks like
# ===========================================================================

def _similarity(vector_a, vector_b):
    """
    How alike are two embeddings? Returns roughly 0.0 (unrelated) to 1.0
    (identical meaning).

    This is "cosine similarity". Written out longhand here so you can see
    there is no magic in it - it is the angle between two arrows.
    """
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    length_a = sum(a * a for a in vector_a) ** 0.5
    length_b = sum(b * b for b in vector_b) ** 0.5
    return dot_product / (length_a * length_b)


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("STEP 1  -  Is the key working, and what is an embedding?")
    print("=" * 70)

    print(f"\nchat model    {CHAT_MODEL}")
    print(f"embed model   {EMBED_MODEL}")

    # --- Part 1: prove the key works and show the raw numbers ---
    print("\n--- What one piece of text becomes ---")
    vector = embed(["break a leg"])[0]
    print(f'  "break a leg"  ->  a list of {len(vector)} numbers')
    preview = ", ".join(f"{n:+.4f}" for n in vector[:6])
    print(f"  first six:     [{preview}, ...]")
    print("\n  Those numbers mean nothing on their own. They only become")
    print("  useful when you COMPARE two of them.")

    # --- Part 2: the actual point - similar meaning, similar numbers ---
    print("\n--- Comparing meanings ---")
    baseline = "break a leg"
    others = [
        "wish me luck before the show",   # same meaning, not one shared word
        "the meeting is at nine",         # ordinary sentence, unrelated
        "photosynthesis converts light into chemical energy",  # another world
    ]
    vectors = embed([baseline] + others)

    print(f'\n  baseline: "{baseline}"\n')
    for phrase, vector in zip(others, vectors[1:]):
        score = _similarity(vectors[0], vector)
        print(f"    {score:.4f}   {phrase}")

    print("\n  Notice the winner shares NO words with the baseline. That is the")
    print("  whole point: this is meaning-matching, not word-matching.")
    print()
    print("  Notice also that nothing scores near 0.0. Embedding scores bunch up")
    print("  in a narrow band, so 'that number looks high' is worthless as a test.")
    print("  What matters is the RANKING, and the size of the gap between the")
    print("  real match and the rest.")
    print()
    print("  That is exactly why step 2 uses a cutoff we MEASURED rather than")
    print("  one that felt about right. Run it next.\n")
