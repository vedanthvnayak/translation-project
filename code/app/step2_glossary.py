"""
STEP 2 of 5  -  RAG. Searching a glossary by meaning instead of by keyword.

    Run me:   python app/step2_glossary.py
    or:       python -m app.step2_glossary

"RAG" (Retrieval-Augmented Generation) sounds like a big idea. It is three
steps, and you already saw step one in the last file:

    1. Turn every idiom into numbers                      (embed the corpus)
    2. Turn the phrase you are searching for into numbers  (embed the query)
    3. Return the idioms whose numbers are closest         (rank by distance)

Eight idioms is not a realistic corpus, and that is deliberate. The mechanics
are identical whether you have 8 entries or 8 million - but at 8 you can print
every distance on screen and actually SEE what the database is doing.

Run this file to watch the search work, and to watch it fail when the cutoff
is wrong.
"""

# ---------------------------------------------------------------------------
# Lets you start this file EITHER way:
#
#     python -m app.step2_glossary      <- runs it as part of the "app" package
#     python app/step2_glossary.py      <- runs the file directly
#
# Without these two lines the second form dies with "attempted relative import
# with no known parent package", because a file run directly has no package
# around it for a "from .something import" to be relative to. Adding the
# project folder to the import path lets us use plain "from app.x import y",
# which works identically under both commands.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# ---------------------------------------------------------------------------

import json
from pathlib import Path

import chromadb

from app.step1_gemini import embed

# Where the idiom list lives. Edit data/idioms.json, restart, done - there is
# no cache to clear and no rebuild step.
DATA_FILE = Path(__file__).parent.parent / "data" / "idioms.json"

# How many nearest matches to ask Chroma for on each search.
TOP_K = 3


# ---------------------------------------------------------------------------
# THE MOST IMPORTANT NUMBER IN THIS FILE
# ---------------------------------------------------------------------------
#
# Chroma ALWAYS returns its nearest matches. There is no "sorry, nothing
# matched" answer - ask for 3 and you get 3, even when all three are useless.
# So we have to throw away the far ones ourselves.
#
# Distance is the opposite of the similarity you saw in step 1:
#     0.0 = identical meaning        2.0 = complete opposite
#
# This number is NOT a guess. Measured against this exact glossary with
# gemini-embedding-001:
#
#     a real match, exact phrase     0.16 - 0.22
#     a real match, paraphrased      0.25 - 0.28
#     ---------------------------- the gap -----------------------------
#     the nearest WRONG idiom        0.32 - 0.40
#     completely unrelated text      0.37 and up
#
# 0.30 sits in the empty gap between those two groups.
#
# Set it to 0.65 - as an earlier version of this file did - and every search
# returns three idioms whether or not any of them belong. The model is then
# handed idioms that were never in the sentence, and being helpful, it tries
# to use them. Run this file to see that happen.
MAX_DISTANCE = 0.30
# ---------------------------------------------------------------------------


# Built once, the first time somebody searches, then reused. Starts empty.
_collection = None


def _describe(idiom):
    """
    The text we actually embed for one glossary entry.

    We deliberately include the MEANING, not just the phrase. That is what
    lets a search for "wish me luck" find "break a leg" - two phrases with no
    words in common. Embedding the phrase alone would lose that.
    """
    return f"{idiom['phrase']} - {idiom['meaning']}"


def build():
    """
    Load idioms.json, embed every entry, and load them all into Chroma.

    Called automatically by the first search(), so you never call it yourself
    in normal use.
    """
    idioms = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    descriptions = [_describe(idiom) for idiom in idioms]

    # EphemeralClient means "keep this in memory only".
    #
    # Nothing is written to disk, so there is no folder to clean up and no way
    # to end up with a stale glossary that disagrees with your JSON file. The
    # cost is re-embedding 8 short strings whenever you start the app, which
    # takes about a second. For a project this size that is a very good trade.
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(
        name="idiom_glossary",
        # "cosine" compares the DIRECTION of two number-lists rather than how
        # long they are - which is what you want when comparing text.
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[str(number) for number in range(len(idioms))],
        documents=descriptions,
        embeddings=embed(descriptions),  # one API call covers all 8 at once
        metadatas=idioms,                # the full entry, handed back on a hit
    )
    return collection


def search(phrase, max_distance=None):
    """
    Find glossary entries similar to `phrase`.

    Returns a list of idiom dictionaries - empty if nothing was close enough
    to be worth showing the model.

    max_distance is an argument (not just the constant) purely so the demo at
    the bottom of this file can show you what a bad cutoff does.
    """
    global _collection
    if _collection is None:
        _collection = build()

    cutoff = MAX_DISTANCE if max_distance is None else max_distance

    results = _collection.query(
        query_embeddings=embed([phrase], is_query=True),
        n_results=TOP_K,
        include=["metadatas", "distances"],
    )

    # Chroma can answer several searches in one call, so it nests results one
    # level deep. We only sent one search, so everything we want is at [0].
    idioms = results["metadatas"][0]
    distances = results["distances"][0]

    # Keep only the close ones. See the long comment on MAX_DISTANCE above.
    matches = []
    for idiom, distance in zip(idioms, distances):
        if distance <= cutoff:
            matches.append(idiom)
    return matches


# ===========================================================================
# DEMO  -  run this file directly to watch the search work, then break it
# ===========================================================================

def _raw_results(phrase, how_many=3):
    """Query without any cutoff, so the demo can show what Chroma really returns."""
    global _collection
    if _collection is None:
        _collection = build()
    results = _collection.query(
        query_embeddings=embed([phrase], is_query=True),
        n_results=how_many,
        include=["metadatas", "distances"],
    )
    return list(zip(results["metadatas"][0], results["distances"][0]))


if __name__ == "__main__":
    print("\n" + "=" * 74)
    print("STEP 2  -  Searching the glossary by meaning")
    print("=" * 74)

    collection = build()
    print(f"\nglossary loaded: {collection.count()} idioms, held in memory\n")

    # --- Part 1: what the raw database actually returns ---
    print("-" * 74)
    print("PART 1  Every search returns THREE results. Always. Even this one:")
    print("-" * 74)
    nonsense = "please send the quarterly report by Friday"
    print(f'\n  searching for: "{nonsense}"\n')
    for idiom, distance in _raw_results(nonsense):
        print(f"    {distance:.4f}   {idiom['phrase']}")
    print("\n  None of those are in the sentence. Chroma has no concept of")
    print("  'no match' - it just hands back its three nearest neighbours.")
    print(f"  Every distance is above our {MAX_DISTANCE} cutoff, so search()")
    print(f"  correctly returns nothing: {search(nonsense)}")

    # --- Part 2: real matches, including one with no shared words ---
    print("\n" + "-" * 74)
    print("PART 2  What a real match looks like")
    print("-" * 74)
    print(f"\n  {'query':<38}{'best match':<28}{'dist':>8}")
    print("  " + "-" * 72)
    for query in ["break a leg", "piece of cake", "spill the beans",
                  "wish me luck", "that was really easy"]:
        idiom, distance = _raw_results(query, 1)[0]
        verdict = "KEEP" if distance <= MAX_DISTANCE else "reject"
        print(f"  {query:<38}{idiom['phrase']:<28}{distance:>8.4f}  {verdict}")
    print("\n  The last two share no words with what they matched.")
    print("  A keyword search would have found neither.")

    # --- Part 3: break it on purpose ---
    print("\n" + "-" * 74)
    print("PART 3  What a bad cutoff costs you")
    print("-" * 74)
    sentence_phrases = ["break a leg", "piece of cake", "spill the beans"]

    for cutoff in (MAX_DISTANCE, 0.65):
        found = {}
        for phrase in sentence_phrases:
            for idiom in search(phrase, max_distance=cutoff):
                found[idiom["phrase"]] = True
        label = "correct" if cutoff == MAX_DISTANCE else "TOO LOOSE"
        print(f"\n  cutoff {cutoff}  ({label})")
        print(f"    searched for {len(sentence_phrases)} phrases, got back {len(found)} idioms:")
        for phrase in found:
            flag = "" if phrase in sentence_phrases else "   <- was never in the sentence"
            print(f"      - {phrase}{flag}")

    print("\n  At 0.65 the model gets told about idioms that are not there,")
    print("  and a helpful model will try to use them.")
    print("\n  This is what people mean when they say RAG quality is a")
    print("  retrieval problem, not a model problem.\n")
