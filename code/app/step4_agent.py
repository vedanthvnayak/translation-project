"""
STEP 4 of 5  -  The agent. Prompts, one tool, and two calls to Gemini.

    Run me:   python app/step4_agent.py
    or:       python -m app.step4_agent

Modules 1 and 5 - the prompts, the agent's single tool, and the pipeline.

This is the heart of the project. Read it top to bottom.

Run it and watch the agent make a decision: on literal text it calls nothing,
on idiomatic text it asks for exactly the phrases it is unsure about.

We call Gemini TWICE per translation:

  STEP 1 (the agent)  "Are there idioms in this text? Which ones?"
                      Gemini is handed a tool and decides for ITSELF whether
                      to use it. On ordinary literal text it uses nothing and
                      we never touch the glossary.

  STEP 2 (translate)  "Here is the text plus any glossary notes. Translate."
                      Gemini is forced to answer in our exact JSON shape.

Why two calls instead of one?
Gemini will not accept `tools` and `response_schema` on the SAME request.
You can have an agent that picks tools, OR a guaranteed output shape - not
both at once. Splitting the work across two calls gets us both. This trips
up almost everyone on their first build.
"""

# ---------------------------------------------------------------------------
# Lets you start this file EITHER way:
#
#     python -m app.step4_agent      <- runs it as part of the "app" package
#     python app/step4_agent.py      <- runs the file directly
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

from google.genai import types

from app.step1_gemini import CHAT_MODEL, client
from app.step2_glossary import search
from app.step3_models import TranslationRequest, TranslationResponse, TranslationResult


# ---------------------------------------------------------------------------
# The tool (Module 5)
# ---------------------------------------------------------------------------

# This runs no code by itself. It is a DESCRIPTION we hand to Gemini so it
# knows a glossary exists and what asking for it would mean.
#
# Gemini never runs anything. It replies with "please call
# lookup_idioms('break a leg')" and WE do the actual lookup in find_idioms().
IDIOM_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="lookup_idioms",
            description=(
                "Look up a suspected idiom or fixed expression in the "
                "glossary. Call this only for phrases that look non-literal."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "phrase": types.Schema(
                        type=types.Type.STRING,
                        description="The suspected idiom, e.g. 'break a leg'.",
                    )
                },
                required=["phrase"],
            ),
        )
    ]
)


# ---------------------------------------------------------------------------
# The prompts (Module 1)
# ---------------------------------------------------------------------------

# Step 1's prompt. Short and narrow on purpose - this model call has exactly
# one job and we do not want it wandering off and translating things.
TRIAGE_PROMPT = """\
You are the idiom-detection step of a translation service.

Your only job: decide whether the text contains idioms, fixed expressions,
slang, or culturally loaded phrasing that would break if translated
word-for-word.

- If it does, call `lookup_idioms` with the exact phrase you are unsure about.
  Call it once per distinct phrase. Never pass a whole sentence.
- If the text is literal and would survive a direct translation, do NOT call
  the tool. Just reply with the single word: NONE.

Do not translate anything. Do not explain yourself.\
"""

# Step 2's prompt. Rule 4 is the one worth reading twice - a model that always
# says "high" tells you nothing, so we spell out what each level means.
TRANSLATE_PROMPT = """\
You are a careful human translator.

Rules:
1. Preserve the tone of the source. Casual stays casual, formal stays formal.
2. Never translate an idiom literally. Express its MEANING using natural
   phrasing in the target language, even if the words end up very different.
3. Report every idiom you had to handle, including ones missing from the
   glossary notes.
4. Set confidence honestly:
     high   - literal text, or an idiom with a clean equivalent you are sure of
     medium - you had to paraphrase, or the tone is only approximate
     low    - ambiguous source, no good equivalent, or you are unsure the
              meaning survived
   A confident-sounding wrong translation is worse than an honest "low".
5. Never invent an idiom that does not exist in the target language.\
"""


# ---------------------------------------------------------------------------
# Step 1 - let the agent decide
# ---------------------------------------------------------------------------

def find_idioms(text):
    """
    Ask Gemini which phrases look idiomatic, then look those up ourselves.

    Returns a tuple: (did_the_agent_use_its_tool, list_of_glossary_entries)

    Note we never send the lookup results BACK to Gemini in this step. This
    call's only job is to decide. The results go into step 2 instead, which
    keeps this function to a single API call with no back-and-forth loop.
    """
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=text,
        config=types.GenerateContentConfig(
            system_instruction=TRIAGE_PROMPT,
            tools=[IDIOM_TOOL],
            temperature=0.0,  # same decision every time, which demos better
            # Left alone, the SDK would try to run our tool for us behind the
            # scenes. We switch that off so the decision happens in code we
            # can read, print and put on a slide.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        ),
    )

    # Gemini's reply comes back as a list of "parts". Each part is either
    # ordinary text or a request to call a function. We only want the latter.
    parts = response.candidates[0].content.parts or []

    phrases = []
    for part in parts:
        if part.function_call:
            arguments = part.function_call.args or {}
            phrase = arguments.get("phrase")
            if phrase:
                phrases.append(phrase)

    # No function calls means the agent looked at the text and decided there
    # was nothing idiomatic in it. We skip the glossary entirely.
    if not phrases:
        return False, []

    # Now do the real Chroma lookups. A dictionary keyed on the phrase drops
    # duplicates, in case two searches surface the same idiom.
    found = {}
    for phrase in phrases:
        for idiom in search(phrase):
            found[idiom["phrase"]] = idiom

    return True, list(found.values())


# ---------------------------------------------------------------------------
# Step 2 - translate, in a shape we can trust
# ---------------------------------------------------------------------------

def do_translation(request, idioms):
    """
    Translate the text, using whatever glossary notes step 1 turned up.

    The important line is `response_schema=TranslationResult`. It forces
    Gemini to reply with JSON matching that class, so `response.parsed` hands
    us a ready-made Python object and we never parse a string ourselves.
    """
    # Turn the glossary hits into plain text the model can read.
    if idioms:
        notes = "\n".join(
            f"- \"{idiom['phrase']}\" means: {idiom['meaning']} "
            f"(literal-translation problem: {idiom['literal_trap']})"
            for idiom in idioms
        )
    else:
        notes = "(none - nothing idiomatic was found in this text)"

    prompt = (
        f"Translate from {request.source_lang} to {request.target_lang}.\n"
        f"Tone wanted: {request.tone}\n\n"
        f"Glossary notes:\n{notes}\n\n"
        f"Text to translate:\n{request.text}"
    )

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=TRANSLATE_PROMPT,
            temperature=0.2,  # a little freedom, so phrasing sounds natural
            response_mime_type="application/json",
            response_schema=TranslationResult,
        ),
    )

    if response.parsed is None:
        raise RuntimeError(f"Gemini did not return valid JSON: {response.text}")

    return response.parsed


# ---------------------------------------------------------------------------
# The whole pipeline
# ---------------------------------------------------------------------------

def translate(request):
    """Run both steps and package the answer. This is the only public entry."""
    used_tool, idioms = find_idioms(request.text)
    result = do_translation(request, idioms)

    # Take everything Gemini produced and add our two "how did we get here"
    # fields on top.
    return TranslationResponse(
        **result.model_dump(),
        glossary_consulted=used_tool,
        glossary_hits=[idiom["phrase"] for idiom in idioms],
    )


# ===========================================================================
# DEMO  -  run this file directly to watch the agent decide
# ===========================================================================

if __name__ == "__main__":
    EXAMPLES = [
        TranslationRequest(
            text="The meeting starts at nine tomorrow morning in the small room.",
            source_lang="en", target_lang="Spanish", tone="formal",
        ),
        TranslationRequest(
            text=(
                "Break a leg tonight! The presentation is a piece of cake, "
                "but don't spill the beans about the merger."
            ),
            source_lang="en", target_lang="Spanish", tone="casual",
        ),
    ]

    print("\n" + "=" * 74)
    print("STEP 4  -  The agent decides, then translates")
    print("=" * 74)

    for number, request in enumerate(EXAMPLES, start=1):
        print("\n" + "-" * 74)
        print(f"EXAMPLE {number}   {request.source_lang} -> {request.target_lang}   (tone: {request.tone})")
        print("-" * 74)
        print(f"IN    {request.text}\n")

        # Run the two steps separately here, so you can narrate each one.
        # translate() below does exactly this, just without the commentary.
        used_tool, idioms = find_idioms(request.text)

        if used_tool:
            print(f"STEP 1  agent asked to look up: {', '.join(i['phrase'] for i in idioms)}")
        else:
            print("STEP 1  agent called nothing - it found no idioms here")
            print("        (so the glossary was never even queried)")

        result = do_translation(request, idioms)
        print(f"\nOUT   {result.translation}\n")
        print(f"STEP 2  confidence      {result.confidence.value}")
        print(f"        why             {result.confidence_reason}")
        print(f"        tone preserved  {result.tone_preserved}")

        if result.idioms_flagged:
            print(f"\n        idioms flagged ({len(result.idioms_flagged)})")
            for flag in result.idioms_flagged:
                print(f"          - {flag.phrase}")
                print(f"              problem  {flag.literal_issue}")
                print(f"              handled  {flag.suggested_handling}")
        else:
            print("        idioms flagged  none")

    print("\n" + "-" * 74)
    print("Same code both times. The only difference is what the agent CHOSE.")
    print("That choice is what makes this an agent and not a function call.")
    print("-" * 74 + "\n")
