"""
STEP 5 of 5  -  The web API. A door that n8n can knock on.

    Run me:   python app/step5_api.py
    or:       python -m app.step5_api
    or:       uvicorn app.step5_api:app --reload --port 8000

Nothing about the translator changes in this file. Steps 1-4 already did all
the real work. All this does is:

    receive HTTP  ->  hand off to step 4  ->  turn failures into status codes

That is genuinely all a "microservice" is here. The interesting consequence is
that FastAPI reads the Pydantic classes from step 3 and generates a complete
interactive API documentation page for free - open localhost:8000/docs after
starting this and click around.
"""

# ---------------------------------------------------------------------------
# Lets you start this file EITHER way:
#
#     python -m app.step5_api      <- runs it as part of the "app" package
#     python app/step5_api.py      <- runs the file directly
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

from fastapi import FastAPI, HTTPException

from app.step3_models import TranslationRequest, TranslationResponse
from app.step4_agent import translate

app = FastAPI(
    title="Quick Language Translator",
    description="Translates short text and flags idioms that resist literal translation.",
)


@app.get("/health")
def health():
    """
    An "is it alive?" check.

    The first thing to curl when something is not working, and the thing n8n
    can poll to know the service is up.
    """
    return {"status": "ok"}


@app.post("/translate", response_model=TranslationResponse)
def translate_endpoint(request: TranslationRequest):
    """
    The only endpoint that does real work.

    By the time this function starts, FastAPI has ALREADY run every validator
    from step 3. Bad input never reaches this line - it gets an automatic 422
    response instead, and we never spend a model call on it.
    """
    # A check Pydantic cannot do, because it involves two fields at once
    # rather than one field on its own.
    if request.source_lang.lower() == request.target_lang.lower():
        raise HTTPException(400, "source_lang and target_lang are the same")

    try:
        return translate(request)
    except Exception as error:
        # Network trouble, an exhausted quota, or a malformed model reply all
        # land here. A 502 with the reason attached is far kinder to whoever
        # is debugging than a stack trace buried in the server log.
        raise HTTPException(502, f"translation failed: {error}")


# ===========================================================================
# DEMO  -  run this file directly to start the server
# ===========================================================================

if __name__ == "__main__":
    import uvicorn

    print("\n" + "=" * 70)
    print("STEP 5  -  Serving the translator over HTTP")
    print("=" * 70)
    print("\n  interactive docs   http://localhost:8000/docs")
    print("  health check       http://localhost:8000/health")
    print("\n  Try it from another terminal:\n")
    print("    curl -s -X POST localhost:8000/translate \\")
    print("      -H 'Content-Type: application/json' \\")
    print("      -d '{\"text\":\"Break a leg! It is a piece of cake.\",")
    print("           \"source_lang\":\"en\",\"target_lang\":\"Spanish\"}'")
    print("\n  Ctrl-C to stop.\n")

    # Bind to IPv4 loopback explicitly.
    #
    # Careful with the address n8n uses to reach this. Node 17+ resolves
    # "localhost" to IPv6 (::1) FIRST, but we are listening on IPv4 only, so
    # an n8n HTTP node pointed at http://localhost:8000 fails with
    # "ECONNREFUSED ::1:8000". Point it at http://127.0.0.1:8000 instead.
    #
    # Binding to "::" instead does not fix it - on macOS that listens on IPv6
    # ONLY, which then breaks every curl aimed at 127.0.0.1.
    uvicorn.run(app, host="127.0.0.1", port=8000)
