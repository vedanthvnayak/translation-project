# Quick Language Translator Microservice

GenAI Curriculum Part 1 — Quick Capstone **#12**. Translates short text into a
target language and flags idioms that would break if translated literally.

Five small files, heavily commented. Built to be read as much as run.

## Do we actually need n8n?

Worth answering honestly, because the answer is not the same for both questions.

**For the software: no.** The FastAPI service is complete on its own. n8n's
entire job in this project is the last step — take the JSON and send it to
Telegram. That is six lines of Python:

```python
import httpx

httpx.post(
    f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
    json={"chat_id": CHAT_ID, "text": result.translation},
)
```

**For the capstone: yes.** Module 3 *is* n8n, and #12 is specified as touching
all five modules. Drop it and you are submitting a four-module project.

**What n8n actually buys you here:** nothing, for a single delivery step. It
starts earning its keep when you want to fan out to Sheets *and* email *and*
Slack without writing three integrations, or when you need a schedule — which
is why projects #11 and #14 in the same doc lean on it much harder than this
one does.

Practical consequence: **build and demo the whole thing without n8n first**
(`python -m app.step4_agent` needs no server and no workflow), then bolt n8n on at
the end for the module credit. Do not let a broken Telegram node block you from
seeing the translator work.

## The five steps

The files are numbered in the order you read and run them. **Each one runs on
its own** and prints a demo of just that piece:

Run them from the `code/` folder. Either form works — `python app/step1_gemini.py`
or `python -m app.step1_gemini`.

| Run this | What you see | Module |
|---|---|---|
| `python -m app.step1_gemini` | Is the key alive, and what *is* an embedding — two phrases with no shared words scoring closer than two that look similar | — |
| `python -m app.step2_glossary` | **The Chroma demo.** Real distances, why "no match" doesn't exist, and what a bad cutoff costs you | M4 |
| `python -m app.step3_models` | Validation accepting and rejecting, plus the shape Gemini is forced into. No API key needed | M2 |
| `python -m app.step4_agent` | **The money shot.** Same code twice — the agent calls nothing on literal text, three lookups on idiomatic text | M1, M5 |
| `python -m app.step5_api` | The service, plus auto-generated docs at `/docs` | M3 boundary |

Then `n8n/` for Module 3 proper.

## Setup

```bash
cd code
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env      # paste your key from aistudio.google.com/apikey
```

Then just walk the steps in order:

```bash
python app/step1_gemini.py
python app/step2_glossary.py
python app/step3_models.py
python app/step4_agent.py
python app/step5_api.py      # starts the server; Ctrl-C to stop
```

Each file carries a two-line `sys.path` bootstrap so both forms work. Without
it, running a file directly fails with *"attempted relative import with no known
parent package"* — a file run on its own has no package for `from .x import y`
to be relative to.

## The one idea to understand

The brief says the glossary is retrieved *"when relevant."* Two readings:

- **Always retrieve, let the prompt ignore weak hits.** Quicker to write, but
  nothing is deciding — you moved the choice into the prompt where you cannot
  observe or test it.
- **Give the agent a tool and let it choose.** What's implemented. On literal
  text the model calls nothing and retrieval never runs.

Run `step4_agent` and watch `glossary_consulted` flip between the two examples.
That flip is the whole of Module 5.

### Why Gemini is called twice

Gemini will not accept `tools` and `response_schema` on the same request. You
get tool-calling **or** a guaranteed JSON shape, not both:

```
find_idioms()     tools=[lookup_idioms]         -> agent decides
do_translation()  response_schema=Translation…  -> typed output
```

Splitting the call is what buys both. This is the detail most people hit the
hard way on their first build.

### The number worth measuring

`MAX_DISTANCE = 0.30` in `step2_glossary.py` is measured, not guessed:

```
real match, exact phrase    0.16 – 0.22
real match, paraphrased     0.25 – 0.28
------------------------- the gap -------------------------
nearest WRONG idiom         0.32 – 0.40
unrelated text              0.37 and up
```

`step2_glossary` runs that comparison live, then shows what `0.65` does: three
searched phrases return **seven** idioms, four of which were never in the
sentence.

## Wiring up n8n (Module 3)

Self-host only — n8n Cloud is a 14-day trial. `npx n8n` or Docker.

Two workflow files ship here:

| File | Nodes | Credentials needed |
|---|---|---|
| `n8n/translator_workflow.json` | Webhook → HTTP → Code | **none** — start here |
| `n8n/translator_workflow_telegram.json` | …plus Telegram | a @BotFather token |

The base workflow needs no credentials at all, so a missing bot token cannot be
the thing that breaks your demo.

**If you already have a workflow open**, don't import — importing creates a
*second* workflow. Instead: click the canvas, `⌘A`, `Delete`, then paste the new
JSON with `⌘V`. The nodes arrive already wired.

### When to call it, and how

n8n calls *your* service, so it is the last thing you start:

```
TERMINAL 2   python app/step5_api.py          # n8n has nothing to call without this
N8N CANVAS   click "Execute workflow"          # arms the test webhook
TERMINAL 1   curl the test webhook             # below
```

Three ways to trigger it, and they behave differently:

| How | Needs | Behaviour |
|---|---|---|
| `POST /webhook-test/translate` | click **Execute workflow** first | **One shot.** Canvas animates node by node. Use this to demo. |
| `POST /webhook/translate` | workflow toggled **Active** | Unlimited, but silent — results land in the **Executions** tab. |
| **Execute workflow** button alone | pinned data on the Webhook node | No curl needed. Fallback if your terminal isn't on screen. |

> **The trap:** the test webhook is one shot. Clicking *Execute workflow* arms it
> for exactly ONE request, then it deregisters. Your second `curl` returns 404
> — *"the requested webhook is not registered"*. That is not a broken workflow;
> click **Execute workflow** again before every call. Verified: first call 200,
> next call 404.

Fire the test webhook:

```bash
curl -X POST localhost:5678/webhook-test/translate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Break a leg, but do not spill the beans.","source_lang":"en","target_lang":"Spanish"}'
```

Nothing needs a public URL: n8n only *sends* outward, and you drive the inbound
webhook yourself.

### If the webhook returns 500

Two causes, both fixed in the current JSON:

- **Use `127.0.0.1`, not `localhost`, in the HTTP node.** Node 17+ (which n8n
  runs on) resolves `localhost` to IPv6 `::1` first, while uvicorn listens on
  IPv4 only — so `http://localhost:8000` fails with `ECONNREFUSED ::1:8000`.
  The workflow JSON uses `http://127.0.0.1:8000/translate`. Binding uvicorn to
  `::` does *not* fix this: on macOS that listens on IPv6 only and breaks every
  `curl` aimed at `127.0.0.1`.
- **`host.docker.internal:8000` does not resolve** unless n8n runs inside
  Docker. Use it only if you actually run n8n in a container.
- **A Telegram node with no credentials fails the whole run.** That is why
  Telegram now lives in a separate file.

Other symptoms:

- **404 "not registered"** — you didn't click **Execute workflow**, or you used
  `/webhook/` instead of `/webhook-test/`. The production URL only works when the
  workflow is toggled Active.
- **Connection refused in the HTTP node** — uvicorn isn't running.

For the Telegram version, set the chat id *before* starting n8n or the expression
resolves silently to nothing:

```bash
TELEGRAM_CHAT_ID=123456789 npx n8n
```

## What was verified, and what wasn't

Run against `google-genai==2.19.0` and `chromadb==1.5.9`, **with a live API key**:

- ✅ End to end against the real API — both demo examples, the FastAPI endpoint, and the agent's tool-calling decision
- ✅ `MAX_DISTANCE` measured rather than guessed: real matches land at 0.16–0.27, the nearest noise at 0.33. See the comment in `step2_glossary.py`
- ✅ Paraphrase retrieval — `"wish me luck"` still finds `"break a leg"` at 0.2729
- ✅ Confidence genuinely drops off `high` on an untranslatable pun (three runs: LOW, MEDIUM, MEDIUM)
- ✅ Pydantic rejects empty text, over-length text, malformed languages; same-language guard returns 400
- ✅ `find_idioms()` against mocked replies: duplicates collapse, a call with no `phrase` argument doesn't crash
- ✅ Glossary builds 8 entries in memory and writes nothing to disk
- ✅ Missing key exits with setup instructions and no traceback

**Not done:**

- ⚠️ The n8n workflow was never imported and executed. The fix for the 500 is a strong inference (no Docker container found, so `host.docker.internal` cannot resolve), not a confirmed result — the curl above is where you confirm it.
- ⚠️ The Telegram node has never run with real credentials.

### A trade-off worth knowing about

At `MAX_DISTANCE = 0.30`, the paraphrase `"don't tell anyone the secret"` lands at
0.3192 and gets filtered out, even though it does mean *let the cat out of the
bag*. Tight enough to reject noise means occasionally clipping a loose
paraphrase. Raise the cutoff and you buy recall at the cost of precision — the
`0.65` demo shows exactly what that costs.

## Layout

```
code/
├── app/
│   ├── step1_gemini.py     API key, model names, embed() + what an embedding is
│   ├── step2_glossary.py   M4 — in-memory Chroma search, measured cutoff
│   ├── step3_models.py     M2 — Pydantic shapes (no API key needed)
│   ├── step4_agent.py      M1 + M5 — prompts, the tool, both Gemini calls
│   └── step5_api.py        FastAPI, ~50 lines
├── data/idioms.json        the 8 idioms — edit freely
└── n8n/                    two workflows: base (no credentials) and +Telegram
```

Every file ends in an `if __name__ == "__main__":` block that demos just that
file, so you can explain one piece at a time and run it immediately.

## Things to try live

- Add an idiom to `data/idioms.json`, re-run `step2_glossary`, watch it get retrieved.
- `step2_glossary` already shows the `0.65` failure side by side — no editing
  needed. Best thirty seconds in the session.
- Ask for a language with no clean equivalent and check `confidence` actually
  drops. If it never leaves `high`, rule 4 in `TRANSLATE_PROMPT` is what to tune.
