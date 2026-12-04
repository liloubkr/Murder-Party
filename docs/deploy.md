# Demo deployment (Streamlit Community Cloud)

The demo, <https://murder-party.streamlit.app/>, runs on Streamlit Community Cloud, free and connected to the public GitHub
repository: it redeploys by itself whenever `main` moves. (Hugging Face Spaces was the
first plan, but new Spaces no longer offer the Streamlit SDK and Docker Spaces are paid.)

## One-time setup

1. <https://share.streamlit.io>, sign in with GitHub.
2. **Create app**, "Deploy a public app from GitHub":
   - repository `liloubkr/Murder-Party`, branch `main`;
   - main file path `app/streamlit_app.py`;
   - app URL of your choice.
3. **Advanced settings**:
   - Python version **3.11** (the project requires it);
   - **Secrets** (TOML; top-level keys reach the app as environment variables):

     ```toml
     LLM_PROVIDER = "gemini"
     GEMINI_API_KEY = "..."
     GEMINI_MODEL = "gemini-3.5-flash-lite"
     LLM_CACHE = "off"
     NLI_ENABLED = "off"
     ```

   No `LLM_FALLBACKS`: there is no Ollama on the platform.
4. **Deploy**.

## What happens on the platform

- Dependencies install from `requirements.txt` (CPU build of torch), 5 to 10 minutes the
  first time.
- On the first game the app downloads the sentence encoder and trains the intent
  classifier from `data/intents/train.yaml` (about a minute), because `models/` is not
  versioned. Later games reuse it until the app restarts.
- **NLI is off by default**: the free tier allows about 2.7 GB of memory, which torch plus
  the 0.7 GB NLI model may exceed. Everything else works without it: canonical answers,
  evidence and lie-breaking, confessions, guards, intent classifier. To try it, set
  `NLI_ENABLED = "on"` in the app's Settings, Secrets; if the app runs out of memory, set
  it back.
- The SQLite database lives on the app's ephemeral disk: ratings and history are lost when
  the app restarts or sleeps, which is fine for a demo. Apps without traffic for a while go
  to sleep and wake up on the next visit.
- Each player message costs one Gemini request, two when a reply is regenerated: the free
  daily quota allows several full games per day. Run `python -m alibi.llm.health` locally
  before a demo to check the key and the quota.

## Check

Open the app URL, enter a name, start The Blackwood Inheritance and ask the housekeeper
"Where were you this evening?": the reply reveals the locked music room in the notebook.
