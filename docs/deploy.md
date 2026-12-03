# Demo deployment (Hugging Face Spaces)

The demo runs the Streamlit app on a free CPU Space. The GitHub workflow
`.github/workflows/deploy-space.yml` publishes the repository to the Space, on demand
(Actions tab, "Deploy to Hugging Face Spaces", "Run workflow") or whenever `main` moves.

## One-time setup

1. **Space**: on huggingface.co, create a Space (SDK: Streamlit, hardware: CPU basic,
   visibility of your choice). Its id is `owner/name`.
2. **Space settings, "Variables and secrets"**:

   | Name | Kind | Value |
   |---|---|---|
   | `GEMINI_API_KEY` | secret | the Google AI Studio key |
   | `LLM_PROVIDER` | variable | `gemini` |
   | `GEMINI_MODEL` | variable | the model id used locally |
   | `LLM_CACHE` | variable | `off` |

   No `LLM_FALLBACKS`: there is no Ollama on the Space.
3. **Hugging Face token**: Settings, Access Tokens, new token with the `write` role.
4. **GitHub repository settings**, "Secrets and variables", "Actions":
   - secret `HF_TOKEN`: the token above;
   - variable `HF_SPACE`: the Space id `owner/name`.

   Without `HF_SPACE` the workflow does nothing, so forks and the CI are unaffected.

## What happens on the Space

- Dependencies install from `requirements.txt` (CPU build of torch).
- On the first game, the app downloads the NLI model (about 0.7 GB) and the sentence
  encoder, and trains the intent classifier from `data/intents/train.yaml` (about a minute),
  because `models/` is not versioned. Later games reuse them until the Space restarts.
- The SQLite database lives on the Space's ephemeral disk: ratings and history are lost
  when the Space restarts, which is fine for a demo.
- Each player message costs one Gemini request, two when a reply is regenerated: the free
  daily quota (`docs/evaluation.md`) allows several full games per day. Run
  `python -m alibi.llm.health` locally before a demo to check the key and the quota.

## Check

Open the Space URL, enter a name, start The Blackwood Inheritance and ask the housekeeper
"Where were you this evening?": the reply reveals the locked music room in the notebook.
