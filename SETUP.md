# Setup guide (start here)

A step-by-step guide to running the Intelligent Multi-Model Router on your own
machine. No prior knowledge of the project is assumed.

**It needs no API key, no account, and no internet connection** once installed.
It ships with a built-in offline simulator, so you can see everything it does
without spending anything.

Takes about 5 minutes.

---

## What this thing does

It decides **which AI model each request should go to**. Sending every request
to the most powerful model wastes money on the easy ones; sending everything to
the cheapest model fails the hard ones. This picks the cheapest model that is
genuinely good enough for each individual request, and shows you exactly why it
chose what it chose.

It also **compresses prompts** — rewriting them to use fewer tokens without
changing what they ask for (measured: 55% fewer tokens on a wordy example).

---

## Step 1 — Install Python

Skip this if you already have Python 3.11 or newer.

1. Go to <https://www.python.org/downloads/>
2. Download the latest Windows installer.
3. Run it. **Tick "Add python.exe to PATH" on the first screen** — this is the
   step everyone misses, and skipping it causes the most common error below.
4. Click "Install Now".

Check it worked. Open **Command Prompt** (Start menu → type `cmd` → Enter) and
run:

```
python --version
```

You should see `Python 3.11.x` or higher. If you see an error instead, see
[Troubleshooting](#troubleshooting).

---

## Step 2 — Get the project

You will have been sent a folder named `llm-router` (probably as a `.zip`).

1. Right-click the zip → **Extract All…**
2. Extract it somewhere simple, like `C:\llm-router` or your Documents folder.
3. Open the extracted folder. You should see `README.md`, `start.bat`, and
   folders named `router`, `config`, and `tests`.

> Avoid folder paths containing `#`, `%`, or very long names — they can confuse
> Python's tooling.

---

## Step 3 — Start it

**The easy way:** double-click **`start.bat`**.

That script creates an isolated Python environment, installs what it needs
(about 30 seconds the first time), starts the server, and opens your browser.
Leave the black window open — closing it stops the server.

**The manual way**, if you prefer to see what is happening. Open a terminal in
the project folder (shift + right-click inside the folder → "Open PowerShell
window here") and run these three, in order:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe -m router.cli serve --port 8090
```

The last one prints `Uvicorn running on http://127.0.0.1:8090` and then appears
to hang. That is correct — it is running and waiting for requests. Press
`Ctrl+C` to stop it.

---

## Step 4 — Open the dashboard

In your browser, go to:

```
http://localhost:8090/
```

> **Important:** you must open it at that address. Do not open
> `dashboard.html` by double-clicking the file — the page needs to talk to the
> running server, and opening it as a file breaks that. It is the single most
> common mistake, and it shows up as "Failed to fetch".

---

## Step 5 — Try these four things

**1. An easy question.** Paste into the prompt box, set the policy dropdown to
`cost_saver`, click **Route**:

```
What is the capital of France?
```

It picks **haiku-4.5**, the cheapest model — about 90% below the most expensive
option. Nothing harder was needed.

**2. A hard question.** Same policy, now paste:

```
Analyse the trade-offs between patching our regression suite's locators and rewriting them, evaluate the risk each option carries for the next release, and derive a recommendation we can defend to the release board.
```

The *same cost-saving policy* now picks **sonnet-5**. Scroll to "Gated out" and
you will see Haiku was removed with the reason
`below_request_quality_bar` — it was not allowed to take this one however cheap
it is. That escalation is the whole point.

**3. Compare every policy.** Click **Compare all policies** on that same hard
question. `quality_first` goes all the way to **opus-5**; `low_latency` reports
that *nothing* can answer it within its 6-second budget. Refusing is deliberate
— better than silently blowing the limit.

**4. Prompt compression.** Set the compression dropdown to `safe`, then Route:

```
I was wondering if you could please kindly provide an explanation of why the deployment failed, due to the fact that the team needs to make a decision prior to the release. Thanks in advance.
```

47 tokens become 21 — a 55% reduction. The page shows the rewritten sentence
under "prompt actually sent", plus every rule that fired:

> Explain why the deployment failed, because the team needs to decide before the release.

Switch to `aggressive` for 18 tokens.

---

## Using it from the command line

If you prefer a terminal to a browser:

```powershell
.\.venv\Scripts\python.exe -m router.cli compare "your question here"
```

```powershell
.\.venv\Scripts\python.exe -m router.cli optimize "your wordy prompt here" --level safe
```

```powershell
.\.venv\Scripts\python.exe -m router.cli models
```

Add `-v` to `route` to see the runners-up and every rejected model with its
reason.

---

## Checking it works

```powershell
.\.venv\Scripts\python.exe -m pytest
```

All 215 tests should pass, offline, in about 10 seconds.

---

## Troubleshooting

### "Failed to fetch" in the browser

Three causes, in order of likelihood:

1. **You opened the HTML file directly** instead of `http://localhost:8090/`.
   Open the address, not the file.
2. **The server stopped.** Check the terminal window — if it is gone, closed,
   or shows a `Ctrl+C` prompt, start it again.
3. **Wrong port.** Make sure the address matches the port the server printed.

### "python is not recognized as an internal or external command"

Python is not on your PATH. Reinstall it and tick **"Add python.exe to PATH"**,
or use the full path to `python.exe`.

### "cannot be loaded because running scripts is disabled on this system"

PowerShell is blocking the activate script. You do not need to activate
anything — just use `.\.venv\Scripts\python.exe` directly, as every command in
this guide does. If you still want to activate, run this first (affects only
that window):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### "[Errno 10048] error while attempting to bind on address"

Port 8090 is already in use — usually by a copy of this server you already
started. Either close that window, or use a different port:

```powershell
.\.venv\Scripts\python.exe -m router.cli serve --port 8091
```

Then browse to `http://localhost:8091/`.

### "No module named router"

You are in the wrong folder. `cd` into the folder that contains `README.md` and
the `router` directory, then try again.

### pip install fails behind a corporate proxy

Ask IT for your proxy address, then:

```powershell
.\.venv\Scripts\python.exe -m pip install --proxy http://your.proxy:8080 -r requirements.txt
```

---

## Things worth knowing

- **The responses are simulated.** Out of the box it runs on a built-in mock
  provider, so the text you get back is placeholder (`[mock:sonnet-5] ...`). The
  *routing decisions, token counts, latencies and costs are all real* — only the
  prose is fake. This is deliberate: the routing logic is the product, and this
  way you can explore it with no key and no spend.
- **Connecting a real model** needs an Anthropic API key and
  `PROVIDER_MODE=live` in a `.env` file. Nothing about how decisions are made
  changes.
- **There is no login.** Run it on your own machine. Do not expose it to a
  network without putting authentication in front of it first.
- **The quality scores in `config/models.yaml` are informed estimates, not
  benchmark results.** They are meant to be tuned against your own evaluation
  data. Read the comments in that file before trusting the numbers.

Full technical detail, design rationale and known limitations are in
[README.md](README.md).
