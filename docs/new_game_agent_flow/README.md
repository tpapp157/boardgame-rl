# Your first game on bgrl: a workflow with coding agents

[Docs index](../README.md)

This guide takes you from a board game's rulebook to a reviewed plan and a
phased task list. A coding agent then works through that list across many
sessions until the game trains on bgrl. You make the decisions. The agent
does the reading, transcribing, planning, reviewing and coding, and writes
everything into files that the next session picks up.

The workflow suits any game: card or board, a square grid, hex map or point
graph, two players or more, hidden information or not, chance or not.
Templates for every file the agent writes are in [`templates/`](templates/).

```
1 Collect ─ 2 Extract ─ 3 Plan ─ 4 Review ─ 5 Revise ─ 6 Task list ─ implementation sessions
   you        agent      agent +   parallel   agent +    agent           agents, in parallel
                         you       agents     you                        where the list allows
                      7 Feedback to bgrl: written throughout, posted at fixed points
```

## Before you start

* **Install bgrl and run the toy game.** Follow [Installation](../start/install.md)
  and [Quickstart](../start/quickstart.md). The second takes a few
  minutes and shows you the self-play cycle on a tiny game. Then skim
  [Concepts](../start/concepts.md).
* **A coding agent.** One that reads and writes files and runs commands,
  such as Claude Code. Phase 4 runs several reviewers at once. If your agent
  cannot spawn subagents, run each reviewer in its own fresh session.
* **A workspace.** Keep a clone of bgrl next to your game's project, so
  the agent can read bgrl's docs and code:

  ```
  workspace/
    bgrl/          git clone of bgrl (installed with pip install -e)
    mygame/        your game's project, its own git repository
  ```

  Start the agent in `workspace/`, or in `mygame/` with access to
  `../bgrl`. The prompts below assume that layout.
* **Copyright.** Rulebooks, card text and board art belong to their
  publishers. Keep `source/` and the transcribed images out of any public
  repository (add them to `.gitignore`), and check the publisher's terms
  before you share game data.

## Conventions

* **Project layout.**

  ```
  mygame/
    source/               originals (PDF, images, links) + *_raw.txt extractions
    data_transcription/   transcribed data, cropped images, check scripts, renders
    docs/
      SOURCES.txt  RULES.txt
      <P>_PROJECT_PLAN.txt  (the previous version is kept as _v1)
      reviews/REVIEW_<letter>_<ROLE>.txt
      <P>_00_INDEX.txt .. <P>_NN_TASKS.txt  PROGRESS.txt  RULES_COMPLIANCE.txt
      BGRL_FEEDBACK.txt
    <package>/  tests/  runs/  tools/      (from phase 6 on)
  ```

* **Task prefix `<P>`.** Two or three letters for your game (`EG` for
  "Example Game"). Tasks are `EG-01`, `EG-02`, and a task that is split
  becomes `EG-03a` and `EG-03b`.
* **IDs.** Rules are `R<n>`, house rules `H<n>` (your rulings on gaps in
  the rulebook), decisions `D<n>`, open questions `Q<n>`, review findings
  `<letter><n>` (A1, B7), feedback critiques `C<n>` and positives `P<n>`.
  An ID is never reused. An entry that turns out wrong is marked RETRACTED
  or REJECTED with the reason, and kept.
* **Evidence.** A claim about code cites `file:line`, a test name, an error
  message, or a run id and cycle. It is marked VERIFIED (checked) or
  SUSPECTED (with the task that will check it).
* **Defaults instead of waiting.** Every decision and open question carries
  a recommended default. Work goes ahead on the default until you override
  it, and every override is recorded in `PROGRESS.txt`.
* **Plain text.** Plans are `.txt` files wrapped at about 78 columns, with
  numbered sections, so they diff cleanly and agents can cite
  "plan sec 7.2".
* **bgrl stays untouched.** A game task never edits bgrl. When bgrl gets in
  the way, the agent finds a workaround in the game package and records the
  problem in `BGRL_FEEDBACK.txt` (phase 7). That file is how bgrl improves.

## Phase 1: collect materials (you)

**Goal.** Everything the agent needs is in `mygame/source/`.

1. Put in `source/`:
   * the rulebook. A PDF with real, selectable text is much better than a
     scan. If you only have a scan, say so.
   * any rules reference, FAQ, errata or living rules, and which one wins
     when they disagree;
   * player aids, the scenario or setup book, strategy guides;
   * images of the components. A clean top-down photo or scan of the board
     matters most, then cards, tiles, tracks and dice faces.
   * links: the game's BoardGameGeek files page, the publisher's page, and
     any digital version whose data could be reused.
2. Optionally write a few lines on scope and what you want. For example:
   expansions in or out, player counts, variants, whether you want to play
   against the trained agent, and what you hope to learn. Otherwise the
   agent asks in phase 3.

**Exit gate.** The materials are in `source/`. Anything you know is missing
is listed.

## Phase 2: extract and transcribe (agent)

**Goal.** The rules and component data as text, each item marked with how
far it can be trusted.

> **Prompt.** Read `bgrl/docs/new_game_agent_flow/README.md`, phase 2. The materials
> are in `mygame/source/`. Extract the text of every document, write
> `docs/RULES.txt` as numbered rules, and transcribe the board, card and
> component data shown in images into `data_transcription/`. Use the
> templates `01_SOURCES.txt`, `02_RULES.txt` and `02_TRANSCRIPTION.txt`.
> Give every item a confidence level, and render what you transcribed so I
> can check it against the original.

Steps:

1. **Text.** Extract each PDF to `source/<name>_raw.txt`. PyMuPDF
   (installed with bgrl's `play` extra) extracts text and embedded images.
   pdfplumber helps with tables. Pages that contain only images are read
   visually and transcribed. Record each tool and each problem in
   `docs/SOURCES.txt`.
2. **Rules.** Write `docs/RULES.txt`: the rules cleaned and numbered
   `R01..Rnn` in rulebook order, with the page or section of each.
   Component counts and table values read from the artwork go in too. Do
   not interpret anything yet. Ambiguities and missing rules go in the
   file's GAPS section, and phase 3 turns them into house rules.
3. **Data.** Transcribe into `data_transcription/`:
   * board geometry: cells or nodes, adjacency, terrain, coordinates;
   * cards, with every field;
   * tracks, setup tables and scenarios.

   Mark each item with a confidence: HIGH (read clearly from a clean
   source), MED (inferred, or read from an unclear source) or LOW (a
   guess).
4. **Verify.**
   * Check invariants: counts, symmetry, connectivity, and totals that the
     rulebook states.
   * Cross-check against a second source where one exists.
   * Render the board and any other spatial data as PNG or SVG, so you can
     compare it with the original.
5. **Ask.** End with a short list of the LOW and MED items for you to check,
   and any material that is missing.

**Exit gate.** You have compared the render with the original and checked
the LOW items, or accepted them as provisional. `RULES.txt` exists.

**Choices.** Data the first phases do not need, such as expansions,
campaigns or full card text, can be transcribed later as an early
implementation task.

## Phase 3: high-level plan (agent, then you)

**Goal.** A plan that a reviewer can judge without reading the rulebook.

> **Prompt.** Read `bgrl/docs/new_game_agent_flow/README.md`, phase 3. Read the bgrl
> docs it lists, `mygame/docs/RULES.txt` and the transcriptions. Write
> `mygame/docs/<P>_PROJECT_PLAN.txt` from template `03_PROJECT_PLAN.txt`,
> start `mygame/docs/BGRL_FEEDBACK.txt` from template
> `07_BGRL_FEEDBACK.txt`, then ask me the questions that block the design.

Steps:

1. **Read bgrl.**
   * Docs: [concepts](../start/concepts.md), [adding a game](../adding_a_game.md),
     [designing an encoder](../designing_an_encoder.md),
     [running](../running.md), [evaluation](../evaluation.md),
     [testing](../testing.md), and the declarations section of
     [dashboard](../dashboard.md).
   * The docstrings of `bgrl/core/game.py` and `bgrl/core/schema.py`.
   * The bundled games in `bgrl/games/`, the smallest complete examples.
   * Open issues and discussions on the bgrl repository that mention a
     feature the game will need.
2. **Write the plan** from the template. Mark a section that does not apply
   `N/A`, with one line saying why: reviewers check that it was considered.
   These sections matter most:
   * **What is new for bgrl.** For each trait of the game (map geometry,
     player count, hidden information, chance, kinds of action, game
     length, card text), whether bgrl already supports it, and where.
   * **Decisions `D<n>`.** Options, a recommended default, and why. Cover
     scope, board representation, action space, encoder, how outcomes are
     scored and valued, and the training stages.
   * **House-rule register `H<n>`.** One ruling per gap in `RULES.txt`,
     with a spec key where a switch would help.
   * **Traps.** Bad equilibria self-play is likely to find in this game:
     never acting, stalling, resigning early, collapsing onto a few
     choices. Name the metric that would show each one.
   * **First-phase variant.** The smallest version of the game that can be
     trained end to end, so training starts early. For example, fewer
     players, no hidden information, a smaller board, or a subset of the
     cards.
3. **Begin `BGRL_FEEDBACK.txt`** with any problem in bgrl itself that the
   reading turned up. Apply the test in
   [phase 7](#what-belongs-in-the-feedback) first. Often the list is still
   empty here.
4. **Ask you** only the questions whose answer changes the design, each
   with its default. Typical ones: scope and variants, ambiguous rules,
   player counts, your hardware and time budget, and your goal. Then ask
   you to read the plan.

**Exit gate.** You have answered the blocking questions or accepted the
defaults, and you have read the plan.

## Phase 4: parallel review (agents, read-only)

**Goal.** Independent critique while changes are still cheap: before any
code exists.

Start several reviewers at once, each with one role. Reviewers read and
write their report, nothing else: they change no other file and write no
code.

| Reviewer | Focus | When |
| --- | --- | --- |
| A Architecture | engine design and correctness, gaps in the rules, fit with bgrl, task sizes | always |
| B RL | action space, encoder, rewards and shaping, traps, curriculum, evaluation, compute | always |
| C Rules | every rule against the plan, the house rules and the transcriptions | many rules or exceptions |
| D Performance | decisions per game, throughput, memory | long games, large state |
| E Play/UI | interactive play, rendering, external agents | if you want to play against it |
| F Domain | an expert in the genre: wargames, economic games, trick-taking games | your choice |

> **Prompt** (send it once per reviewer, all in one message, so they run in
> parallel). You are Reviewer `<letter>`, `<role>`. Read
> `bgrl/docs/new_game_agent_flow/README.md`, phase 4. Review
> `mygame/docs/<P>_PROJECT_PLAN.txt` with this focus: `<focus>`. Read the
> plan in full, the sources and transcriptions you need, the bgrl docs, and
> the bgrl code the plan relies on. Cite `file:line` and rule numbers.
> Write `mygame/docs/reviews/REVIEW_<letter>_<ROLE>.txt` from template
> `04_REVIEW.txt`. It covers what is right, what is wrong, and what is
> missing, with a severity and evidence for each finding. Do not change any
> other file, and do not write code.

**Exit gate.** Every review exists and has an executive summary.

## Phase 5: revise the plan (agent, then you)

> **Prompt.** Read `bgrl/docs/new_game_agent_flow/README.md`, phase 5. Fold the reviews
> in `mygame/docs/reviews/` and my answers into version 2 of the plan.

1. Copy the plan to `<P>_PROJECT_PLAN_v1.txt`, and edit the main file.
2. Add `0. CHANGES IN v2` and a review disposition (template
   `05_DISPOSITION.txt`). Every finding gets one of these outcomes:
   * APPLIED, saying where;
   * APPLIED-MODIFIED, saying how and why;
   * DEFERRED, to a named task;
   * REJECTED, saying why;
   * a question for you.
3. Add the reviewers' rules gaps to the house-rule register, and their
   traps to the traps section.
4. Move the bgrl problems the reviewers found into `BGRL_FEEDBACK.txt`, if
   they pass the test in [phase 7](#what-belongs-in-the-feedback).
5. Ask you the remaining questions, and for your approval.

**Exit gate.** You approve version 2. This is the first point to post
feedback (phase 7).

## Phase 6: detailed plan and task list (agent)

**Goal.** Tasks that each fit one session, with clear dependencies, grouped
into phases that each end in something you can train or test.

> **Prompt.** Read `bgrl/docs/new_game_agent_flow/README.md`, phase 6. Turn the
> approved `mygame/docs/<P>_PROJECT_PLAN.txt` into the detailed docs and
> task list, using the templates `06_*.txt`.

1. **Topic docs** `<P>_01..<P>_NN`, split the way your game splits. A
   common split is: rules engine, board and data, encoder and model, game
   module with training and evaluation, interactive play. The rules engine
   doc includes derived facts, such as the maximum number of decisions in
   a game and why the game always ends. Each doc is precise enough to code
   from.
2. **`<P>_00_INDEX.txt`**: the map of the docs, the goal, the final
   decisions, the package layout, and the session protocol.
3. **`<P>_NN_TASKS.txt`**: the dependency graph and one entry per task.
   * Size S is 1-2 hours and M is half a day. A task that would be larger
     is split before anyone starts it.
   * Each task names its spec sections, files and tests, and has a
     "done when" that can be checked.
   * Tasks that can run in parallel are grouped into **lanes** (for
     example `engine`, `data`, `bots`, `ui`). Tasks in different lanes
     touch different files.
   * Each phase ends in something you can train or test. A typical order:
     1. **Scaffold.** The package, a first run file and a smoke test.
     2. **Minimal variant.** Engine, encoder and module for the first-phase
        variant. The conformance kit (`bgrl-test`) passes, scripted bots
        exist, a CPU smoke run works, and a short GPU run beats the random
        bot.
     3. **Full rules.** Every rule in `RULES_COMPLIANCE.txt` is
        implemented, and training continues on the full game.
     4. **Scaled training and evaluation.** Training stages with behaviour
        gates, and a final tournament.
     5. **Extras.** Interactive play and rendering, ablations, research
        questions.
4. **`PROGRESS.txt`** and **`RULES_COMPLIANCE.txt`**: start them from the
   templates.

**Exit gate.** Every task in the first two phases has a "done when" that
can be checked, and the dependency graph has no cycles.

## Implementation sessions

Each session does one task, following the protocol written into
`<P>_00_INDEX.txt`:

* **Start.** Read the index, the CURRENT STATUS block in `PROGRESS.txt`,
  the task's entry, and the doc sections the task cites.
* **Claim.** Change the task's marker from `[ ]` to
  `[~] (session <date>, <agent>)`. One agent per task. Agents running at
  the same time take tasks in different lanes.
* **Finish.** The task's tests pass and its marker becomes `[x]`. Append a
  PROGRESS entry and refresh CURRENT STATUS. Update `RULES_COMPLIANCE.txt`
  for the rules the task implemented, and `BGRL_FEEDBACK.txt` if the task
  ran into bgrl itself ([what belongs there](#what-belongs-in-the-feedback)).
* **Block.** Set the marker to `[!]` and write the reason in PROGRESS.

> **Prompt.** Read `mygame/docs/<P>_00_INDEX.txt` and follow its session
> protocol. Take task `<P>-nn` (or: the next task in lane `<lane>` that
> nothing blocks).

Start each session fresh. The files hold everything a session needs, so a
long chat history adds nothing. When a training run is going, record the
run id and its numbers in PROGRESS, so the next session can carry on.

## Phase 7: feedback to bgrl (throughout)

`mygame/docs/BGRL_FEEDBACK.txt` (template `07_BGRL_FEEDBACK.txt`) tells the
bgrl maintainers what to fix and what to keep. It holds:

* **critiques** `C<n>`: bugs and gaps in bgrl, confusing bgrl docs, and what
  working around them cost;
* **positives** `P<n>`: what in bgrl saved time, which error message helped,
  which design proved right. These matter as much as the critiques, because they
  show what must not break.

It is started in phase 3. Every session that runs into bgrl ends by
updating it: new entries, the status of old ones, the summary. When an
entry matches a discussion or issue already open on bgrl, link to it:
a second game hitting the same problem is strong evidence.

### What belongs in the feedback

The file is for the people who maintain bgrl, not a log of the project. An
entry has to pass all three questions:

1. **Would something in bgrl change?** Name the code, setting, error message
   or doc page. If the fix belongs in your game, its data or your tools, it
   is not feedback.
2. **Would it help other games?** Describe the problem without your game's
   name, components or rules: "any game with several decisions per turn". If
   nothing is left, it is not feedback.
3. **Did it happen?** You ran into it, or checked it in bgrl's docs and code.
   A worry about something you have not tried is a risk for the plan.

Everything else is worth keeping, but elsewhere:

| Note | Where it goes |
| --- | --- |
| Trouble with the rulebook, scans, images or transcription | `SOURCES.txt` |
| Unclear rules, and how you model a rule | the plan: house rules and decisions |
| Worries, and things to measure later | the plan: risks and traps |
| Bugs in your game, workflow lessons, tuning results | `PROGRESS.txt` |

Two examples:

* **Not feedback:** "The rulebook prints icons inside its sentences, so text
  extraction loses them, and the board is split over two pages. The guide
  should explain how to stitch the images." It is true and it cost time, but
  it is about one rulebook. bgrl does not read rulebooks, and no change to it
  would help the next game. It goes in `SOURCES.txt`.
* **Feedback:** "Value targets outside the configured range are clipped
  without a warning. This affects every game with large scores." It names
  something in bgrl, applies to other games, and was checked in the code.

This guide is part of bgrl too, but the same questions apply. Report a step
that is wrong, contradictory or impossible to follow, not a recipe for the
materials of one game.

A few solid entries are worth more than a long list. An empty list is a fine
result.

### Posting feedback

Feedback goes to the bgrl repository's **Discussions**, category
**Game feedback**, which has a form for it:

* **One discussion per game,** titled `[<P>] <Game> - bgrl feedback`. The
  first post fills in the form:
  * the game and the bgrl version;
  * what is new about the game for bgrl;
  * the summary section;
  * every open HIGH and MED entry, in full;
  * a copy of the file, attached, without the entries retracted as
    game-specific.
* **Later posts** are comments on the same discussion, containing only what
  changed: new entries, and changes of status (FIXED, RETRACTED,
  WORKAROUND).
* **When to post:**
  * after the plan's version 2 is approved;
  * at the end of each implementation phase;
  * at once, for a new HIGH entry.
* **Check the entries first.** Before each post, the agent goes through every
  open entry with the [three questions](#what-belongs-in-the-feedback). One
  that fails is marked `RETRACTED (game-specific)`, its content moves to the
  right file, and it is left out of the post.
* **You approve every post.** A post is public. The agent drafts it in
  `docs/feedback_post_<date>.md`, and you post it, or tell the agent to
  post it with `gh` if it has access. The GitHub API cannot attach files,
  so an agent that posts puts the full file in comments, one section per
  comment, under GitHub's limit of about 65,000 characters per post.
* **Clear bugs** with a small way to reproduce them can also go straight to
  an Issue. Link it from the feedback entry.
* **Replies.** When a maintainer answers or opens an issue, record the
  link in the entry's `Status` and `History`. When a fix is released,
  re-check the entry and mark it FIXED.

## Templates

| File | Phase | Becomes |
| --- | --- | --- |
| [01_SOURCES.txt](templates/01_SOURCES.txt) | 1-2 | `docs/SOURCES.txt` |
| [02_RULES.txt](templates/02_RULES.txt) | 2 | `docs/RULES.txt` |
| [02_TRANSCRIPTION.txt](templates/02_TRANSCRIPTION.txt) | 2 | `data_transcription/<TOPIC>.txt` |
| [03_PROJECT_PLAN.txt](templates/03_PROJECT_PLAN.txt) | 3, 5 | `docs/<P>_PROJECT_PLAN.txt` |
| [04_REVIEW.txt](templates/04_REVIEW.txt) | 4 | `docs/reviews/REVIEW_<letter>_<ROLE>.txt` |
| [05_DISPOSITION.txt](templates/05_DISPOSITION.txt) | 5 | the first section of plan v2 |
| [06_INDEX.txt](templates/06_INDEX.txt) | 6 | `docs/<P>_00_INDEX.txt` |
| [06_TASKS.txt](templates/06_TASKS.txt) | 6 | `docs/<P>_NN_TASKS.txt` |
| [06_PROGRESS.txt](templates/06_PROGRESS.txt) | 6+ | `docs/PROGRESS.txt` |
| [06_RULES_COMPLIANCE.txt](templates/06_RULES_COMPLIANCE.txt) | 6+ | `docs/RULES_COMPLIANCE.txt` |
| [07_BGRL_FEEDBACK.txt](templates/07_BGRL_FEEDBACK.txt) | 3+ | `docs/BGRL_FEEDBACK.txt` |

In the templates, `<angle brackets>` are to be filled in. Lines starting
with `#` are instructions to the agent and are left out of the output.
"Owner" means you, the person the game project belongs to.
