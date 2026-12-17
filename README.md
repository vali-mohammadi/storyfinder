<h1 align="center">storyfinder</h1>

<p align="center">
  <b>Finds where one topic ends and the next begins in a long transcript,<br>
  and scores the result against chapters that people made by hand.</b><br>
  <sub>On 60 transcripts and 360 human chapter boundaries, Claude Sonnet scored F1 0.555. A sentence-embedding baseline scored 0.290.</sub>
</p>

<p align="center">
  <a href="https://github.com/vali-mohammadi/storyfinder/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/vali-mohammadi/storyfinder/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="Claude Sonnet 5.5 and Haiku 5.5" src="https://img.shields.io/badge/Claude-Sonnet%205.5%20%7C%20Haiku%205.5-D97757">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

https://github.com/user-attachments/assets/e8f0a34a-ee9f-4b98-9df4-84794653df52

## Try it with your coding agent

Clone the repo, open it in Claude Code or any coding agent, and paste:

```text
Walk me through this repo in 10 minutes. Show real output, not summaries.
1. Read README.md and src/storyfinder/metrics.py. In 5 sentences: how a predicted boundary counts as a hit.
2. Run `uv sync --extra embed`, `uv run storyfinder fetch` and `uv run storyfinder eval`
   (no API key: the model replies are replayed from results/cache). Compare the table with the README.
3. In results/test/per_transcript.csv, take video w1T3iBdE6Qo and list which of sonnet's cuts match.
4. Run `uv run pytest -q` and name the test that checks Pk and WindowDiff against NLTK.
Don't commit, push, or touch files outside this folder.
```

<details>
<summary>A prompt for product managers</summary>

```text
Explain this repository to me like a product manager, no code, under 300 words: what it does to a
transcript, how the score was built and what it can and cannot say, where the model is wrong most
often, and what you would still worry about before cutting real interviews with it.
End with three questions to ask a team that wants to use something like this.
```
</details>

## Results

60 test transcripts from [YTSeg (CC BY)](https://huggingface.co/datasets/retkowski/ytseg-cc-by), with 360 chapter boundaries set by the people who published the videos. A predicted boundary counts when it lands within one sentence of a human one. Run on 13 December 2026.

| System | F1 | 95% CI | Precision | Recall | Cost per transcript |
|---|:-:|:-:|:-:|:-:|:-:|
| random | 0.125 | 0.111 to 0.137 | 0.132 | 0.161 | 0 |
| embedding | 0.290 | 0.248 to 0.330 | 0.218 | 0.586 | 0 |
| haiku | 0.508 | 0.462 to 0.556 | 0.411 | 0.794 | $0.003 |
| **sonnet** | **0.555** | 0.506 to 0.603 | 0.475 | 0.734 | $0.036 |

- **Sonnet beats the embedding baseline by 0.27 F1** (0.22 to 0.31, paired over the same transcripts).
- **Haiku costs less than a tenth as much and is 0.05 behind** (0.01 to 0.08). It finds more human boundaries, but cuts 2.3 times as often as people do.
- **Two things I expected to help did not.** Telling the model the usual chapter length changed nothing (-0.01, interval -0.03 to 0.02). A second pass that re-checks each boundary cost 55% more and was no better (-0.01, interval -0.04 to 0.01).

<details>
<summary>All eight systems, with Pk and WindowDiff</summary>

Higher is better for F1, precision and recall. Lower is better for Pk and WindowDiff.

| System | F1 | 95% CI | Precision | Recall | Exact F1 | Pk | WindowDiff | Cuts per human cut | Cost per transcript |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.125 | 0.111 to 0.137 | 0.132 | 0.161 | 0.043 | 0.495 | 0.584 | 1.81 | 0 |
| even | 0.111 | 0.079 to 0.146 | 0.132 | 0.129 | 0.047 | 0.534 | 0.600 | 1.70 | 0 |
| lexical (TextTiling) | 0.255 | 0.218 to 0.291 | 0.170 | 0.697 | 0.135 | 0.549 | 0.823 | 5.90 | 0 |
| embedding | 0.290 | 0.248 to 0.330 | 0.218 | 0.586 | 0.146 | 0.500 | 0.702 | 3.83 | 0 |
| haiku | 0.508 | 0.462 to 0.556 | 0.411 | 0.794 | 0.367 | 0.361 | 0.488 | 2.28 | $0.003 |
| sonnet | 0.555 | 0.506 to 0.603 | 0.475 | 0.734 | 0.420 | 0.326 | 0.388 | 1.54 | $0.036 |
| sonnet-hint | 0.546 | 0.499 to 0.594 | 0.467 | 0.729 | 0.412 | 0.341 | 0.412 | 1.57 | $0.036 |
| sonnet-hint-2pass | 0.533 | 0.487 to 0.581 | 0.460 | 0.707 | 0.403 | 0.347 | 0.419 | 1.55 | $0.056 |

Every score and every predicted boundary is in [`results/test/per_transcript.csv`](results/test/per_transcript.csv).
</details>

## What happened

One test transcript, `w1T3iBdE6Qo`: 104 sentences, scored with Sonnet.

| Step | |
|---|---|
| **1. The human chapters** | The publisher started 8 chapters, at sentences 10, 26, 39, 46, 58, 64, 87 and 95. |
| **2. The model's cuts** | Sonnet returned 10 cuts, at 4, 12, 23, 26, 39, 58, 64, 83, 90 and 95. |
| **3. The match** | 5 cuts land within one sentence of a human one (26, 39, 58, 64, 95). Precision 0.50, recall 0.625, F1 0.556. |
| **4. The misses** | Sentences 10, 46 and 87 got no cut nearby. Cuts at 4, 12, 23, 83 and 90 have no human boundary. The embedding baseline scores 0.316 on this transcript. |

## How it works

```mermaid
flowchart LR
    Y[YTSeg transcripts<br>human chapters] --> S[Fixed split<br>149 dev, 60 test]
    S --> A[Systems<br>random, even, TextTiling,<br>embedding, Haiku, Sonnet]
    A --> B[Predicted<br>chapter starts]
    B --> M[Boundary F1, Pk,<br>WindowDiff, bootstrap CI]
    S -. human chapters .-> M
```

- **The model call.** Each transcript goes to Claude in one call, one numbered sentence per line. It replies with JSON: the sentence where each chapter starts and a short title. All 300 calls came back as valid JSON.
- **Baselines.** `lexical` is TextTiling on sentences. `embedding` runs the same valley search on `all-MiniLM-L6-v2` sentence embeddings. `random` and `even` set the floor.
- **Metrics.** Headline is boundary F1 with one sentence of tolerance. Pk and WindowDiff are the usual segmentation metrics, and my versions are tested against NLTK. Intervals are bootstrap intervals over transcripts, 2,000 resamples.
- **Replay.** The model replies from my run are stored in `results/cache`, so anyone can rebuild the table without a key.

## Run it

Needs Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). No API key:

```bash
git clone https://github.com/vali-mohammadi/storyfinder && cd storyfinder
uv sync --extra embed
uv run storyfinder fetch        # 14 MB of transcripts
uv run storyfinder eval         # rebuilds the table from results/cache
uv run pytest -q
```

To call the model again, delete the cache and add `--live`. It uses `ANTHROPIC_API_KEY` if you have one set (with `uv sync --extra api`), and the Claude Code CLI if not.

To split your own transcript, one sentence per line or plain text:

```bash
uv run storyfinder segment my_interview.txt
```

## Known gaps

- **One annotator per video.** There is no second set of chapters, so I cannot say how much two people would disagree.
- **Too many cuts.** Sonnet made 555 cuts where people made 360. Most of the extra ones I read were real topic changes the publisher did not mark, so part of the low precision is taste about chapter size. I have not measured how big that part is.
- **The best system gets about half its boundaries right.** This is far from solved.
- **Mostly lectures, English only.** 18 of the 209 usable transcripts have more than one speaker, and the test set has 7 of them. Seven is not enough to say more than: 0.50 on those, 0.56 on the 44 with one speaker.
- **It scores where chapters start,** not whether a chapter is worth watching on its own. That is the question I care about most, and I have no public labels for it yet.
- **The numbers come from the Claude Code CLI.** The direct API backend is in the code but was not used for them. The cost column is what the CLI reported.

Segmenting your own transcripts? [Open an issue](https://github.com/vali-mohammadi/storyfinder/issues/new/choose).

<details>
<summary>Where Sonnet goes wrong</summary>

Of its 555 cuts, 246 land within one sentence of a human boundary and 32 more are two or three sentences off. The other 277 have no human boundary anywhere near. 82 human boundaries are missed by more than three sentences.

The worst transcript scores 0.06. It is a 535-sentence physics lecture where the model made 21 cuts and the publisher 12, and only one pair lines up.
</details>

<details>
<summary>How the test was set up</summary>

YTSeg has 276 videos with transcripts and chapters. I kept the 209 that have at least 40 sentences and 4 chapters. The 60 with the lowest hash of their video id are the test set and the other 149 are for development. The split lives in `data.split`, so it does not depend on file order.

I picked the window size and threshold for the two classic baselines on the development set. I wrote the prompts while looking at 8 development transcripts. Then I ran the test set once.
</details>

<details>
<summary>Repo layout</summary>

| Folder | Contents |
|---|---|
| [`src/storyfinder/`](src/storyfinder/) | Data and split, baselines, Claude segmentation with cache, metrics, evaluation, CLI |
| [`tests/`](tests/) | Metrics (checked against NLTK), baselines, data split, model parsing and cache |
| [`results/`](results/) | Test-set table and per-transcript scores, tuned baseline settings, cached model replies |
</details>

## Follow Agent Deployed

Agent Deployed simulates one piece of a real company, then solves its problem with AI agents.

<p>
  <a href="https://www.youtube.com/@AgentDeployed"><img alt="YouTube" src="https://img.shields.io/badge/YouTube-Agent%20Deployed-FF0000?logo=youtube&logoColor=white"></a>
  <a href="https://www.instagram.com/agentdeployed/"><img alt="Instagram" src="https://img.shields.io/badge/Instagram-Agent%20Deployed-E4405F?logo=instagram&logoColor=white"></a>
  <a href="https://www.linkedin.com/in/vali-mohammadi/"><img alt="LinkedIn" src="https://img.shields.io/badge/LinkedIn-Vali%20Mohammadi-0A66C2?logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0yMC40NDcgMjAuNDUyaC0zLjU1NHYtNS41NjljMC0xLjMyOC0uMDI3LTMuMDM3LTEuODUyLTMuMDM3LTEuODUzIDAtMi4xMzYgMS40NDUtMi4xMzYgMi45Mzl2NS42NjdIOS4zNTFWOWgzLjQxNHYxLjU2MWguMDQ2Yy40NzctLjkgMS42MzctMS44NSAzLjM3LTEuODUgMy42MDEgMCA0LjI2NyAyLjM3IDQuMjY3IDUuNDU1djYuMjg2ek01LjMzNyA3LjQzM2MtMS4xNDQgMC0yLjA2My0uOTI2LTIuMDYzLTIuMDY1IDAtMS4xMzguOTItMi4wNjMgMi4wNjMtMi4wNjMgMS4xNCAwIDIuMDY0LjkyNSAyLjA2NCAyLjA2MyAwIDEuMTM5LS45MjUgMi4wNjUtMi4wNjQgMi4wNjV6bTEuNzgyIDEzLjAxOUgzLjU1NVY5aDMuNTY0djExLjQ1MnpNMjIuMjI1IDBIMS43NzFDLjc5MiAwIDAgLjc3NCAwIDEuNzI5djIwLjU0MkMwIDIzLjIyNy43OTIgMjQgMS43NzEgMjRoMjAuNDUxQzIzLjIgMjQgMjQgMjMuMjI3IDI0IDIyLjI3MVYxLjcyOUMyNCAuNzc0IDIzLjIgMCAyMi4yMjIgMGguMDAzeiIvPjwvc3ZnPg%3D%3D"></a>
</p>

## Licence

MIT. See [LICENSE](LICENSE). To cite this work, use [CITATION.cff](CITATION.cff).

Data: Retkowski and Waibel, [YTSeg](https://huggingface.co/datasets/retkowski/ytseg-cc-by), CC BY 4.0. Pk is from Beeferman et al. (1999), WindowDiff from Pevzner and Hearst (2002), TextTiling from Hearst (1997).
