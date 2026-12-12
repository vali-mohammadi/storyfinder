# storyfinder

Splits a long talk or interview transcript into chapters that stand on their own, and measures how close the result is to the chapters people made by hand.

I work on tools that pull short, self-contained pieces out of long recorded conversations. The first question anyone asks about that kind of tool is "how do you know it works?". This repository is my answer for one part of the problem, the part that can be scored against public data: finding where one topic ends and the next begins.

## Results

60 held-out transcripts from [YTSeg (CC BY)](https://huggingface.co/datasets/retkowski/ytseg-cc-by), 360 chapter boundaries set by the people who published the videos. A predicted boundary counts as correct when it lands within one sentence of a human one. Run on 2026-12-13.

| System | F1 (±1 sentence) | 95% CI | Precision | Recall | Exact F1 | Pk | WindowDiff | Predicted / gold | Cost per transcript |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.125 | 0.111 to 0.137 | 0.132 | 0.161 | 0.043 | 0.495 | 0.584 | 1.81 | 0 |
| even | 0.111 | 0.079 to 0.146 | 0.132 | 0.129 | 0.047 | 0.534 | 0.600 | 1.70 | 0 |
| lexical (TextTiling) | 0.255 | 0.218 to 0.291 | 0.170 | 0.697 | 0.135 | 0.549 | 0.823 | 5.90 | 0 |
| embedding | 0.290 | 0.248 to 0.330 | 0.218 | 0.586 | 0.146 | 0.500 | 0.702 | 3.83 | 0 |
| haiku | 0.508 | 0.462 to 0.556 | 0.411 | 0.794 | 0.367 | 0.361 | 0.488 | 2.28 | $0.003 |
| **sonnet** | **0.555** | 0.506 to 0.603 | 0.475 | 0.734 | 0.420 | 0.326 | 0.388 | 1.54 | $0.036 |
| sonnet-hint | 0.546 | 0.499 to 0.594 | 0.467 | 0.729 | 0.412 | 0.341 | 0.412 | 1.57 | $0.036 |
| sonnet-hint-2pass | 0.533 | 0.487 to 0.581 | 0.460 | 0.707 | 0.403 | 0.347 | 0.419 | 1.55 | $0.056 |

F1, precision and recall: higher is better. Pk and WindowDiff: lower is better. "Predicted / gold" is how many boundaries a system made for each human one.

What the numbers say:

- Claude Sonnet with a plain prompt is the best system here. It beats the embedding baseline by 0.27 F1 (95% interval 0.22 to 0.31, paired over the same transcripts).
- Haiku costs less than a tenth of what Sonnet does and is 0.05 F1 behind (0.01 to 0.08). It finds more of the human boundaries than Sonnet but cuts 2.3 times as often as people do.
- Two ideas I expected to help did not. Telling the model how long chapters usually are changed nothing measurable (-0.01, interval -0.03 to 0.02). A second pass that re-checks every boundary against its neighbours cost 55% more and was no better (-0.01, interval -0.04 to 0.01). I left both in the table and the code.
- No system is close to solved. The best one gets about half its boundaries right.

## Where it goes wrong

Looking at Sonnet's 555 predicted boundaries against the 360 human ones:

- 246 land within one sentence of a human boundary. Another 32 are two or three sentences off.
- 277 predicted boundaries have no human boundary within three sentences. The main error is cutting too often: the model makes 1.5 chapters for each human one. Many of these extra cuts are real topic changes that the publisher chose not to mark, so part of this is a difference in taste about chapter size, and precision against one person's chapters understates quality. I have not measured how large that part is.
- 82 human boundaries are missed by more than three sentences.
- Conversations are harder than monologues. On the 7 multi-speaker transcripts Sonnet scores 0.50, on the 44 single-speaker ones 0.56. Seven is too few to say more than that.
- The worst transcript (F1 0.06) is a 535-sentence physics lecture where the model made 21 cuts and the publisher 12, and only one pair lines up.

Per-transcript scores and the predicted boundaries are in [`results/test/per_transcript.csv`](results/test/per_transcript.csv).

## Run it

```bash
git clone https://github.com/vali-mohammadi/storyfinder && cd storyfinder
uv sync --extra embed
uv run storyfinder fetch        # downloads 14 MB of transcripts
uv run storyfinder eval         # rebuilds the table above
```

`eval` replays the model replies stored in `results/cache`, so it needs no API key and costs nothing. To call the model again, delete the cache and add `--live`. Live calls use `ANTHROPIC_API_KEY` if it is set, otherwise the Claude Code CLI.

To split your own transcript (one sentence per line, or plain text):

```bash
uv run storyfinder segment my_interview.txt
```

Tests: `uv run pytest`.

## How the evaluation is set up

- **Data.** YTSeg (CC BY) has 276 videos with transcripts and creator-made chapters. I keep the 209 with at least 40 sentences and 4 chapters. Most are lectures and talks; 18 have more than one speaker.
- **Split.** The 60 transcripts with the lowest hash of their video id are the test set, the other 149 are the dev set. The split is in code (`data.split`) and does not depend on file order.
- **Tuning.** Window size and threshold for the two classic baselines were chosen on the dev set. I wrote the prompts while looking at 8 dev transcripts. The test set was run once, after the prompts and settings were fixed.
- **Metrics.** Boundary F1 with a one-sentence tolerance is the headline, because a cut one sentence early is still usable and a cut ten sentences early is not. Pk and WindowDiff are the standard segmentation metrics and are there for comparison with the literature. My implementations are tested against NLTK's.
- **Uncertainty.** Intervals are bootstrap intervals over transcripts (2,000 resamples). Differences between systems are paired.
- **Baselines.** Random and evenly spaced cuts set the floor. `lexical` is TextTiling on sentences. `embedding` is the same valley search on `all-MiniLM-L6-v2` sentence embeddings.
- **Models.** `claude-haiku-5-5` and `claude-sonnet-5-5`, one call per transcript with numbered sentences, JSON out. All 300 calls returned valid JSON.

## Limits

- The gold labels are one person's chapters per video. There is no second annotator, so I cannot say how much two people would disagree.
- Lectures are not interviews. The data that is both open and labelled is mostly single-speaker, and the multi-speaker numbers rest on 7 transcripts.
- English only.
- This scores where chapters start. It does not score whether a chapter is worth watching on its own, which is the harder and more useful question. That needs labels I do not have in public form yet.
- The published run went through the Claude Code CLI. The direct API backend is in the code but was not used for these numbers. Cost is what the CLI reported.

## Layout

```
src/storyfinder/
  data.py        load the dataset, fixed dev/test split
  metrics.py     Pk, WindowDiff, boundary precision/recall/F1
  baselines.py   random, even, TextTiling, embedding
  llm.py         prompts, Claude backends, reply cache
  evaluate.py    tuning, scoring, bootstrap intervals, the table
  cli.py         fetch, tune, eval, segment
results/
  tuned.json     baseline settings picked on dev
  test/          summary, table, per-transcript scores
  cache/         stored model replies
```

## Credits

Data: Retkowski and Waibel, [YTSeg](https://huggingface.co/datasets/retkowski/ytseg-cc-by), CC BY 4.0. Metrics: Beeferman et al. (1999) for Pk, Pevzner and Hearst (2002) for WindowDiff, Hearst (1997) for TextTiling.

Code is MIT licensed.
