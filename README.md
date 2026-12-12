# storyfinder

[![CI](https://github.com/vali-mohammadi/storyfinder/actions/workflows/ci.yml/badge.svg)](https://github.com/vali-mohammadi/storyfinder/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

I build tools that pull short, self-contained pieces out of long recorded conversations. People always ask the same thing about them: how do you know it works?

This repo is my answer for the one part I can score against public data, which is finding where one topic ends and the next begins. It takes a transcript, splits it into chapters, and compares the result with chapters that people made by hand.

## Results

I tested on 60 transcripts from [YTSeg (CC BY)](https://huggingface.co/datasets/retkowski/ytseg-cc-by). They have 360 chapter boundaries, set by the people who published the videos. A predicted boundary counts when it lands within one sentence of a human one. I ran this on 13 December 2026.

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

Higher is better for F1, precision and recall. Lower is better for Pk and WindowDiff.

Sonnet with a plain prompt came out on top. It beats the embedding baseline by 0.27 F1 (0.22 to 0.31, paired over the same transcripts). Haiku costs less than a tenth as much and is 0.05 behind (0.01 to 0.08). It finds more of the human boundaries, but it cuts 2.3 times as often as people do.

Two things I expected to help did not. I told the model how long chapters usually are, and nothing changed (-0.01, interval -0.03 to 0.02). I added a second pass that re-checks every boundary against the sentences around it. That cost 55% more and was no better (-0.01, interval -0.04 to 0.01). Both are still in the table and in the code.

The best system gets about half its boundaries right, so this is far from solved.

## Where it goes wrong

Sonnet made 555 cuts where people made 360. 246 of them land within one sentence of a human boundary, and 32 more are two or three sentences off. The other 277 have no human boundary anywhere near.

So the main error is cutting too often. I read a small sample of the extra cuts, and most were real topic changes that the publisher did not mark. So part of the low precision is a difference in taste about chapter size. I have not measured how big that part is.

82 human boundaries are missed by more than three sentences.

Conversations are harder than monologues: 0.50 on the 7 transcripts with several speakers, 0.56 on the 44 with one. Seven is not enough to say more.

The worst transcript scores 0.06. It is a 535-sentence physics lecture where the model made 21 cuts and the publisher 12, and only one pair lines up.

Every score and every predicted boundary is in [`results/test/per_transcript.csv`](results/test/per_transcript.csv).

## Run it

```bash
git clone https://github.com/vali-mohammadi/storyfinder && cd storyfinder
uv sync --extra embed
uv run storyfinder fetch        # 14 MB of transcripts
uv run storyfinder eval         # rebuilds the table
```

You do not need an API key for this. The model replies from my run are stored in `results/cache`, and `eval` replays them. To call the model again, delete the cache and add `--live`. It uses `ANTHROPIC_API_KEY` if you have one set, and the Claude Code CLI if not.

To split your own transcript, one sentence per line or plain text:

```bash
uv run storyfinder segment my_interview.txt
```

Tests run with `uv run pytest`.

## How I set it up

YTSeg (CC BY) has 276 videos with transcripts and chapters. I kept the 209 that have at least 40 sentences and 4 chapters. The 60 with the lowest hash of their video id are the test set and the other 149 are for development. The split lives in `data.split`, so it does not depend on file order.

I picked the window size and threshold for the two classic baselines on the development set. I wrote the prompts while looking at 8 development transcripts. Then I ran the test set once.

The headline metric is boundary F1 with one sentence of tolerance. A cut one sentence early is still usable. A cut ten sentences early is not. Pk and WindowDiff are the usual segmentation metrics, so I report them too, and my versions are tested against NLTK. The intervals are bootstrap intervals over transcripts with 2,000 resamples.

`lexical` is TextTiling on sentences. `embedding` runs the same valley search on `all-MiniLM-L6-v2` sentence embeddings. The models are `claude-haiku-5-5` and `claude-sonnet-5-5`. Each gets the transcript with numbered sentences in one call and returns JSON. All 300 calls came back as valid JSON.

## Limits

Each video has one person's chapters. There is no second annotator, so I cannot say how much two people would disagree.

The data is mostly lectures. Only 18 of the 209 transcripts have more than one speaker, and the test set has 7 of them. It is English only.

This scores where chapters start. It does not score whether a chapter is worth watching on its own. That is the question I care about most, and I do not have public labels for it yet.

I ran the models through the Claude Code CLI. The direct API backend is in the code, but I did not use it for these numbers. The cost column is what the CLI reported.

## Credits

Data: Retkowski and Waibel, [YTSeg](https://huggingface.co/datasets/retkowski/ytseg-cc-by), CC BY 4.0. Pk is from Beeferman et al. (1999), WindowDiff from Pevzner and Hearst (2002), TextTiling from Hearst (1997).

MIT licence.
