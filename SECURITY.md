# Security

## Keys

The code reads `ANTHROPIC_API_KEY` from the environment if you set one. Never commit a key or paste one into an issue.

## Reporting a problem

Report security problems privately through a [GitHub security advisory](https://github.com/vali-mohammadi/storyfinder/security/advisories/new). If that is not available to you, open an issue that says you have a security report, without the details, and you will be contacted.

## Scope

This is an evaluation harness, not a hardened service. It sends the transcript text you give it to Claude, through the Claude Code CLI or the Messages API. Do not run it on text you may not share with that provider.
