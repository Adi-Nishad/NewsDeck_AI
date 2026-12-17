# Sample output

Both decks were built from live RSS articles with `LLM_PROVIDER=fake`, the offline *extractive*
provider. Their bullets are therefore sentences quoted from the cited articles, and the section
titles are headlines. With Bedrock configured, the planner and writers compose these themselves.

| File | What it shows |
|------|---------------|
| [uk_inflation.pptx](uk_inflation.pptx) / [.md](uk_inflation.md) | A normal run: every bullet cited, sources listed |
| [needs_review_demo.pptx](needs_review_demo.pptx) / [.md](needs_review_demo.md) | Two false claims planted on purpose (marked `PLANTED`), caught and moved to Needs Review |

```bash
python scripts/demo.py "UK inflation and interest rates" --out examples/uk_inflation
python scripts/demo.py "retailers hit by cyber incident" --sections 2 --plant-false-claims \
    --out examples/needs_review_demo
```

Quoted text belongs to the publishers linked on each Sources slide.
