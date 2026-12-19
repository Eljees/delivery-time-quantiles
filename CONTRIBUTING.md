# Contributing

Thanks for helping improve delivery-time-quantiles.

## Ground rules

- **Public data only.** Never commit employer, customer, or otherwise
  confidential data. Examples and tests must run on the synthetic
  generator or tiny hand-written fixtures.
- **Honest evaluation.** Report pinball loss and interval coverage, not
  just MAE. Prefer chronological and cross-city splits over random splits;
  a random split overstates how well delivery promises generalise.
- **Label synthetic results.** Numbers from `generate_synthetic` must be
  described as synthetic wherever they appear.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m delivery_time_quantiles.cli demo
```

## Pull requests

- One change per pull request, with tests.
- Keep dependencies minimal: numpy, pandas, scikit-learn.
- If you used AI assistance, disclose it in the pull request description.
- New dataset adapters need a schema test with a tiny fixture and a note
  on the dataset licence in `docs/datasets.md`.
