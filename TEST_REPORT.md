# MatchLab V2 — verification

- Python 10 birim testi: same-day leakage, coherent score probabilities, metrics, source freshness, API/score validation, ensemble weights, historical replay export and Championship regular-season filter.
- JS syntax: `node --check`.
- Full local historical rebuild: 8 leagues; 6,290 available match replays using OpenFootball results. Local current feed is stale, live data requires existing GitHub secret.
- Validation weights fixed before replay seasons; monthly model fit and features use prior dates.
- No added API or paid/credit-based data service. xG, confirmed injuries and tactical formations remain unsupported.
