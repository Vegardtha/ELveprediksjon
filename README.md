# Elvepred

Vannføringsprognoser for 141 padleseksjoner på 55 målestasjoner på Østlandet: time for time de neste 48 timene, deretter døgn for døgn ut 9 dager, med usikkerhet og sjanse for padlbar vannføring. Elver som styres av demninger er merket. Glomma ved Pæddekummen vises med bare målt vannføring (`forecast: false` i `rivers.yaml`), fordi målestasjonen mangler nedbørfelt i NVEs kart.

Siden oppdateres hver 2. time av GitHub Actions og publiseres på GitHub Pages.

## Slik virker det

- **Data:** vannføring fra NVE HydAPI, observert vær, snø og markvann fra seNorge (NVE/MET), og værprognose fra MET Nordic via Open-Meteo.
- **Døgnmodell:** et veid snitt av to modeller, begge felles for alle stasjoner og trent på historikk fra 1990 og ekte arkiverte værprognoser fra mars 2024. XGBoost-kvantilregresjon (p10/p50/p90) per horisont 1–9 døgn (`backend/elvepred/features.py`, `backend/elvepred/model/train.py`), og et nevralt nett (LSTM) som leser det siste året døgn for døgn (`backend/elvepred/lstm.py`). De første dagene trekkes også mot timesmodellen. Uten `data/models/ensemble.json` brukes XGBoost alene.
- **Timesmodell:** én XGBoost-modell per kvantil med horisont som feature, 1–48 timer fra siste timesmåling (`backend/elvepred/hourly.py`). Den glir gradvis over i døgnprognosen og er lik den ved 48 timer (valgt med `scripts/backtest_blend.py`).
- **Usikkerhet:** p10/p90 er kalibrert konformt på en valideringsperiode, så 80 %-båndet holder omtrent.
- **Nivåer:** padlenivåer og innsett/utsett fra nokken.net og whitewater.guide, i `backend/config/rivers.yaml`.
- **Kart:** hver seksjon tegnes langs elva, fra innsett til utsett i NVEs elvenett (`scripts/fetch_section_lines.py`, lagret i `backend/config/section_lines.geojson`), og farges etter vannføringen nå eller på valgt prognosedag.

## Drift (GitHub)

`.github/workflows/update.yml` kjører hvert andre time (minutt 17, UTC), ved push til `main` og manuelt. Den henter ferske data, beregner prognosen med de lagrede modellene i `data/models`, eksporterer JSON (`scripts/export_static.py`) og publiserer den statiske siden.

seNorge-feltmiddelet (GTS, ca. 140 kall per stasjon) oppdateres bare én gang i døgnet. Det hentes derfor ved første kjøring hver dag og første kjøring etter kl. 08 UTC, og ligger ellers i Actions-cachen (`data/cache`). Stasjonene hentes parallelt.

Oppsett én gang:

1. **Settings → Secrets and variables → Actions:** legg inn `NVE_API_KEY` (gratis nøkkel fra https://hydapi.nve.no).
2. **Settings → Pages → Source:** velg «GitHub Actions».

Planlagte kjøringer slås av etter 60 dager uten aktivitet i repoet. Ny trening med push av modellene holder det i gang, ellers kan workflowen slås på igjen under Actions.

## Lokalt

Krever [uv](https://docs.astral.sh/uv/) og Node 22. Legg `NVE_API_KEY=...` i `.env` i rotmappa.

```bash
uv sync --directory backend
uv run --directory backend python scripts/update.py
uv run --directory backend python scripts/export_static.py
npm ci --prefix frontend
npm run dev --prefix frontend
```

### Nye elver og seksjoner

Prognosen lages per målestasjon; hver seksjon på stasjonen får egne terskler, status og sannsynligheter.
`scripts/add_sections.py` legger inn alle seksjoner med nivåer fra nokken.net og whitewater.guide som ikke
allerede finnes (se docstringen for hvordan referansefilene hentes). whitewater.guide er grunnlaget: `scripts/dedupe_sections.py` fjerner nokken-seksjoner som ligger oppå en whitewater.guide-seksjon. Kjør med `--dry-run` først, og deretter:

```bash
uv run --directory backend python scripts/add_sections.py
uv run --directory backend python scripts/fetch_catchments.py
uv run --directory backend python scripts/fetch_history.py --new
uv run --directory backend python scripts/fetch_hourly.py --new
uv run --directory backend python scripts/fetch_forecasts.py
uv run --directory backend python scripts/fetch_section_lines.py
uv run --directory backend python scripts/dedupe_sections.py
```

Deretter ny trening som under (bare nødvendig for nye stasjoner). Modellene kjenner bare stasjonene de er trent på.

### Ny trening

Trening gjøres lokalt (anbefalt omtrent månedlig), og de nye modellene pushes. Med NVIDIA-GPU trener XGBoost på CUDA (~3 timer for døgnmodellene), ellers på CPU. Nettet trenes med PyTorch, som bare trengs her og ikke i driften. Installer det én gang; `--torch-backend=auto` velger CUDA-utgaven når maskinen har GPU:

```bash
uv sync --directory backend
uv pip install --directory backend torch --torch-backend=auto
```

`uv sync` fjerner PyTorch igjen, `uv run` gjør det ikke. Deretter:

```bash
uv run --directory backend python scripts/fetch_history.py
uv run --directory backend python scripts/fetch_hourly.py
uv run --directory backend python scripts/fetch_forecasts.py --update
uv run --directory backend python scripts/train.py
uv run --directory backend python scripts/train_lstm.py
uv run --directory backend python scripts/train_hourly.py
uv run --directory backend python scripts/calibrate.py
```

`calibrate.py` tester oppsettet på perioden etter juli 2025, finner vektene mellom modellene og kalibrerer båndet. Kjør den alltid til slutt. `scripts/compare.py` måler nytt oppsett mot det gamle på de samme radene uten å endre modellene.

`fetch_forecasts.py --update` henter bare dagene som mangler. Uten den hoppes stasjoner som finnes over, og arkivet blir stående der det var.

Tester uten rådata: `uv run --directory backend --with pytest pytest -q`.

## Lisenser og kilder

- Vannføring: [NVE HydAPI](https://hydapi.nve.no), NLOD 2.0.
- Observert vær, snø og markvann: [seNorge](https://www.senorge.no) (NVE/MET), CC BY 4.0.
- Værprognose: MET Norway via [Open-Meteo](https://open-meteo.com), CC BY 4.0. Open-Meteos gratis API er bare for ikke-kommersiell bruk.
- Kart: © [Kartverket](https://www.kartverket.no), CC BY 4.0. Elveløp: [NVE Elvenett (ELVIS)](https://www.nve.no/kart/kartdata/vassdragsdata/elvenett-elvis/), NLOD 2.0.
- Padlenivåer og innsett/utsett i `backend/config/rivers.yaml` er hentet fra [nokken.net](https://nokken.net) og [whitewater.guide](https://whitewater.guide) og er lisensiert under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Prognosene er modellberegninger og kan ta feil, særlig i regulerte elver. Sjekk alltid siste måling før du drar.
