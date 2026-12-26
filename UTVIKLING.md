# Utvikling av Elvepred

Kort logg over stegene, fra start til nå, og hva som kommer. Detaljer om modellen står i MODELL.md.

## Gjort

| Dato | Steg | Resultat |
|---|---|---|
| 27.10 | Første versjon: NVE HydAPI + seNorge (GTS), LightGBM per horisont, statisk nettside på GitHub Pages, oppdatert hver 2. time | Prognose dag 1–9 for elver på Østlandet |
| 27.10 | Robust drift: hurtiglager for GTS, parallell henting, tydelige feil ved manglende nøkkel | Driftsjobben kjører stabilt |
| 28.10 | 40 elver på Østlandet, ny trening | |
| 29.10 | 15 nye målestasjoner og alle padleseksjoner (nokken.net, whitewater.guide); XGBoost på GPU | Like god som LightGBM, ~3× raskere |
| 29.10 | Seksjoner tegnet langs elva, nytt kart og ny liste; Pæddekummen med bare målt vannføring | |
| 29.10–02.11 | Værprognoser fra Open-Meteo (MET Nordic + ECMWF) og arkiv av gamle prognoser fra mars 2024; trening på fasitvær før og ekte prognoser etter («wx_mixed») | Modellen lærer hvor upresise prognosene er |
| | Timesmodell 1–48 t, blandet mot døgnprognosen fra 6 til 48 t | NSE 48 t: 0.65 → 0.72 |
| 02.11 | Kritisk gjennomgang: prioritert liste med 9 tiltak (under) | |
| 02.11 | Rask evaluering (`eval_fast.py`, 4 halvårsperioder) og test av driftsoppsettet (`calibrate.py`) | Varianter kan sammenlignes på minutter |
| 02.11 | Lysakerelva tømte seg raskere enn varslet: modellen arvet treg nedgang fra store, innsjørike felt | Årsak funnet |
| 02.11 | Feltsignatur og resesjonskurve per stasjon, avstand til siste topp, prognoseflagg (2× vekt), hendelser 3× vekt | NSE opp på alle dager (dag 9: 0.497 → 0.512); Lysakerelva dag 4: 13.1 → 9.8 (målt 7.9) |
| 02.11 | Samme features i timesmodellen | Ingen gevinst, ikke tatt med |
| 02.11 | 92 nye stasjoner i hele Norge (254 seksjoner) lagt inn lokalt; henting av prognosearkiv startet | 75 av 145 stasjoner hentet |
| 03.11 | Oppstrømsstasjoner som features (12 av 55 stasjoner har en) | NSE dag 4 for disse: 0.714 → 0.720; Gudbrandsdalslågen +0.02. I driftsmodellen |
| 03.11 | Timesmodell på historiske flommer: ERA5 hentes rundt kraftige nedbørsdøgn fra 1990, seNorge-nedbøren fordeles på timer | ERA5 hentet for de 55 stasjonene |
| 04.11 | Timesmodellen trent på arkiv + flommer fra 1990, hendelser 3× vekt | NSE 48 t: 0.740 → 0.781; flomtest 2019–2024: 0.497 → 0.698. I driftsmodellen |
| 05.–09.11 | Prognosearkiv og ERA5 for alle 145 stasjoner; vaktsjekk som starter hentingen på nytt etter dvale (`fetch_supervised.py`) | Ferdig 09.11 |
| 09.11 | Trening med alle 145 stasjoner, samme oppsett | De 55 gamle litt dårligere fra dag 3 (dag 5: 0.699 → 0.687) |
| 09.11 | Mer kapasitet (31 → 63 → 127 blader) og lik vekt per stasjon testet i `eval_fast.py` | 127 blader best i alle halvår; lik vekt ingen gevinst |
| 10.11 | Driftsmodell med 145 stasjoner og 127 blader | De 55 gamle dag 5: 0.699 → 0.707; nye 90: 0.648; timer 48 t: 0.781 → 0.791. Jori dårligere. Modellfilene 65 → 360 MB |
| 10.11 | 90 nye stasjoner publisert (391 seksjoner); én stasjon med feil stopper ikke lenger kjøringen; 8 parallelle hentinger og 45 min grense | Full kjøring uten hurtiglager: 14 min lokalt |
| 13.11 | Publisering i egen jobb med ett nytt forsøk | To kjøringer feilet fordi GitHub ikke fant Pages-pakken |
| 09.12 | Etterprøving av den eneste lagrede live-prognosen (10.11, 141 stasjoner) | Feil dag 5: 15 % mot 29 % for «ingen endring»; 40 % lavere feil dag 3–9. p10–p90 for smalt (70–80 %), nedgang og store stigninger undervurderes |
| 09.12 | Prognosearkiv: hver kjøring lagres per stasjon på grenen `arkiv` (`archive_run.py`, ~65 kB), etterprøves med `verify_live.py` | |
| 10.12 | Snøsmelting i prognoseperioden: graddagsmodell fra dagens snømengde (`_snow_forward`), 6 nye features i døgnmodellen | `eval_fast.py`: NSE dag 5 0.681 → 0.689, dag 8 0.533 → 0.546; vår dag 8 0.493 → 0.516. Likt eller bedre i alle halvår unntatt høst 2026 dag 8 (0.278 → 0.272). Driftsmodell med 143 stasjoner (to fjernet som duplikater 10.11): `calibrate.py` dag 5 0.671, dag 8 0.513, som før; timesmodellen uendret |
| 25.12 | Gjennomgang av hvor feilen ligger, fra lagrede metrikker | Med kjent vær gjenstår 93 % av feilen på dag 3 og 81 % på dag 5. Det er elvemodellen som begrenser, ikke værmeldingen |
| 25.12 | Feil funnet: døgnmodellen så ikke regnet og smeltingen på dagtid i selve måldøgnet, fordi seNorge-døgnet slutter kl. 06 UTC og vannføringsdøgnet ved midnatt | 20 mm på dagtid løfter døgnmiddelet samme dag med 24 % i en typisk elv (timesmodellen). Rettet i `features._next_day` |
| 25.12 | Dag 1 regnes fra det som alt er målt i dag (`features._today`) | |
| 25.12 | Nevralt nett (LSTM) ved siden av XGBoost, veid sammen per dag (`lstm.py`, `train_lstm.py`) | Nye døgnmodeller mot de gamle på 28 prøveelver (MODELL.md): NSE dag 1 0.941 → 0.962, dag 5 0.726 → 0.751, dag 9 0.576 → 0.602. Typisk feil 4–5 % lavere på dag 3–9. Uten nettet: 0.962 / 0.740 / 0.587 |
| 25.12 | De første dagene trekkes mot timesmodellen, med vekt etter klokkeslettet (`hourly.day_means`, `calibrate.with_hours`) | De 9 prøveseriene med timedata: typisk feil dag 1 5.5 → 2.4 %, dag 2 13.9 → 12.4 % (uten timesmodellen 3.1 og 14.2 %). Laget kl. 21 UTC: dag 2 12.1 → 8.9 %, dag 3 20.3 → 18.6 % |
| 25.12 | Nettet trenes på historisk vær med ekte prognosefeil fra liknende arkivdøgn (`analogs.py`), og arkivet leses med ledetid etter klokkeslett | |
| 25.12 | p10–p90 strekkes med en faktor i stedet for et fast tillegg (`calibration.py`) | Prøveelvene, dag 9: båndet traff 88 % når det var smalt og 73 % når det var bredt; nå 84 % og 76 %. Samlet skår (bredde og bom) 1–2 % bedre på dag 7–9, lik på dag 1–3 |
| 25.12 | Timesmodellen: oppstrømsstasjon, samme time i går og forrige uke, ukedag, smelting og regn veid etter alder | De 9 prøveseriene med timedata: NSE 24 t 0.739 → 0.750, 36 t 0.644 → 0.662, 48 t 0.589 → 0.593; feilen når elva stiger, 5–7 % lavere fra 12 timer og ut. `train_hourly.py` avgjør på Elvepreds egne data om de brukes |
| 25.12 | `compare.py` (gammelt mot nytt på testperioden), `fetch_forecasts.py --update` (bare dagene som mangler), komprimerte modellfiler (en tredel så store) og tester uten rådata. `train_hourly.py` trener bare variantene som kan velges, og `calibrate.py` kjøres nå til slutt | Alt over er prøvd på andre elver med samme dataformat (se MODELL.md). Målt på egne stasjoner 26.12, se under |
| 26.12 | `compare.py` på egne stasjoner: 143 stasjoner, juli 2025 til desember 2026, samme rader for begge oppsett | NSE dag 1 0.970 → 0.983, dag 2 0.864 → 0.894, dag 3 0.786 → 0.816, dag 5 0.671 → 0.694, dag 8 0.513 → 0.536. Typisk feil dag 1 3.4 → 2.5 %, dag 5 26.5 → 24.0 %. Lavere feil på 136, 122, 116, 104 og 103 stasjoner. Dårligere: Leira (dag 5 0.680 → 0.610), Jori, Eggedøla, Skogsåa og Kinna |
| 26.12 | Driftsmodellene trent på nytt med vannføring og vær til 25.12 | `calibrate.py`: NSE dag 1 / 3 / 5 / 9 0.984 / 0.820 / 0.700 / 0.502, p10–p90 treffer 78–82 %. Timesmodellen med de nye inndataene ble valgt på valideringen (0.857 → 0.867); testen er omtrent lik (48 t 0.751 → 0.754), flomtesten bedre (0.718 → 0.735). Modellfilene 359 → 135 MB |
| 26.12 | Værprognosearkivet er bare delvis oppdatert | Open-Meteo svarte for tregt. 13 stasjoner har prognoser til 25.12, resten til begynnelsen av november. Kjør `fetch_forecasts.py --update` før neste trening |
| 26.12 | NVE har revidert vannføringen på noen stasjoner | 2026-verdiene: Breida +12 %, Orkla (Innset–Ulsberg) −8 %, Bøelva +4 %, Jølstra (Dammed run) −2 %. For `121.23.0` er 2018–2023 trukket tilbake. Padlenivåene for Breida og Orkla bør sjekkes |

**Testet og forkastet:** egen MET Nordic-nedbør dag 1–2, prognoseflagg uten vekting, 5× vekt på prognoserader
(tregere nedgang etter topper), feltsignatur i timesmodellen.

## De 9 tiltakene fra gjennomgangen

| # | Tiltak | Status |
|---|---|---|
| 1 | Rask og pålitelig evaluering | Gjort (mangler pinball-tap, Brier, bootstrap) |
| 2 | Prognoseflagg og vekting av prognoserader | Gjort (2×), pluss hendelsesvekt 3× |
| 3 | Oppstrømsstasjoner som features | Gjort (liten gevinst) |
| 4 | Hyperparametre / én modell for alle kvantiler | Delvis: 127 blader (10.11). Nettet gir alle tre kvantilene samtidig (25.12) |
| 5 | Snøsmelting som egen feature | Gjort (10.12); høydelag og snødekt andel gjenstår |
| 6 | Sjekk ledetid i prognosearkivet (dag 2–3, dag 9) | Gjort (25.12): været i arkivet var for ferskt for kjøringer om natta og for gammelt for kjøringer om kvelden. Nettet velger ledetid etter klokkeslettet; XGBoost hadde ingen nytte av det |
| 7 | Bedre kalibrering (kryssvalidert, skalert med bredde) | Skalert med bredde (25.12). Kryssvalidering gjenstår |
| 8 | Skalaforskjell i nedbør seNorge vs. prognoser | Delvis (25.12): nettet trenes på vær med arkivets egne skjevheter per stasjon |
| 9 | Metrikker for regulerte og uregulerte elver hver for seg | Gjenstår |

## Videre

1. **Se på elvene som ble dårligere** med det nye oppsettet: Leira, Jori, Eggedøla, Skogsåa og Kinna.
2. **Etterprøve live-prognosene** med `uv run python scripts/verify_live.py` når arkivet har noen uker med kjøringer
   (`--by version` skiller modellversjoner). Den viser nå også XGBoost, nettet og timesmodellen hver for seg. Arkivet vokser ~100 MB i
   året; kan tynnes ut ved behov.
3. **Første dag etter at nettet er lagt inn:** nettet trenger 400 døgn med GTS per stasjon, mot 60 før. Hver kjøring henter
   dem for så mange stasjoner den rekker på et kvarter (grensen for driftsjobben er 45 min). Resten får XGBoost alene til
   en senere kjøring. Deretter hentes bare de siste 60 døgnene.
4. **ECMWFs AI-modell (AIFS) som ekstra værprognose for dag 3–9.** ECMWF oppgir rundt 10 % bedre nedbørsprognoser på de
   dagene enn den fysiske modellen
   ([Newsletter 187](https://www.ecmwf.int/en/newsletter/187/news/forecast-performance-2025)). Sjekk hvor langt tilbake
   Open-Meteo har den i Previous Runs, og gi nettet begge prognosene. Værmeldingen står for 38 % av feilen på dag 9.
5. **Flere stasjoner i treningen**, også uten padleseksjoner. NVE brukte 200 felt; nettet lærer av elver som likner.
   NVEs ferdige datasett ([Zenodo](https://doi.org/10.5281/zenodo.22942372)) kan også brukes til å måle seg mot dem.
6. **Snø i høydelag** i stedet for ett snitt for feltet, og snødekt andel.
7. **Vekten mellom time- og døgnprognosen** (`backtest_blend.py`) bør velges på nytt når døgnprognosen er bedre.
8. **Resten av tiltakene:** 9, og kryssvalidering i 7.
