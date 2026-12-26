# Slik predikerer Elvepred vannføringen

Elvepred varsler vannføring (m³/s) for 9 dager og 48 timer fram ved NVEs målestasjoner. Hver padleseksjon
får deretter status og sannsynlighet for padlbar vannføring ut fra sine egne terskler. Prognosen lages per
målestasjon og deles av alle seksjonene som bruker samme stasjon.

## Datakilder

| Kilde | Hva | Brukes til |
|---|---|---|
| NVE HydAPI | Døgn- og timesvannføring fra 1990 | Mål og historikk |
| NVE GTS (seNorge) | Feltmiddel av nedbør, temperatur, snø (SWE), regn + snøsmelting og HBV-tilstand | Tilstanden i feltet nå |
| Open-Meteo `metno_seamless` | MET Nordic (1 km) de første ~2,5 døgnene, deretter ECMWF | Værprognose framover |
| Open-Meteo Previous Runs | Arkiv av gamle prognoser fra mars 2024 | Trening på ekte prognosefeil, også overført til eldre døgn |
| NVE kart | Nedbørfeltpolygon per stasjon | Feltmiddel (GTS) og prognosepunkter (4 per felt) |

## Døgnmodellen (dag 1–9)

Prognosen er et veid snitt av to modeller som gjør ulike feil: XGBoost (under) og et nevralt nett (neste avsnitt). De
første dagene trekkes i tillegg mot timesmodellen. Vektene velges på en egen periode (`scripts/calibrate.py`) og ligger i
`data/models/ensemble.json`. Uten den filen brukes XGBoost alene som før.

### XGBoost

- **Én modell per horisont h = 1–9 og kvantil (p10, p50, p90).** Det blir 27 XGBoost-modeller. De er felles
  for alle 145 stasjoner, og stasjonen er en kategorisk feature. Trærne har opptil 127 blader: med 145 stasjoner
  ga det i `eval_fast.py` NSE +0.014 (dag 2) og +0.024 (dag 5) mot 31 blader, likt i alle fire halvår. Lik vekt
  per stasjon ga ingen gevinst.
- **Målet er endringen i log-vannføring:** `y = log1p(q[t+h]) − log1p(q[t])`, der t er siste hele døgn med
  måling. Fordi modellen predikerer endring, kan små og store elver trenes sammen. For dag 1 regnes endringen i
  stedet fra det som alt er målt i dag (`features._today`).
- **Været på selve måldøgnet (`features._next_day`, fra 25.12.2026):** vannføringsdøgnet går fra midnatt til midnatt,
  men seNorge-døgnet slutter kl. 06 UTC. Før så modellen derfor ikke regnet og smeltingen etter kl. 07 norsk vintertid
  på dagen den varslet, og på dag 1 ikke regnet som var meldt resten av dagen. Timesmodellen viser hva det betyr: i
  høstvær løfter 20 mm regn mellom kl. 06 og 18 UTC døgnmiddelet samme dag med 24 % i en typisk elv (median av 143), og
  med over 25 % i nesten halvparten. Nå er neste seNorge-døgn med, og for ekte prognoser også regnet delt i fire deler
  av døgnet.
- **Features om fortiden:**
  - log-vannføring nå, endring siste 1/2/3/7 døgn, og 7- og 30-døgns snitt, min og maks
  - hvor langt under og hvor lenge siden siste topp (7 døgn), som skiller stigning, topp og nedgang
  - nedbørsum siste 3/7/14/30 døgn og temperaturtrend
  - snømengde og endring i snø, regn + snøsmelting og HBV-avrenning, markvann og grunnvann
  - årstid (sin/cos av dagnummer)
- **Features om framtiden (været):** nedbør per døgn fram til h, total nedbør, største døgnnedbør,
  snittemperatur, positive graddager og nedbør som faller som regn. `wx_fc` sier om været er en ekte
  prognose (1, alltid i drift) eller fasit (0).
- **Snøsmelting i prognoseperioden:** en enkel graddagsmodell (3.5 mm/°C/døgn, smelting over 0 °C, regn over
  0.5 °C) starter fra dagens snømengde (SWE) og kjøres over prognosedøgnene. Den gir smelting i sum og de siste
  to døgnene, regn på snø, regn + smelting, snø igjen ved T+h og andel av snøen som smelter. Smeltingen er
  begrenset av snøen som finnes, så varme dager uten snø gir ikke falsk smelteflom, slik graddagene alene kunne.
  Hull i vær eller snø fylles (snø fra siste dag i inntil 7 døgn, ellers 0); NaN ga feil retning i trærne.
  I `eval_fast.py`: NSE dag 5 0.681 → 0.689 og dag 8 0.533 → 0.546; vår (april–juni) dag 8 0.493 → 0.516.
- **Feltsignatur per stasjon** (beregnet fra stasjonens egen historikk): typisk fall per døgn i tørt vær, også
  etter flomtopper, hvor raskt elva svinger (Richards–Baker) og spennet i vannføring. I tillegg en resesjonskurve
  −dq/dt = a·qᵇ, som gir `rec_h`: hvor elva havner etter h døgn hvis det holder seg tørt. Signaturen lagres i
  modellfilen, siden driften bare henter drøyt ett år med historikk. Uten den arvet raske elver med kort historikk
  (f.eks. Lysakerelva fra 2020) den tregere nedgangen til store, innsjørike felt.
- **Stasjon oppstrøms** (31 av 145 stasjoner, funnet fra nedbørfeltene i `elvepred/upstream.py`): andel av feltet,
  forholdet mellom vannføringene og avviket fra det normale forholdet, endring siste 1 og 3 døgn og siste
  timesmålinger. Fanger flombølger og slipp fra magasiner før de når stasjonen. Paret lagres i modellfilen.
- **Vekting i treningen:** rader med ekte prognose teller 2×, og hendelser teller 3×. En hendelse er meldt regn
  ≥ 15 mm, endring ≥ 10 % siste døgn, eller nær en topp som ligger godt over 30-døgnsnittet. Hendelsene bestemmes
  bare av features, ikke av fasit, så kvantilene forskyves ikke. 5× vekt på prognoserader ga mer treg nedgang
  etter flomtopper.
- **Nowcast:** dagens timesmålinger fram til nå gir siste nivå og endring de siste 3/6/12/24 timene. Treningen
  lager rader for kl. 03, 09, 15 og 21 UTC, så modellen fungerer uansett når den kjøres.
- **Treningsvær ("wx_mixed"):** ekte arkiverte prognoser der arkivet finnes (fra mars 2024), og faktisk vær
  (fasit) før det. Da lærer modellen både lange tidsserier og hvor upresise prognosene faktisk er.

### Nettet (LSTM)

`elvepred/lstm.py`, trenes med `scripts/train_lstm.py`. Samme oppsett som i Googles flomvarsling
([Nearing mfl. 2024](https://doi.org/10.1038/s41586-024-07145-1)): én LSTM leser det siste året døgn for døgn
(regn, temperatur, snø, markvann, vannføring og vannføring oppstrøms) og bygger opp en tilstand for feltet. En annen
starter fra den tilstanden og går ni døgn fram med værprognosen og dagens timesmålinger.

- **Hvorfor:** trærne får historikken som ferdige summer over 3, 7, 14 og 30 døgn. Nettet lærer selv hvor lenge hver elv
  husker. Med kjent vær, uten målt vannføring, fikk NVEs LSTM NSE 0.84 i snitt på 103 norske felt i en periode den ikke
  var trent på, mot 0.76 for HBV ([HESS 30, 6207, 2026](https://hess.copernicus.org/articles/30/6207/2026/)).
- **Oppsett:** 64 celler, 0.4 dropout, fem nett med ulikt frø som snittes. Hver elv måles mot sin egen middelvannføring,
  og stasjonen kjennes igjen på en lært vektor pluss faste trekk (feltsignatur, areal, avløp, regulering).
- **Været:** 30 % av treningsperiodene bruker ekte arkivprognoser, med ledetid etter klokkeslettet prognosen utstedes.
  Før mars 2024 finnes bare været som kom, og et nett som trenes på det, lærer at værmeldingen alltid stemmer. Eldre døgn
  får derfor prognosefeilene fra et liknende døgn i arkivet (`elvepred/analogs.py`): samme stasjon, omtrent like mye regn
  de neste ni døgnene og helst samme årstid.
- **Korte måleserier:** nettet brukes bare for stasjoner med minst tre år med målinger (`lstm.MIN_DAYS`). Under det
  treffer XGBoost bedre, og elva får XGBoost alene.
- **Tapet** er kvantiltap for p10, p50 og p90 samtidig. Dag h veies med 1/h; ellers bestemmer dag 7–9 nesten alt.
- **I drift** regnes nettet ut med NumPy, så GitHub Actions trenger ikke PyTorch. `lstm.npz` er på rundt 1,5 MB.

### De første dagene: også timesmodellen

Døgnmodellene ser regnet døgn for døgn og bare et sammendrag av dagens målinger. Timesmodellen starter fra siste måling og
ser regnet time for time. Før 25.12.2026 ble bare timesprognosen trukket mot døgnprognosen, ikke omvendt. Nå regnes de
48 timene om til døgnmiddel (timene som er målt, pluss timene som er varslet, `hourly.day_means`), og døgnprognosen
trekkes mot det på dag 1 og 2, og på dag 3 for kjøringer om kvelden. Vekten og båndet velges per klokkeslett: kl. 03 UTC er
nesten hele dag 1 igjen, kl. 21 er den nesten målt. Timesprognosen på siden trekkes fortsatt mot døgnmodellene alene,
ellers ville timesmodellen telt to ganger.

## Timesmodellen (1–48 timer)

- **Én XGBoost-modell per kvantil.** Horisonten k i timer er en feature, og målet er
  `log1p(q[T+k]) − log1p(q[T])` fra siste timesmåling T.
- **Features:**
  - timesvannføring de siste 72 timene
  - prognosenedbør som sum over 6, 12 og 24 timer før T+k, og største timesverdi
  - temperatur, tid på døgnet ved T+k, og snø og markvann fra GTS
  - fra 25.12.2026 (`hourly.ADDED`): stasjonen oppstrøms siste 24 timer, vannføringen på samme klokkeslett i siste målte
    døgn og forrige uke (smelterytme og kraftverkskjøring), ukedag og fridag, smelting begrenset av snøen, og regnet veid
    etter hvor lenge siden det falt. `train_hourly.py` bruker dem bare hvis de gir bedre NSE på valideringen.
- **Trening på historiske flommer:** prognosearkivet (fra mars 2024) har bare moderate flommer. Derfor er også
  dagene rundt kraftige nedbørsdøgn fra 1990 med (nedbør ≥ maks(15 mm, stasjonens 99-persentil), fra 2 døgn før
  til 1 døgn etter). Fasitværet er seNorge-nedbøren fordelt på timer etter mønsteret i ERA5 (døgnet går 06–06 UTC),
  og ERA5-temperatur justert til GTS-døgnmiddelet. Radene har prognoseflagg `wx_fc` = 0, og hendelser vektes 3×.
  800 trær med opptil 127 blader.
- **Gevinst** (NSE, 55 stasjoner og 31 blader; flomtest = dager med kraftig nedbør 2019–2024, utenfor treningen):

  | Timer fram | 6 | 12 | 24 | 36 | 48 |
  |---|---|---|---|---|---|
  | Vanlig test, bare arkiv | 0.966 | 0.926 | 0.859 | 0.796 | 0.740 |
  | Vanlig test, med historikk | 0.970 | 0.937 | 0.884 | 0.831 | 0.781 |
  | Flomtest, bare arkiv | 0.956 | 0.881 | 0.729 | 0.610 | 0.497 |
  | Flomtest, med historikk | 0.966 | 0.921 | 0.835 | 0.767 | 0.698 |

  Ved flomtopper var modellen bare med arkiv for lav (skjevhet −0.58 i log ved 48 t); med historikk −0.23.
- Feltsignatur, resesjonskurve og avstand til topp ga ingen gevinst her (likt til 24 t, litt dårligere ved
  36–48 t), så de er ikke med.
- **145 stasjoner og 127 blader:** NSE ved 48 t 0.752 for alle; for de 55 gamle 0.791 (mot 0.781).
- **Fra 26.12.2026, 143 stasjoner med de nye inndataene:** NSE 0.958 / 0.912 / 0.852 / 0.797 / 0.754 ved 6 / 12 / 24 / 36 /
  48 t. Flomtesten ved 48 t gikk fra 0.718 til 0.735.
- **Blanding med døgnprognosen:** timesprognosen trekkes gradvis mot døgnprognosen fra 6 til 48 timer.
  Vekten øker lineært fra 0 til 1, så de to møtes uten sprang. Backtest ga NSE 0.72 mot 0.65 ved 48 timer.

## Usikkerhet og status

- **Kalibrering:** båndet kalibreres konformt på en egen periode (nov. 2024–juni 2025) med samme oppsett som i drift
  (`scripts/calibrate.py`), slik at p10–p90 skal treffe om lag 80 % av gangene. Avstanden fra p50 til p10 og til p90
  ganges med hver sin faktor per dag (`elvepred/calibration.py`). Før var det et fast tillegg, som gjorde båndet like mye
  bredere på en tørr sommerdag som midt i en flom. Kvantilene sorteres hvis de krysser.
- **Sannsynlighet for padlbar vannføring:** p10/p50/p90 tolkes som en delt lognormalfordeling, med egen bredde
  under og over medianen. Sannsynligheten er arealet mellom seksjonens minimum og maksimum.
- **Status per seksjon** følger whitewater.guide: tørr, lav, min–opt, opt–maks, høy, umulig.
  Tersklene er hentet fra nokken.net og whitewater.guide.
- **Unntak:** stasjoner uten nedbørfelt hos NVE (f.eks. Pæddekummen) får bare målt vannføring, ikke prognose.

## Evaluering

- **Tidssplitt:** trening til okt. 2024, validering og kalibrering nov. 2024–juni 2025, test fra juli 2025 til i
  dag. Testen bruker ekte arkiverte værprognoser.
- **I drift fra 26.12.2026** (`scripts/calibrate.py`, 143 stasjoner, test juli 2025 til desember 2026). «Alt sammen» er
  XGBoost, nettet og timesmodellen (dag 1–3):

  | Dag | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
  |---|---|---|---|---|---|---|---|---|---|
  | NSE, XGBoost alene | 0.981 | 0.882 | 0.803 | 0.747 | 0.681 | 0.624 | 0.568 | 0.517 | 0.479 |
  | NSE, nettet alene | 0.980 | 0.886 | 0.812 | 0.750 | 0.692 | 0.634 | 0.579 | 0.531 | 0.489 |
  | NSE, alt sammen | 0.984 | 0.896 | 0.820 | 0.760 | 0.700 | 0.644 | 0.589 | 0.541 | 0.502 |
  | F1 for padlbar vannføring | 0.958 | 0.834 | 0.755 | 0.703 | 0.663 | 0.630 | 0.604 | 0.571 | 0.544 |
  | Andel innenfor p10–p90 | 82 % | 81 % | 79 % | 79 % | 79 % | 78 % | 78 % | 78 % | 78 % |

- **Nytt mot gammelt oppsett på de samme radene** (`scripts/compare.py`, 143 stasjoner):

  | Dag | 1 | 2 | 3 | 5 | 8 |
  |---|---|---|---|---|---|
  | NSE, gammelt → nytt | 0.970 → 0.983 | 0.864 → 0.894 | 0.786 → 0.816 | 0.671 → 0.694 | 0.513 → 0.536 |
  | Typisk feil | 3.4 → 2.5 % | 11.9 → 10.4 % | 18.1 → 16.2 % | 26.5 → 24.0 % | 37.9 → 34.9 % |
  | Feil ved stigning > 20 % | 21 → 15 % | 41 → 36 % | 51 → 47 % | 66 → 63 % | 87 → 86 % |
  | Stasjoner med lavere typisk feil | 136 av 143 | 122 | 116 | 104 | 103 |

  Leira, Jori, Eggedøla, Skogsåa og Kinna ble dårligere.
- **Tidligere oppsett** (snitt av NSE per stasjon, kortere testperiode enn over)
  (600 trær, ingen early stopping; `scripts/calibrate.py`, `--baseline` for oppsettet før 2026-11-02):

  | Dag | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
  |---|---|---|---|---|---|---|---|---|---|
  | Modell, 145 stasjoner (127 blader), de 55 gamle | 0.981 | 0.897 | 0.820 | 0.764 | 0.707 | 0.654 | 0.610 | 0.565 | 0.528 |
  | Modell, 145 stasjoner (127 blader), de 90 nye | 0.964 | 0.844 | 0.770 | 0.713 | 0.648 | 0.588 | 0.537 | 0.485 | 0.442 |
  | Modell, 55 stasjoner (31 blader) | 0.976 | 0.888 | 0.812 | 0.755 | 0.699 | 0.646 | 0.597 | 0.549 | 0.512 |
  | Før 2026-11-02 | 0.972 | 0.880 | 0.807 | 0.748 | 0.691 | 0.635 | 0.589 | 0.541 | 0.497 |
  | Persistens (i dag = i morgen) | 0.948 | 0.773 | 0.550 | 0.404 | 0.273 | 0.162 | 0.068 | −0.004 | −0.049 |

  F1 for padlbar vannføring går opp på alle dagene (dag 5: 0.629 → 0.644). 37–41 av 55 stasjoner blir bedre.
  Svakest er store, regulerte elver (Jori, Gudbrandsdalslågen, Mistra). Med 145 stasjoner ble Jori dårligere
  (dag 5: 0.378 → 0.246), trolig slipp fra magasin som modellen ikke ser. Stasjon oppstrøms ga i `eval_fast.py`
  NSE 0.714 → 0.720 på dag 4 for de 12 stasjonene som har en (Gudbrandsdalslågen +0.02), og ingen endring for
  de andre. Gevinsten er liten fordi vannet bruker timer, ikke døgn, og dagens timesmålinger allerede er med. Tallene i
  tidligere versjoner (0.98/0.90/0.82/0.71/0.61/0.51) kom fra `scripts/evaluate_fc.py` med early stopping og
  er ikke direkte sammenlignbare.
- **Rask evaluering av varianter:** `scripts/eval_fast.py` bruker fire halvårsperioder fra 2025, der hver
  trenes på alt før perioden. Den måler også feilen i log-vannføring ved stigning og fall (> 20 %) og hvor treg
  nedgangen er etter flomtopper. Hendelsesvekting ga størst gevinst. Vekting av prognoserader ga mest i siste
  periode, som har mest prognosedata å lære av.
- **Elvemodellen står for mer av feilen enn værmeldingen.** I `metrics_fc.json` (55 stasjoner) er NSE med kjent vær
  0.83 / 0.76 / 0.70 på dag 3 / 5 / 9, mot 0.82 / 0.71 / 0.51 med ekte prognoser. Av det modellen ikke forklarer, er altså
  93 % på dag 3, 81 % på dag 5 og 62 % på dag 9 der også når været er kjent.
- **Prøvd på andre elver (25.12.2026).** Rådataene til Elvepreds stasjoner var ikke tilgjengelige da endringene ble laget. De
  er derfor målt på 28 måleserier i samme dataformat: 19 franske elver med døgndata (CAMELS-FR), fem elver med timedata
  (fire i USA, én i Frankrike), og fire serier regnet ut fra dem (to nedstrøms, to regulerte). Vannføring og vær er
  målt; prognosefeilene er simulert og vokser med ledetiden. Samme tidssplitt og samme rader for begge oppsett:

  | Dag | 1 | 2 | 3 | 5 | 7 | 9 |
  |---|---|---|---|---|---|---|
  | NSE, gammelt oppsett | 0.941 | 0.889 | 0.822 | 0.726 | 0.656 | 0.576 |
  | NSE, nytt oppsett | 0.966 | 0.902 | 0.840 | 0.751 | 0.666 | 0.602 |
  | NSE, uten timesmodellen | 0.962 | 0.900 | 0.839 | 0.751 | 0.666 | 0.602 |
  | NSE, XGBoost alene med nye inndata | 0.962 | 0.896 | 0.833 | 0.740 | 0.654 | 0.587 |
  | Typisk feil, gammelt | 5.3 % | 9.4 % | 13.0 % | 18.2 % | 23.4 % | 27.7 % |
  | Typisk feil, nytt | 4.0 % | 8.5 % | 12.2 % | 17.5 % | 22.3 % | 26.6 % |
  | Feil ved stigning > 20 % | 35 → 27 % | 40 → 37 % | 49 → 46 % | 61 → 59 % | 75 → 72 % | 85 → 82 % |
  | Feil ved fall > 20 % | 12 → 9 % | 15 → 13 % | 17 → 15 % | 21 → 19 % | 27 → 24 % | 32 → 28 % |
  | Elver med lavere typisk feil | 26 av 28 | 27 | 26 | 23 | 22 | 23 |

  Timesmodellen kan bare hjelpe de ni seriene med timedata. Der falt typisk feil fra 5.5 til 2.4 % på dag 1 og fra 13.9 til
  12.4 % på dag 2 (uten timesmodellen 3.1 og 14.2 %), og for kjøringer om kvelden fra 20.3 til 18.6 % på dag 3 (uten: 20.1 %).
  Alle Elvepreds stasjoner har timedata.

  Typisk feil er snittet av |log(varslet/målt)| per elv, regnet om til prosent. Valgene over (inndata, størrelse på nettet)
  er tatt på de samme elvene, så tallene er trolig litt for pene. Resultatet for Elvepreds egne
  stasjoner står lenger opp.
- **Testet og forkastet:**
  - Egen MET Nordic-nedbør for dag 1–2 ga ingen gevinst.
  - LightGBM og XGBoost er like gode. XGBoost ble valgt fordi den er raskere på GPU.
  - Prognoseflagget `wx_fc` alene, uten vekting, ga ingen gevinst.
  - 25.12.2026, på prøveelvene over: en avrenningsmodell tilpasset hver stasjon som inndata til XGBoost ga bedre NSE med
    kjent vær (+0.01), men dårligere med prognosefeil. Å regne dag 2–9 fra siste måling i stedet for gårsdagens døgnmiddel
    ga lavere typisk feil, men for høye flomtopper. Ledetid etter klokkeslett hjalp ikke XGBoost. Prognosefeil på
    historiske døgn hjalp XGBoost alene, men ikke sammen med nettet. Større nett (128 celler), egen vekt per elv
    og korreksjon med elvas egne ferske prognosefeil ga ingenting.

## Drift

- **Trening og evaluering** kjøres lokalt (GPU), og modellene lagres i `data/models/`.
- **GitHub Actions** kjører hver 2. time: henter siste målinger, GTS (1–2 ganger i døgnet) og værprognose,
  predikerer, eksporterer statisk JSON og publiserer til GitHub Pages.
- **Koden:**
  - `backend/elvepred/features.py`, `hourly.py` og `model/{train,predict}.py`
  - `lstm.py` (nettet i NumPy og inndataene), `model/fit_lstm.py` (trening i PyTorch) og `analogs.py`
  - `calibration.py` (vekting og kalibrering) og `classify.py` (status og sannsynligheter)
  - `scripts/calibrate.py` (kalibrering og test av driftsoppsettet), `scripts/compare.py` (gammelt mot nytt oppsett),
    `scripts/eval_fast.py` (varianter) og `scripts/evaluate_fc.py` (eldre sammenligning av værkilder)
