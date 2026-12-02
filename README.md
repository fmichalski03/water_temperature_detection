# Klasyfikacja temperatury wody na podstawie dźwięku

Etap I, krok 1: analiza techniczna zbioru bez modyfikowania WAV.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python 01_analyze_dataset.py
.venv/bin/python -m unittest discover -s tests -v
```

Domyślnie skrypt przeszukuje rekurencyjnie `dataset/` (także rozszerzenie
`.WAV`) i zapisuje wyniki w `reports/stage1/`:

- `metadata.csv`: jeden wiersz na każdy plik, również pusty lub uszkodzony;
- `dataset_report.md`: statystyki, ograniczenia metody i lista do kontroli;
- `duration_histogram.png` i `class_counts.png`: wykresy.

Ścieżki CSV są względne wobec datasetu. `class` rozpoznawana jest po katalogu
lub tokenach nazwy: `cool`/`cold` → `cold`, `hot` → `hot`.
Sprzeczne etykiety mają wartość `ambiguous`, brak etykiety — `unknown`.
`frames` oznacza liczbę ramek czasowych, `channels` liczbę kanałów;
`clipped_fraction` liczony jest względem wszystkich próbek wszystkich kanałów.
`quiet_fraction` to ważony długością udział cichych okien kanałów,
`quiet_channel_max_fraction` to największy udział dla pojedynczego kanału.
`silent` oznacza sygnał dokładnie zerowy, nie samo niskie RMS.

Parametry są konfigurowalne:

```bash
.venv/bin/python 01_analyze_dataset.py --dataset dataset --output reports/stage1 \
  --clip-threshold 0.999 --quiet-dbfs -50 --window-ms 20
```

Próg przesterowania służy wykrywaniu podejrzeń, nie diagnozie analogowego
clippingu. RIFF/RIFX PCM i float dekoduje SciPy; RF64 nie jest obsługiwany.
Nieznane dodatkowe chunki mogą generować ostrzeżenia bez uszkodzenia audio.
Pusty lub nieistniejący katalog kończy program błędem; pojedynczy uszkodzony
plik trafia do CSV i nie zatrzymuje analizy pozostałych.

Wyniki bieżącego zbioru: 414 nagrań, około 1 s każde, 16 kHz, mono.
Aktualny PLAN.md zakłada wejście 1 s (16000 próbek przy 16 kHz), zgodne
z długościami nagrań. W kolejnym kroku należy ustalić wspólną dla obu modeli
zasadę dopełniania krótszych i przycinania dłuższych plików do 16000 próbek.
Parametry analizy widmowej: N_FFT = 512, HOP_LENGTH = 256, N_MELS = 32.
Nie wykonywano odsłuchu ani oceny
istotności cichych fragmentów; nagrania pozostają w całości.

Kontekst naukowy: [notatka z obu artykułów](reports/literature_notes.md).

Raporty projektu są prowadzone w Markdown; wykresy i diagramy są zapisywane jako obrazy i dołączane do raportów.

Analiza poziomów sygnału jest częścią skryptu 01. Raport Markdown zawiera
rozkład RMS i peak według klas, percentyle, ocenę rozrzutu oraz hipotetyczny
gain. Nowy wykres: `reports/stage1/recording_levels.png`.

Do CSV dodano:
- `peak_dbfs`: szczyt próbek w dBFS;
- `active_rms_dbfs`: RMS próbek kanałów w oknach powyżej progu ciszy;
- `ac_rms_dbfs`, `dc_offset_max`: RMS po diagnostycznym odjęciu średniej
  kanałów oraz największy moduł średniej kanału;
- `crest_factor_db`: peak minus RMS;
- `headroom_db`: zapas szczytu próbek do 0 dBFS;
- `gain_to_target_db`: hipotetyczne wzmocnienie do celu RMS;
- `peak_safe_gain_db`: ten sam gain ograniczony szczytem do −1 dBFS.

Parametry: `--target-rms-dbfs -20` i `--level-spread-db 10`.
Próg rozrzutu dotyczy P95−P5 RMS. Są to heurystyki do eksperymentu, nie
zalecenia standardu głośności. Mierzymy poziom cyfrowy, nie LUFS ani SPL.
RMS aktywnych okien nie jest detektorem nalewania; brak aktywnych okien daje
`-inf`. Dla dokładnie zerowego sygnału gain, crest factor i headroom są puste,
ponieważ nie wyznaczamy sensownego wzmocnienia ciszy. Pomiary RMS w CSV
zachowują `-inf`; percentyle i wykresy pomijają takie wartości.

Audyt nie normalizuje nagrań. Wyboru metody dokonać przez porównanie na
train/validation, z tym samym preprocessingiem obu klas i obu modeli.


Diagnostyczny klasyfikator RMS (po uruchomieniu skryptu 01):

```bash
.venv/bin/python 02_rms_logistic_baseline.py
```

Jedyną cechą jest RMS w dBFS z metadata.csv. Pipeline StandardScaler +
LogisticRegression jest oceniany metodą 5-fold out-of-fold; skalowanie
dopasowywane jest wewnątrz treningu. Wyniki, macierz pomyłek i ograniczenia
opisuje reports/rms_baseline/rms_report.md. Predykcje zapisują się do CSV,
metryki i współczynniki końcowego dopasowania do JSON. Seed domyślny: 42.
To diagnostyka z podziałem po plikach, bez potwierdzonego grupowania sesji.
Po zmianie datasetu odświeżyć kolejno skrypty 01, 02 i 01 (podsumowanie).

Augmentacja wcześniej wydzielonego treningu:
```bash
.venv/bin/python 03_augment_dataset.py --input data/train --output data/train_augmented --seed 42
```
Ścieżki są przykładowe: podział train/validation/test trzeba wykonać wcześniej.
Nie uruchamiać na całym dataset przed podziałem. Skrypt nie modyfikuje źródeł
i odmawia zapisu do niepustego katalogu albo katalogu zagnieżdżonego we wejściu.

Domyślny `--mode all` tworzy po trzy wersje pliku: gain, noise, both.
Można wybrać pojedynczy wariant przez `--mode gain|noise|both`.
Gain: U(−3,+3) dB; szum Gaussa: SNR U(25,40) dB. Both: gain, potem noise.
RMS szumu jest dobierany osobno dla kanałów; kanały zerowe nie dostają szumu.
Zachowujemy długość, sample rate i liczbę kanałów. Wyjście: float32 WAV.

Przy ryzyku clippingu gain jest ograniczany; po szumie wspólne przeskalowanie
sygnału i szumu do peak 0,999 zachowuje SNR. Parametry wylosowane i rzeczywiste
oraz błędy zapisuje augmentation_manifest.csv. Raport: augmentation_report.md.
Oryginały nie są kopiowane do wyjścia; pochodne można dodać do oryginalnego
treningu. Walidacja/test pozostają bez augmentacji. Te same pochodne należy
wykorzystać dla MLP i CNN.

Podział oryginałów (wykonany, seed 42):
```bash
.venv/bin/python 00_split_dataset.py
```
Wynik: data/train — 332 pliki, data/validation — 42, data/test — 40.
80/20 interpretujemy jako 80% trening i 20% łącznie walidacja + test.
StratifiedGroupKFold: 8 z 10 foldów trening, po jednym na validation/test,
stratyfikacja po klasie × osobie/rodzinie nazwy; identyczne zdekodowane
sygnały pozostają w jednym podzbiorze. Rzeczywiste proporcje są przybliżone.
Nieznane osoby nie są odgadywane z rodzin nazw. Brak potwierdzonych sesji.
Raport Markdown: data/split_report.md; manifest: data/split_manifest.csv.
Oryginały pozostają bez zmian; wyjście niepuste blokuje ponowne wykonanie.
Augmentację wykonuj teraz wyłącznie na data/train.

Ekstrakcja reprezentacji (oryginalne dane po podziale):
```bash
.venv/bin/python 04_extract_features.py
```
Wyniki w features/: osobny NPZ na nagranie (waveform, zespolone STFT,
power, log_power, log_mel, MFCC, wektor features), train_mlp.npz,
validation_mlp.npz, test_mlp.npz, mlp_scaler_train.npz, config.json,
feature_manifest.csv i representations.png. Output musi być nowy/pusty.

CNN: log_mel ma rozmiar (32,63); przy ładowaniu dodać oś kanału (1,32,63).
MLP: X ma 44 kolumny. Przed treningiem i inferencją używać
(X - mean) / scale z mlp_scaler_train.npz; X w archiwach nie jest jeszcze
standaryzowany. Kolejność nazw w feature_names. y: cold=0, hot=1.

STFT: centrowanie, zera na brzegach, okresowe okno Hann 512, hop 256,
rFFT / suma okna. Mel HTK 0–8000 Hz, 32 trójkąty o sumie wag 1.
Logarytm mocy względem 1, floor 1e-12, bez top_db i normalizacji głośności.
MFCC: DCT-II ortho na log-Mel dB, 13 współczynników z c0.
Krótsze WAV są dopełniane z prawej; dłuższe przycinane do pierwszej sekundy.
Augmentację stosować przed ekstrakcją; bieżący przebieg nie obejmuje augmentacji.

Aby uwzględnić wszystkie wersje treningowe z kroku 03, użyj nowego katalogu
wyjściowego i manifestu augmentacji:

```bash
.venv/bin/python 04_extract_features.py --manifest data/split_manifest.csv \
  --augmentation-manifest data/train_augmented/augmentation_manifest.csv \
  --output features_with_augmentation
```

Skrypt dołącza augmentacje do oryginałów treningowych, odrzuca źródła spoza
treningu i dopasowuje skalowanie MLP na wynikowym zbiorze treningowym.
Walidacja i test zawierają wyłącznie oryginalne nagrania.

Ekstrakcja STFT, filtrów Mel i MFCC korzysta z librosa 0.11; wersja zapisana w features/config.json.

Raport reprezentacji znajduje się w reports/raport_zbiorczy.md#ekstrakcja-reprezentacji-wykonana.


Modele i trening:

```bash
python mlp.py --features features --output runs/mlp --epochs 100
python cnn.py --features features --output runs/cnn --epochs 100
```

Klasy `MLP` i `CNN` zwracają dwa logity: cold=0, hot=1.
Wrappery `MLPTrainer` i `CNNTrainer` mają metody `fit_features()` i `fit()`
na tablicach train/validation. CNN współdzieli implementację treningu z mlp.py.
Wyjście musi być nowe lub puste. GPU jest wybierane automatycznie; dostępne
są `--device`, `--seed`, `--batch-size` i `--patience`.

[Opis architektur i checkpointów](reports/models.md).
