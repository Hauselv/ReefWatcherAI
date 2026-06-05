# Aquarium Monitoring V1

Lokales Webcam-Monitoring fuer ein Aquarium: Wasserstand erkennen, Fische grob zaehlen,
Aktivitaet berechnen, Messwerte speichern und im Dashboard anzeigen.

## Start

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[test]"
.\.venv\Scripts\python -m aquarium_monitor.app --host 127.0.0.1 --port 8000
```

Dann `http://127.0.0.1:8000` oeffnen. Beim ersten Start werden Demo-Daten erzeugt.

## Webcam-Betrieb

- `config.yaml` anpassen: Kameraquelle, ROIs, Wasserstands-Kalibrierung und Schwellwerte.
- `POST /api/capture-now` nimmt ein Bild auf, analysiert es und speichert eine Observation.
- `POST /api/analyze-path` analysiert ein vorhandenes Einzelbild:

```json
{ "path": "C:/path/to/aquarium.jpg" }
```

## Import

Im Dashboard gibt es links den Menuepunkt `I`.

- Testbilder werden unter `data/imports/test_images` abgelegt und koennen direkt analysiert werden.
- Trainingsbilder landen unter `data/training/images`.
- Labels oder Annotationen landen unter `data/training/labels`.
- `data/training/manifest.jsonl` protokolliert importierte Trainingspaare und Notizen.

## Labeling

Im Dashboard gibt es links den Menuepunkt `Import & Labeling`, dort den Unterpunkt `Labeln`.

- Trainings- und Testbilder werden aus der lokalen `data/`-Ablage geladen.
- Rechtecke per Maus ziehen, `Undo` oder `Clear` nutzen, dann `Labels speichern`.
- Gespeichert wird YOLO-Format in `data/training/labels/<bildname>.txt`.
- Klassen werden in `data/training/classes.json` und YOLO-kompatibel in `data/training/classes.txt` gespeichert.
- Neue Fischsorten koennen direkt im Label-Tab hinzugefuegt und danach als aktive Klasse verwendet werden.

## YOLO

Ohne Modell nutzt V1 eine einfache Heuristik fuer fischartige Konturen. Fuer echte
Fischzaehlung ein eigenes YOLO-Modell trainieren und dann installieren:

```powershell
.\.venv\Scripts\python -m pip install -e ".[yolo]"
```

Danach `model.yolo_model_path` in `config.yaml` auf die `.pt`-Datei setzen.

## YOLO-World

Als Zwischenloesung bis zur SAM3-Freigabe ist YOLO-World aktiviert. Es ist keine Segmentierung,
sondern Open-Vocabulary-Detection: Die App sucht Bounding-Boxes anhand von Textklassen wie
`fish`, `guppy` oder `neon tetra`. Das passt gut fuer grobe Fischzaehlung und ist auf CPU viel
schneller als SAM3.

```yaml
model:
  yolo_world_enabled: true
  yolo_world_model_path: models/yolov8s-worldv2.pt
  yolo_world_prompts:
    - fish
    - aquarium fish
    - guppy
    - neon tetra
  yolo_world_confidence: 0.10
  yolo_world_device: cpu
```

Die Gewichte `yolov8s-worldv2.pt` sind frei verfuegbar und liegen hier unter `models/`.
Bei echten Aquariumfotos sollten wir die Promptliste und Confidence nach den ersten 50-100 Bildern
kalibrieren.

## SAM3

SAM3 ist als Prompt-Test vorbereitet. Ohne `sam3.pt` laeuft die App weiter mit YOLO oder Heuristik,
zeigt aber im Dashboard `SAM3 Setup fehlt`.

1. Zugriff auf die SAM3-Gewichte auf Hugging Face anfordern:
   `https://huggingface.co/facebook/sam3`
2. Nach Freigabe einen Hugging-Face-Token als `HF_TOKEN` setzen und den Download starten:

```powershell
$env:HF_TOKEN = "hf_..."
.\scripts\download_sam3.ps1
```

Alternativ `sam3.pt` manuell lokal unter `models/sam3.pt` ablegen.
3. SAM3-Extra installieren:

```powershell
.\.venv\Scripts\python -m pip install -e ".[sam3]"
```

4. Setup pruefen:

```powershell
.\.venv\Scripts\aquarium-sam3-check.exe
.\.venv\Scripts\aquarium-sam3-check.exe --image data/images/demo_000.jpg --prompt fish
```

5. Bei anderem Speicherort `config.yaml` anpassen:

```yaml
model:
  sam3_enabled: true
  sam3_model_path: C:/path/to/sam3.pt
  sam3_prompts:
    - guppy
    - neon tetra
  sam3_device: cpu
  sam3_half: false
  sam3_imgsz: 784
```

CPU-Erwartung: SAM3 ist gross; `sam3.pt` ist etwa 3.45 GB. Der erste Lauf muss Modell und Text-
Encoder laden und ist deutlich langsamer als Folgeaufrufe. Auf einem Desktop-CPU-System ist fuer
1080p-Aquarium-Bilder eher mit Sekunden bis Minuten pro Bild zu rechnen, nicht mit Echtzeit.
Fuer V1 passt das trotzdem, wenn SAM3 nur alle paar Minuten oder als Labeling-/Pruefwerkzeug laeuft.
`sam3_imgsz` kann fuer Tempo reduziert werden, kostet aber Genauigkeit bei kleinen Fischen.
Der Wert sollte durch 14 teilbar sein; `784` ist ein guter CPU-Startwert.
Gemessen auf diesem Rechner: CLI-Erstlauf ca. 20-22s, zweiter Lauf im selben Prozess ca. 9-11s.
Der Dashboard-Server cached den SAM3-Predictor im Prozess, damit die wiederholte Analyse nicht jedes
Mal das 3.2-GB-Modell neu laden muss.

Der Status ist im Dashboard und unter `GET /api/sam3/status` sichtbar. Unter `Import & Labeling`
gibt es den Unterpunkt `SAM3 Test`: Bild auswaehlen, Prompts eintragen und ein Overlay erzeugen.
Auf Windows mit AMD RX 6700 XT ist GPU-Beschleunigung ueber ROCm/PyTorch nicht verlaesslich als
Standardpfad einzuplanen; CPU oder ein Linux/WSL-ROCm-Setup sind die konservativen Optionen.

## WSL-Fallback

Auf diesem Rechner ist Ubuntu unter WSL2 als separater SAM3-Fallback vorbereitet. Die Umgebung liegt
in WSL unter `/root/.venvs/aquarium-sam3` und greift auf dieses Projekt unter `/mnt/c/...` zu.

Setup pruefen:

```powershell
.\scripts\wsl_sam3_check.ps1
```

WSL-Server starten, parallel zum Windows-Server auf Port 8001:

```powershell
.\scripts\wsl_run_server.ps1
```

Dann `http://127.0.0.1:8001` oeffnen. Auch hier muss `models/sam3.pt` vorhanden sein, bevor SAM3
eine echte Preview ausfuehren kann. WSL sieht `/dev/dxg`, aber die vorhandene RX 6700 XT ist in den
aktuellen AMD-Matrizen kein offizieller PyTorch-ROCm-Zielpfad; der vorbereitete WSL-Pfad ist daher
zunaechst ein robuster Linux/CPU-Fallback.

### Experiment: RX 6700 XT ROCm-Override

Die RX 6700 XT ist `gfx1031`. Der bekannte Community-Trick ist, sie fuer ROCm als nahe
verwandte `gfx1030`-Karte zu maskieren:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0
```

Unter WSL kommt bei aktuellen ROCDXG/Legacy-Setups oft zusaetzlich dazu:

```bash
HSA_ENABLE_DXG_DETECTION=1
```

Probe aus Windows starten:

```powershell
.\scripts\wsl_rocm6700_probe.ps1
```

Stand auf diesem Rechner: ROCm 7.2.3, ROCDXG 1.2.0 plus gepatchter Device-ID-Tabelle und
PyTorch `2.12.0+rocm7.2` sind in WSL installiert. `rocminfo` und PyTorch sehen die RX 6700 XT,
aber der Kernel-Smoke-Test haengt beim ersten echten GPU-Launch. Das ist kein SAM3-Problem,
sondern der WSL/ROCDXG/Windows-Treiberpfad fuer diese nicht offiziell gelistete RDNA2-Karte.
Der aktuelle Windows-Treiber meldet Adrenalin `26.5.2`, intern aber `25.10.43.10`; AMDs WSL2-
Anleitung verweist auf die `26.2.2`/`25.30...`-Schiene. Ohne erfolgreiches Kernel-Smoke sollte
SAM3 unter WSL nicht auf ROCm gestartet werden.

SAM3-Check mit Override starten:

```powershell
.\scripts\wsl_sam3_check.ps1 -ExperimentalRocm6700XT
```

WSL-Server mit Override starten:

```powershell
.\scripts\wsl_run_server.ps1 -ExperimentalRocm6700XT
```

Dieser Pfad ist experimentell. Er kann erst funktionieren, wenn ROCm/ROCDXG in WSL installiert ist
und `rocminfo` die GPU sieht. Danach muss `torch.cuda.is_available()` in der WSL-venv `True` melden;
PyTorch-ROCm nutzt trotz AMD-GPU weiterhin die `torch.cuda` API.

## Webcam-Monitor

- `POST /api/monitor/start` startet die wiederholte Aufnahme im konfigurierten Intervall.
- `POST /api/monitor/stop` stoppt sie.
- `GET /api/monitor/status` zeigt Laufzustand, letztes Capture und Fehler.
- `POST /api/capture-now` bleibt fuer Einzelaufnahmen verfuegbar.

## LLM-Report

Warnungen entstehen regelbasiert. Das LLM darf nur formulieren. Fuer LLM-Texte:

- `OPENAI_API_KEY` lokal setzen
- `reporting.use_llm: true` in `config.yaml`
- optional `reporting.model` anpassen

## Tests

```powershell
.\.venv\Scripts\python -m pytest
```
