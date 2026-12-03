# Gate ANPR on a Jetson Nano

Automatic Number Plate Recognition for a gate, running entirely on one NVIDIA Jetson Nano with a
USB webcam. The camera watches the entrance, the AI reads the plate, the plate is checked against a
list of allowed cars, and the system outputs one signal: **1 = open the gate, 0 = keep it closed**.

No PC and no cloud service are needed in daily operation. A web dashboard manages plates, users and
settings, and failed readings can be corrected and used to retrain the plate reader in Google Colab.

![Live page: the gate is open for an allowed plate](docs/images/live.png)

| | |
|---|---|
| Reading one photo (TensorRT, GPU) | about 0.1 s (84–106 ms median) |
| Decision (3 agreeing photos) | under 1 s from a still photo |
| Board power | 3.7 W idle, 4.3 W while reading (MAXN mode) |
| Hardware cost | about €330 per gate (approximate) |

## How it works

```mermaid
flowchart LR
    cam[USB webcam<br/>1920x1080 MJPEG] --> cap[anpr-capture<br/>motion detection<br/>5 photos/s]
    cap --> inc[(incoming/<br/>one folder)]
    inc --> rec[anpr-recognizer<br/>detector + OCR on GPU<br/>vote: 3 equal reads]
    rec --> gate{{Gate 0 / 1}}
    rec --> db[(SQLite<br/>plates, events,<br/>failures, users)]
    rec --> folders[(failed/ for review<br/>events/ plate crops)]
    hk[anpr-housekeeper<br/>disk quotas every 10 min] --> folders
    db <--> web[anpr-web<br/>dashboard :8080]
```

1. **Capture** (`anpr-capture`). The webcam runs at 30 fps. A cheap motion detector decides when
   to save photos: 5 per second with movement, 0.5 per second without. Photos are written
   atomically to `incoming/`; the live preview stays in RAM.
2. **Recognition** (`anpr-recognizer`). For each photo a YOLOv9-tiny detector finds the plates and
   the `cct_s_v2_global` reader (fast-plate-ocr) reads up to 10 characters and the country. Both
   run on the GPU with TensorRT.
3. **Decision.** A reading counts if every character is at least 60 % sure. The gate opens only
   when the same text appears in at least 3 photos of a car's passage and in at least 60 % of
   them, and the plate is `allowed` in the database. The signal stays at 1 for 5 s. Unknown or
   blocked plates, and any error, give 0.
4. **Images.** After a success all photos of the passage are deleted and only a small plate crop is
   kept. After a failure the best photo is renamed `FAIL_<reason>_<time>_<guess>.jpg` and moved to
   `failed/` for review. A clean-up service keeps the SD card within quotas.
5. **Dashboard** (`anpr-web`). Flask + waitress on port 8080. It never runs the AI, so it cannot
   slow down the gate.

All services are systemd units with watchdogs: they start at boot, restart on failure, and the
gate stays at 0 while anything is wrong.

## Dashboard

| Page | What it is for | Who |
|---|---|---|
| Live | Gate signal, camera preview, last decision, health | everyone |
| Plates | Allowed and blocked plates: search, add, edit, delete | everyone |
| Events | History of every decision, with filters | everyone |
| Review | Correct failed readings and save them as training data | everyone |
| Test image | Upload a photo and see what the system would decide (gate untouched) | everyone |
| System | Services, CPU/GPU, memory, temperatures, power, disk use, models | everyone |
| Settings | Every threshold and limit, with explanations | admin |
| Users | Accounts and roles (admin, operator) | admin |
| Audit log | Who changed what and when | admin |
| Dataset | Training data per country, ZIP export, training notebook, model versions | admin |

<table>
<tr>
<td><img src="docs/images/plates.png" alt="Plates page"><br><sub>Plates</sub></td>
<td><img src="docs/images/events.png" alt="Events page"><br><sub>Events</sub></td>
</tr>
<tr>
<td><img src="docs/images/review.png" alt="Review page"><br><sub>Review: correct a failed reading</sub></td>
<td><img src="docs/images/test.png" alt="Test image result"><br><sub>Test image</sub></td>
</tr>
<tr>
<td><img src="docs/images/system.png" alt="System status page"><br><sub>System status</sub></td>
<td><img src="docs/images/settings.png" alt="Settings page"><br><sub>Settings (top of the page)</sub></td>
</tr>
<tr>
<td><img src="docs/images/dataset.png" alt="Dataset page"><br><sub>Dataset and models</sub></td>
<td align="center"><img src="docs/images/live-mobile.png" alt="Live page on a phone" width="220"><br><sub>Live page on a phone</sub></td>
</tr>
</table>

The screenshots use demonstration data.

## Hardware

| Part | Used here |
|---|---|
| Computer | NVIDIA Jetson Nano Developer Kit, 4 GB |
| System | JetPack 4.6.6 (L4T R32.7.6, Ubuntu 18.04), Python 3.6, TensorRT 8.2, CUDA 10.2 |
| Camera | Sandberg USB Webcam Pro (UVC, 1080p 30 fps, autofocus) |
| Storage | microSD card, 32 GB or more |
| Power | 5 V 4 A barrel-jack supply (jumper J48) for the 10 W mode |

The 0/1 signal is shown on the dashboard and served at `GET /api/gate`. The code has a small
output interface so that a relay on the GPIO pins can drive a real barrier later.

## Install

On a Jetson Nano with JetPack 4.6.6:

```bash
git clone https://github.com/joaofmsilvaa/jetson-anpr-gate.git ~/anpr
cd ~/anpr
sudo deploy/setup_jetson.sh
```

The script installs packages, creates the `anpr` service user, copies the code to `/opt/anpr/app`,
installs the models, builds the TensorRT engines (about 15 minutes the first time), installs and
starts the services, and asks for the first administrator. It can be run again to update.

Then open `http://<Nano IP>:8080`, or `http://192.168.55.1:8080` over the micro-USB cable.

Check everything with the self-test (about 1 minute, ends with PASS or FAIL and the reasons):

```bash
/opt/anpr/app/tools/jetson_selftest.sh
```

It checks versions, services, camera, disk and temperature, sends a reference photo through the
running recognizer, compares TensorRT with the CPU on the same images, and measures power and
latency in both power modes. The full guide, in Portuguese, is in [`docs/INSTALL.md`](docs/INSTALL.md).

## Retraining with failed images

1. Correct failed readings on the **Review** page; each one becomes a training example.
2. Download the training data (ZIP with `images/` and `labels.csv`) and the notebook from the
   **Dataset** page.
3. Run [`notebooks/finetune_ocr_colab.ipynb`](notebooks/finetune_ocr_colab.ipynb) in Google Colab
   with a GPU. It fine-tunes `cct_s_v2_global` from its published weights, compares accuracy before
   and after, and downloads `anpr-model.zip`.
4. Install it on the Nano:

   ```bash
   cd /opt/anpr/app
   sudo /opt/anpr/venv/bin/python -m anpr.models install ~/anpr-model.zip
   ```

   The tool checks the model, compares its accuracy with the current one on the plates stored on
   the Nano, builds the TensorRT engine, tests it and only then switches to it.
5. Go back with `sudo /opt/anpr/venv/bin/python -m anpr.models rollback`.

## Disk, energy and safety

- **Disk:** all saved images limited to 8 GB, failures to 3 GB, decision crops kept 90 days,
  recording stops below 2 GB free, logs limited to 200 MB. Training data is never deleted
  automatically. All limits are editable in Settings.
- **Energy:** the AI works only when there is movement. The administrator can switch between MAXN
  (10 W) and 5 W on the System page.
- **Security:** PBKDF2 password hashes, login lock after 5 failed attempts, CSRF protection on every
  form, two roles, an audit log of every change. The dashboard uses plain HTTP; use HTTPS or a
  private network in production.

## Repository layout

```
anpr/
  capture/       camera, motion detection, writing photos to incoming/
  recognizer/    detection + OCR, passages and voting, decision, image lifecycle
  inference/     TensorRT and ONNX Runtime backends, detector, plate reader
  logic/         plate rules, voting, passages
  storage/       SQLite schema, migrations, queries
  web/           Flask dashboard, templates, static files, all UI strings
  housekeeper/   disk quotas and clean-up
  models/        install, activate and roll back model versions
  selftest.py    on-device self-test
deploy/          installer, systemd units, sudoers rule, JetPack upgrade script
tools/           engine build, self-test, sample recorder and evaluation, image reader
models/prepared/ ONNX models adapted for TensorRT 8.2 and the plate config
notebooks/       Colab fine-tuning notebook
docs/            design, plan, environment notes, installation guide, screenshots
tests/           pytest suite
```

## Tests

```bash
python3 -m venv --system-site-packages .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
```

139 tests run on the Nano itself (Python 3.6, SQLite 3.22), including a full run from a folder of
images to a gate decision with the real models.

## Models and credits

- Plate detector: YOLOv9-tiny 512 from [open-image-models](https://github.com/ankandrew/open-image-models) (MIT).
- Plate reader: `cct_s_v2_global` from [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) (MIT).
- Both are used as published, with the reader's ONNX file patched for TensorRT 8.2 (float input,
  opset 13). The test photo in `tests/assets/` comes from the same authors.

University project: a complete ANPR gate system built on industrial-class edge hardware.
