# Ambiente real do Nano (verificado 2026-11-26)

| Item | Antes da atualização |
|---|---|
| Arquitetura / glibc | aarch64 / 2.27 |
| L4T / JetPack | R32.6.1 / 4.6 (pacote `nvidia-jetpack` não instalado) |
| TensorRT | 8.0.1.6 (`/usr/src/tensorrt/bin/trtexec` presente) |
| Python / numpy / OpenCV | 3.6.9 / 1.13.3 / 4.1.1 |
| SQLite (Python) | 3.22.0 |
| Webcam | `/dev/video0` "Sandberg USB Webcam Pro"; MJPEG 1280x720@30 lido com OpenCV V4L2 |
| Sensor de potência | INA3221 em `/sys/bus/i2c/drivers/ina3221x/6-0040` |
| Fuso | Europe/Vilnius (EET) |
| Disco / RAM | 29 GB (16 GB livres) / 3,9 GB |

Decisão com o utilizador: atualizar para R32.7.x (JetPack 4.6.6, TensorRT 8.2.1) com
`deploy/upgrade_jetpack_r32.7.sh` antes da etapa 2. Comandos sudo são corridos pelo utilizador.

## Modelos descarregados (sha256)
- yolo-v9-t-384-license-plates-end2end.onnx 888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8
- cct_s_v2_global.onnx 384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b
- cct_s_v2_global_plate_config.yaml 0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6
- cct_s_v2_global.keras dc6db494714d88e1fb0a21b4e4e96089842dd5440418262abfc382454453c2c8
- cct_s_v2_global_model_config.yaml 244c3c712205750e9747bca4707cd553a84005f41959745bff676b0fca8faba3

## Depois da atualização (verificado 2026-11-26)

| Item | Valor |
|---|---|
| L4T / JetPack | R32.7.6 / 4.6.6 |
| TensorRT | 8.2.1.9 (`python3-libnvinfer` 8.2.1) |
| Python / numpy / OpenCV / SQLite | 3.6.9 / 1.13.3 / 4.1.1 / 3.22.0 |
| ONNX Runtime | 1.11.0 (`onnxruntime_gpu-1.11.0-cp36-cp36m-linux_aarch64.whl`, wheel da NVIDIA, sha256 `c46bc2d74396a12a596de295616094738f07dc0a0aa837be1647d17a997218cf`) |
| pip na venv | 21.3.1 (última com Python 3.6); protobuf 3.19.6; flatbuffers 1.12; pytest 7.0.1 |

Venv de desenvolvimento: `python3 -m venv --system-site-packages .venv` (vê `tensorrt`, `cv2`, `numpy` do JetPack).
O wheel do ONNX Runtime vem de `https://nvidia.box.com/shared/static/pmsqsiaw4pg9qrbeckcbymho6c01jj4z.whl`
(fórum da NVIDIA, testado pela NVIDIA no JetPack 4.6.3). O `onnx` e o `pycuda` não têm wheels para
Python 3.6 aarch64; não são precisos (ver abaixo).

## Etapa 2: modelos e inferência

Os ONNX originais não carregam tal como estão; as alterações são feitas com `tools/onnx_wire.py`, um
editor mínimo do formato protobuf em Python puro, e ficam em `models/prepared/`:

| Modelo | Problema | Alteração |
|---|---|---|
| Detetor YOLOv9-t-384 end2end (opset 17, NMS embutido) | TensorRT 8.2 aceita-o tal como está; ONNX Runtime 1.11 só aceita até ao opset 16 | opset 17 → 16 (nenhum operador do grafo muda entre 16 e 17). O NMS continua dentro do modelo |
| OCR cct_s_v2_global (opset 15, entrada uint8) | TensorRT 8.2 não aceita entradas uint8; e falha no `Reshape` do opset ≥ 14 ("Attribute not found: allowzero") | entrada uint8 → float32 (o primeiro nó já é `Cast` para float); opset 15 → 13 (o grafo não usa nenhum operador que mude entre 13 e 15) |

Os dois backends usam os mesmos ficheiros preparados. Um teste confirma que o OCR preparado dá as mesmas
saídas que o original (tolerância 1e-5).

TensorRT a partir do Python: sem pycuda; `anpr/inference/cuda_rt.py` chama a `libcudart` por `ctypes`.

| Tempos (Nano, MAXN) | TensorRT FP16 | ONNX Runtime CPU |
|---|---|---|
| Detetor 384 (só GPU, trtexec) | ~28 ms | ~310 ms |
| OCR, 1 matrícula | ~23 ms | ~240 ms |

O fast-alpr recorta a matrícula exatamente pela caixa do detetor (sem margem); a margem é configurável
e o valor por defeito fica 0 até ser medido com as fotos reais.
