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
