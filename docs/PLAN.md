# Plano de implementação

Derivado de `docs/DESIGN.md` (secção 11). Cada etapa termina com testes a passar no Nano e um commit.
Estado atualizado a cada etapa.

| # | Etapa | Estado |
|---|---|---|
| 1 | Ambiente verificado, modelos descarregados, JetPack 4.6.6 | feito |
| 2 | Inferência: TensorRT + CPU, `tools/read_image.py` | feito; ponto de controlo OK (KOO990 LT, conf 1,00, foto de telemóvel) |
| 3 | Captura + movimento + `incoming/`; `tools/record_samples.py`; pedir gravações | — |
| 4 | Recognizer: passagens, votação, decisão, ciclo de vida das imagens, SQLite | — |
| 5 | Dashboard mínima (login, Ao vivo, Matrículas) + systemd → demonstração completa | — |
| 6 | Revisão, Testar imagem, Eventos, Estado do sistema | — |
| 7 | Definições, Utilizadores, Auditoria, housekeeper, modo de energia | — |
| 8 | Dataset, notebook Colab, instalação de modelos | — |
| 9 | `setup_jetson.sh`, `jetson_selftest.sh`, `INSTALL.md` | — |

## Estrutura do pacote

```
anpr/
  inference/   cuda_rt (ctypes), backends (TensorRT | ONNX Runtime CPU), detector, ocr, regions, reader
  logic/       normalização, correção lituana, passagens/votação, decisão          (etapa 4)
  storage/     SQLite: ligação, migrações, repositórios                             (etapa 4)
  capture/     fontes (V4L2, vídeo, pasta), movimento, gravação atómica             (etapa 3)
  recognizer/  serviço: incoming/ + jobs/ → eventos, falhas, cancela                (etapa 4)
  web/         Flask: rotas, templates, estáticos, textos da interface num ficheiro (etapa 5)
  housekeeper/ quotas, retenção, VACUUM                                             (etapa 7)
  common/      config/definições, systemd notify, paths, logging
tools/  onnx_wire.py, build_engines.sh, read_image.py, record_samples.py, selftest, install_model
models/prepared/  ONNX preparados + configuração do OCR (no git); models/engines/ (gerado, fora do git)
```

## Notas por etapa

### Etapa 2
- Detalhes das alterações aos modelos e tempos: `docs/ENVIRONMENT.md`.
- Valores de referência do pré-processamento: o código é uma cópia direta das funções das bibliotecas
  (commits registados nos cabeçalhos dos módulos) e os testes confirmam os resultados nas imagens de
  teste dos próprios autores (`tests/assets/`, licença MIT). O notebook Colab com valores numéricos de
  referência fica para a etapa 8, junto com o de treino.
- Margem do recorte: 0 por defeito (como o fast-alpr); medir 0 vs 8% com as fotos reais.
