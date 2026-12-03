# ANPR para cancela com Jetson Nano: documento de design

Data: 2026-11-26 · Estado: pronto para implementação. As questões que ficaram em aberto foram
resolvidas com valores por defeito, marcados na secção 13; o utilizador pode alterá-los.

> Nota (2026-11-26): o ambiente real verificado no Nano difere da secção 3 (JetPack 4.6 / TensorRT
> 8.0.1 antes da atualização). Ver `docs/ENVIRONMENT.md`.

**Para quem vai construir:** este documento é para a equipa que desenvolve o sistema no próprio Jetson Nano.
Antes de escrever código: confirmar o ambiente real (secção 3, "Primeiros passos no Nano"), escrever um
plano de implementação por etapas a partir deste documento, e seguir a ordem de construção da secção 11.
Trabalhar num repositório git em `~/anpr`, com commits pequenos por etapa.

## 1. Intenção e porquê

Projeto universitário de um subgrupo de 4 pessoas: preparar, sobre hardware real, um sistema de
reconhecimento automático de matrículas (ANPR) que fica numa caixa junto a uma cancela e emite um
único sinal, abrir (1) ou não abrir (0). O sistema é "vendido a um cliente": tem de funcionar sozinho,
de forma fiável, estável e precisa, e tem de ser explicável num relatório.

Na avaliação final, os alunos tiram fotos de carros com o telemóvel, mostram-nas no ecrã do telemóvel
à câmara ligada ao Nano, e o sistema tem de ler a matrícula e dar o sinal. Não podem usar PCs
próprios: só o hardware da aula ou serviços na cloud.

O enunciado pede explicitamente:
- captar imagens e gravá-las em disco; um sistema de IA abre a imagem do disco e reconhece a matrícula;
- papéis de utilizador e base de dados de matrículas permitidas;
- todas as imagens num diretório; após sucesso apagar; sem sucesso, renomear e mover para outro diretório;
- pensar no espaço em disco, energia, velocidade, e no treino com as imagens falhadas;
- etapas sugeridas: recognition, retrain, move images, train, model deploy, software, gestão de
  imagens, base de dados, sistema de gravação de imagens, captura.

O utilizador acrescentou: dashboard web fácil de usar, que siga princípios de usabilidade, para os
papéis definidos.

## 2. Objetivos, não-objetivos, anti-objetivos

### Objetivos
1. Detetar e ler matrículas a partir da webcam USB, incluindo fotos mostradas no ecrã de um telemóvel
   (reflexos, moiré, inclinação).
2. Ler principalmente matrículas da Lituânia, mas também de outros países, e decidir pela base de
   dados: matrícula permitida → 1; bloqueada ou desconhecida → 0.
3. Ciclo de vida de imagens em pastas, exatamente como o enunciado descreve (secção 7.4).
4. Dashboard web para dois papéis, Administrador e Operador (secção 7.6).
5. Fluxo de retreino: revisão das falhas → dataset etiquetado → afinação do OCR na cloud → instalação
   do novo modelo no Nano (secção 7.7).
6. Controlo de espaço em disco num cartão de 32 GB, medição e controlo de energia, métricas de
   velocidade (secções 7.8 e 7.9).
7. Instalação reproduzível no Nano com scripts, e um autoteste no dispositivo com resultado
   claro (passa/falha).

### Não-objetivos (por agora)
- Funcionalidades extra propostas e adiadas pelo utilizador: acessos temporários, abertura manual,
  estatísticas/exportação CSV de eventos, regras por país, notificações.
- Papel de Auditor (o utilizador rejeitou).
- Atuação física de uma cancela (relé/GPIO). A saída é 0/1 na dashboard. O código expõe a saída
  através de uma interface pequena para que um adaptador GPIO possa ser acrescentado depois.
- Várias câmaras; vários carros em simultâneo na mesma passagem.
- Retreino do detetor (exigiria anotar caixas). Só o OCR é afinado.
- Treinar no Nano.
- HTTPS (fica referido no relatório como passo para produção).
- O relatório do projeto (trabalho separado, depois).

### Anti-objetivos (falhanço mesmo que "funcione")
- Dar 1 para uma matrícula que não está permitida. Um falso "abrir" é pior do que um falso "fechar";
  na dúvida, o sistema dá 0.
- Precisar de alguém para reiniciar o sistema depois de um erro, de desligar a câmara ou de uma falha
  de energia.
- Encher o cartão e parar.
- Depender de internet durante o funcionamento ou da demonstração (sem CDNs, sem APIs externas).
- Uma dashboard em que o operador não percebe de relance se a cancela está a 0 ou a 1.

## 3. Restrições

### Hardware
- NVIDIA Jetson Nano Developer Kit 4 GB (memória partilhada CPU/GPU). Sem Wi-Fi de origem: só Ethernet
  (Wi-Fi exige placa M.2 ou dongle USB).
- Cartão microSD de 32 GB para tudo (sistema, modelos, base de dados, imagens).
- Webcam Sandberg USB Webcam Pro (133-95): UVC, USB 2.0, 1080p a 30 fps, autofoco, correção automática
  de luz, 80° de campo de visão. Em USB 2.0, resoluções altas a 30 fps exigem MJPEG.

### Software no Nano (fixo)
- JetPack 4.6.6 (L4T 32.7.6), a última versão para o Nano: imagem oficial do cartão (4.6.1) e depois
  atualização por apt. Ubuntu 18.04, Python 3.6.9, CUDA 10.2, cuDNN 8.2, TensorRT 8.2.1,
  OpenCV 4.1.1 do JetPack (com GStreamer, sem CUDA).
- O JetPack está instalado com ambiente gráfico. O sistema não depende dele: a dashboard abre-se no
  browser de outro dispositivo. Desligar o arranque gráfico (`sudo systemctl set-default
  multi-user.target`) é um passo opcional, documentado no `INSTALL.md` e feito pelo utilizador. Os
  scripts nunca removem pacotes do sistema nem mudam o modo de arranque sozinhos.
- Consequências para o código Python:
  - sintaxe compatível com Python 3.6: sem `dataclasses` da biblioteca padrão (usar o backport do
    PyPI ou classes simples), sem `from __future__ import annotations`, sem walrus, sem
    `asyncio.run`, sem f-strings com `=`;
  - bibliotecas fixas em versões que suportam 3.6: numpy ≤ 1.19.5, Flask 2.0.3, Werkzeug 2.0.3,
    Jinja2 3.0.3, waitress 2.0.0, pytest 7.0.x (lista final no plano, verificada com `pip download
    --python-version 3.6`);
  - o SQLite do Ubuntu 18.04 é o 3.22: proibido `ON CONFLICT ... DO UPDATE` (UPSERT, 3.24),
    `RETURNING` (3.35), funções de janela (3.25) e `DROP COLUMN` (3.35).
- As bibliotecas fast-alpr, fast-plate-ocr e open-image-models exigem Python ≥ 3.10, por isso não são
  usadas no Nano. Usam-se os ficheiros ONNX dos modelos diretamente, com pré e pós-processamento
  próprios, reproduzidos fielmente a partir do código-fonte dessas bibliotecas.

### Ambiente de construção: o próprio Nano
- O desenvolvimento é feito diretamente no Nano. Por isso o
  código, os testes, o TensorRT e a câmara são testados diretamente no dispositivo, com o Python 3.6 e
  o SQLite 3.22 reais.
- Já verificado no Nano (26/11/2026): `aarch64`; glibc 2.27; cartão de 29 GB com 13 GB usados e 16 GB
  livres; 3,9 GB de RAM; acesso à internet a funcionar; fuso EET (Lituânia); utilizador `hdrj`.
- **Primeiros passos no Nano** (antes de planear): confirmar e registar no plano a versão real do
  JetPack/L4T (`cat /etc/nv_tegra_release`, `dpkg -l | grep -E "nvidia-jetpack|tensorrt|libnvinfer"`),
  a versão do Python e do OpenCV do sistema (`python3 -c "import cv2, numpy, tensorrt;
  print(cv2.__version__, numpy.__version__, tensorrt.__version__)"`), se a webcam aparece e que
  formatos suporta (`v4l2-ctl -d /dev/video0 --list-formats-ext`; instalar `v4l-utils` se faltar), e o
  modo de energia (`sudo nvpmodel -q`). Se o JetPack for anterior a 4.6.1 (sem TensorRT 8.2),
  propor ao utilizador a atualização por apt antes de avançar.
- Memória: as ferramentas de desenvolvimento, os testes e o TensorRT partilham os 4 GB do Nano. Não correr a geração de
  motores TensorRT ao mesmo tempo que outros processos pesados; o JetPack já ativa swap em zram.
- O Python ≥ 3.10 não existe no Nano. Tudo o que precisar das bibliotecas originais (fast-plate-ocr,
  open-image-models), por exemplo gerar valores de referência para comparar o pré-processamento, faz-se
  num notebook Colab, e os resultados (ficheiros pequenos de referência) entram no repositório.
- Há uma camada de inferência com dois backends: TensorRT (caminho principal) e um backend em CPU
  (plano B, ver secção 7.2). Os testes unitários que não precisam de GPU correm com o backend em CPU.

## 4. Abordagens

**A. Tudo nativo no JetPack, inferência na GPU com TensorRT (escolhida pelo utilizador).**
Modelos ONNX convertidos em motores TensorRT no próprio Nano; dashboard Flask 2.0 + SQLite;
serviços systemd. Plano B embutido: o mesmo código troca para ONNX Runtime no CPU se a conversão
falhar. Vantagens: usa a GPU, menos memória e energia por leitura, assenta no software oficial e
suportado. Custos: bibliotecas antigas e pré/pós-processamento escrito por nós.

**B. Contentor Docker com Python moderno e as bibliotecas fast-alpr.** Menos código próprio, mas a GPU
não fica disponível no contentor com Python 3.10, por isso tudo corre no CPU ARM: provavelmente várias
vezes mais lento, mais energia por leitura, 1 a 2 GB extra no cartão, e a GPU do Nano fica parada.

**C. DeepStream com LPDNet/LPRNet da NVIDIA.** Pipeline mais rápido, mas o LPRNet pré-treinado só
existe para matrículas dos EUA e da China; ler matrículas lituanas exigiria treinar com dados que não
temos. Configuração pesada e mal adaptada à gestão de imagens em pastas que o enunciado pede.

## 5. Decisões tomadas com o utilizador
- País principal: Lituânia; outros países também têm de ser lidos e decididos pela base de dados.
- Distribuição: JetPack 4.6.x oficial (Ubuntu 18.04 L4T), já instalado no Nano; o arranque gráfico
  pode ser desligado pelo utilizador (secção 3).
- Construção: feita diretamente no próprio Nano.
- Modelos pré-treinados: detetor YOLOv9-tiny (open-image-models, MIT) e OCR `cct-s-v2-global`
  (fast-plate-ocr, MIT), que lê 66 regiões incluindo a Lituânia e devolve também o país.
- Hardware: Nano 4 GB, Sandberg USB Webcam Pro.
- Saída: basta 0/1 na dashboard.
- Papéis: Administrador e Operador (sem Auditor).
- Sem extras por agora.
- Abordagem A.

## 6. Arquitetura

Três processos independentes, cada um um serviço systemd, que comunicam apenas por pastas no disco e
pela base de dados SQLite. Isto segue literalmente o enunciado ("gravar no disco; a IA abre a imagem do
disco") e permite a divisão de trabalho "de baixo" (captura) e "de cima" (reconhecimento).

```
 Webcam USB ──► [anpr-capture] ──JPEG──► data/incoming/ ──► [anpr-recognizer] ──► SQLite (events, gate)
                 deteção de movimento                         detetor + OCR          │
                 pré-visualização ► /dev/shm/anpr/            votação por passagem   │
                                                              decisão 0/1            │
                                      data/failed/ ◄── falhas │                      ▼
                                      data/events/ ◄── recortes dos sucessos   [anpr-web] ◄── browser
                                      data/dataset/ ◄── revisão do operador     Flask + waitress
 [anpr-housekeeper] (timer systemd): quotas de disco, retenção, VACUUM
```

- `anpr-capture` não sabe nada de IA; `anpr-recognizer` não sabe nada de câmaras; `anpr-web` não faz
  inferência. Um processo pode morrer e reiniciar sem levar os outros.
- A página "Testar imagem" não carrega modelos no processo web: grava a foto numa pasta de trabalhos e
  o recognizer processa-a com prioridade (secção 7.6).
- As definições vivem na tabela `settings`; os serviços releem-nas periodicamente (alterações sem
  reiniciar, exceto mudanças de câmara, que reabrem o dispositivo).

### Estrutura de diretórios no Nano
- `/opt/anpr/` código e ambiente Python (venv com `--system-site-packages`, para ver o `tensorrt`,
  `cv2` e `numpy` do JetPack).
- `/var/lib/anpr/` dados: `anpr.db`, `incoming/`, `jobs/`, `failed/`, `events/AAAA/MM/DD/`,
  `dataset/images/`, `models/` (com versões e um link `current` por modelo).
- `/dev/shm/anpr/` estado volátil: `preview.jpg`, estado da cancela.
- Logs no journald, com limite de tamanho.

## 7. Componentes

### 7.1 Captura (`anpr-capture`)
- Abre a webcam por V4L2 em MJPEG, 1920×1080 a 30 fps por defeito (era 1280×720; mudou depois das gravações reais; configurável). Quem constrói escolhe
  entre pipeline GStreamer (com descodificação JPEG por hardware, se funcionar) e OpenCV V4L2, com
  recurso automático ao segundo.
- Fontes alternativas para testes e demonstração sem câmara: ficheiro de vídeo e pasta de imagens
  (mesma interface).
- Deteção de movimento barata em CPU: imagem reduzida a ~320×180 em tons de cinzento, diferença face a
  um fundo médio móvel, movimento se a fração de píxeis alterados passar um limiar (1% por defeito).
  O estado "movimento" mantém-se 2 s depois do último movimento.
- Com movimento: grava imagens candidatas a 5 fps (configurável). Sem movimento: amostragem lenta de
  0,5 fps (configurável, 0 desliga), para apanhar um carro parado.
- Gravação atómica: escreve `.tmp` e renomeia. Nome: `AAAAMMDD-HHMMSS-mmm_<seq>.jpg` (a hora de
  captura vem do nome).
- Contrapressão: se `incoming/` tiver mais de 50 ficheiros, deixa de gravar e conta as imagens
  descartadas (visível no estado do sistema).
- Pré-visualização para a dashboard: `/dev/shm/anpr/preview.jpg` a ~2 fps, sem tocar no cartão.
- Câmara desligada ou erro de leitura: tenta reabrir a cada 2 s; estado "câmara offline" na dashboard.
- Batimento (heartbeat) na base de dados e watchdog do systemd.

### 7.2 Reconhecimento: modelos e inferência
- **Detetor:** `yolo-v9-t-384-license-plates-end2end.onnx` por defeito (7,8 MB; P 0,942, mAP50 0,92
  segundo o autor). As versões 512 e 640 ficam disponíveis como alternativa configurável. O ficheiro
  original tem NMS embutido e opset 17, que o TensorRT 8.2 provavelmente não aceita; a ferramenta de
  preparação corta o grafo antes do NMS, baixa o opset (alvo ≤ 13) e o NMS passa a ser feito em numpy.
  A preparação verifica com ONNX Runtime que o modelo modificado + NMS em numpy dá as mesmas caixas
  que o original, em imagens de teste. Primeiro tenta-se gerar o motor diretamente a partir do ONNX
  original com `trtexec`; só se falhar se faz a preparação. Se as ferramentas `onnx` /
  `onnx-graphsurgeon` não instalarem no Python 3.6 do Nano, a preparação corre no Colab e o ONNX
  preparado entra no repositório (é pequeno).
- Download dos modelos (releases do GitHub dos autores):
  - `https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-384-license-plates-end2end.onnx`
    (também existem `-t-512-`, `-t-640-` e `-s-608-`);
  - `https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_v2_global.onnx`,
    `.../cct_s_v2_global_plate_config.yaml` (alfabeto, tamanho, lista das 66 regiões),
    `.../cct_s_v2_global.keras` e `.../cct_s_v2_global_model_config.yaml` (para afinação).
- **OCR:** `cct_s_v2_global.onnx` (5,3 MB). Entrada 64×128×3 (NHWC, RGB), saídas `plate` (10 posições ×
  37 símbolos: `0-9`, `A-Z`, `_` de enchimento) e `region` (66 regiões, incluindo "Lithuania" e
  "Unknown"). O pré-processamento (tipo de dados, normalização, redimensionamento sem manter proporção,
  interpolação linear) é reproduzido a partir do código-fonte do fast-plate-ocr e validado contra
  valores de referência gerados com a própria biblioteca no Colab, com as mesmas imagens.
- **Backends:** interface única `infer(batch) -> outputs` com implementações TensorRT (motores `.engine`
  gerados no Nano com `trtexec`, FP16; o `trtexec` está em `/usr/src/tensorrt/bin/`) e um backend em
  CPU. Escolha automática: TensorRT se o motor existir e carregar; senão o backend em CPU, com aviso na
  dashboard. O backend em CPU é o ONNX Runtime, se houver wheel para Python 3.6 aarch64 que aceite os
  modelos; senão o módulo DNN do OpenCV. Quem constrói confirma qual funciona e documenta.
- Os motores TensorRT dependem do dispositivo e da versão: são sempre gerados no Nano pelo script de
  instalação, nunca copiados.
- Recorte da matrícula: caixa do detetor com margem de ~8% (configurável), limitada à imagem.
- Até 3 matrículas por imagem são lidas; cada leitura é tratada em separado na votação.

### 7.3 Lógica de decisão (`anpr-recognizer`)
Processa `incoming/` por ordem do nome (ordem temporal) e `jobs/` com prioridade.

**Leitura de uma matrícula**
- Texto: posições sem `_`, em maiúsculas; comprimento válido de 2 a 10.
- Confiança da leitura = mínimo das probabilidades por carácter (estrito de propósito).
- País: região com maior probabilidade, convertida para código ISO de 2 letras para mostrar (LT, LV,
  PL, …). O país é informativo; não entra na correspondência com a base de dados.
- Correção de confusões só para a Lituânia: se o país previsto for Lituânia com probabilidade ≥ 0,5 e
  o texto tiver 6 caracteres, aplica-se o mapeamento por posição (posições 1–3 letras: 0→O, 1→I, 2→Z,
  5→S, 6→G, 8→B; posições 4–6 números: O/Q/D→0, I/L→1, Z→2, S→5, G→6, B→8). O resultado só é aceite
  se encaixar em `^[A-Z]{3}[0-9]{3}$`; senão fica o texto original. Para outros países: texto exato.
- Nunca há correspondência aproximada com a base de dados.

**Passagens e votação**
- Uma passagem é uma sequência de imagens com pelo menos uma matrícula detetada. Termina quando
  passam 1,5 s (hora de captura) sem deteções, ou ao fim de 15 s.
- Uma leitura é válida se a confiança for ≥ 0,60 (configurável; o valor final é afinado com fotos
  reais).
- Decisão quando o mesmo texto normalizado aparece em pelo menos K = 3 leituras válidas da passagem
  e representa pelo menos 60% das leituras válidas. A 5 fps, uma foto parada no telemóvel decide em
  menos de 1 s.
- Depois de decidir, a passagem fica "trancada" para esse texto; as imagens seguintes são apagadas.
  Se outro texto atingir consenso na mesma passagem (trocaram de foto sem pausa), há nova decisão.
- Arrefecimento: o mesmo texto não volta a gerar decisão durante 10 s (configurável).
- Imagens processadas fora do seu tempo (por exemplo, depois de um reinício, mais antigas do que o
  tempo limite da passagem) nunca geram decisão; servem apenas para arquivar falhas.

**Decisão e saída**
- Procura do texto em `plates`: `allowed` → 1 (motivo `allowed`); `blocked` → 0 (`blocked`); não existe
  → 0 (`unknown`).
- Estado da cancela: 1 durante `open_seconds` (5 s por defeito) depois de uma decisão 1; nas outras
  situações 0, incluindo qualquer erro do sistema (falha segura).
- O estado é exposto em `GET /api/gate` → `{"state": 0|1, "since": ..., "event_id": ...}` e mostrado em
  grande na dashboard. Há uma interface `GateOutput` (implementação atual: base de dados + /dev/shm)
  para um futuro adaptador GPIO.

### 7.4 Ciclo de vida das imagens
| Situação | O que acontece |
|---|---|
| Imagem sem matrícula e sem passagem ativa | apagada logo |
| Passagem com decisão (sucesso) | todas as imagens da passagem apagadas; guarda-se só o recorte da matrícula da melhor imagem (JPEG q80, poucos KB) em `events/AAAA/MM/DD/<id>.jpg` |
| Passagem terminada sem decisão (falha) | a melhor imagem (maior pontuação deteção × leitura) é renomeada `FAIL_<motivo>_<AAAAMMDD-HHMMSS>_<palpite>.jpg` e movida para `failed/`, com o recorte e um JSON ao lado (caixa, leituras, confianças); as restantes imagens da passagem são apagadas |
| Movimento contínuo ≥ 3 s sem qualquer deteção | opcional, desligado por defeito: guarda 1 imagem `FAIL_noplate_…` no máximo por minuto, para encontrar falhas do detetor |
| Revisão pelo operador | "Guardar": o recorte vai para `dataset/images/` com texto e país corrigidos; a imagem de `failed/` é apagada. "Descartar": tudo apagado |

Motivos de falha: `low_confidence`, `no_consensus`, `invalid_text`, `noplate`.

### 7.5 Base de dados (SQLite, modo WAL, `busy_timeout` 5 s)
- `users` (id, username único, password_hash, role ∈ {admin, operator}, active, must_change_password,
  created_at, last_login_at)
- `plates` (id, plate_text único e normalizado, country opcional, owner_name, notes,
  status ∈ {allowed, blocked}, created_at, updated_at, created_by)
- `events` (id, ts, source ∈ {camera, test}, plate_text, country, country_prob, ocr_conf, votes,
  decision 0/1, reason, plate_id, thumb_path, latency_ms, detector_model, ocr_model)
- `failures` (id, ts, reason, image_path, crop_path, meta_json, best_guess, guess_country,
  status ∈ {pending, labeled, discarded}, reviewed_by, reviewed_at)
- `dataset_items` (id, crop_path, plate_text, country, failure_id, created_at, created_by)
- `settings` (key, value_json, updated_at, updated_by), com versão global para recarregamento
- `gate_state` (linha única: state, since, event_id)
- `heartbeats` (service, ts, info_json)
- `metrics` (minuto, imagens, deteções, média e p95 dos tempos de deteção/OCR/total, decisões, falhas,
  imagens descartadas)
- `audit_log` (id, ts, user_id, action, details_json)
- `test_jobs` (id, ts, user_id, image_path, status, result_json)
- Migrações simples por número de versão (`PRAGMA user_version`).
- Um único escritor por tabela sempre que possível (recognizer: events, failures, gate_state,
  metrics; web: users, plates, settings, dataset_items, audit_log).

### 7.6 Dashboard (`anpr-web`)
- Flask 2.0.3 com templates Jinja2, servido por waitress em `0.0.0.0:8080`, só HTTP.
- Acesso na aula: um PC ligado ao micro-USB do Nano (com o Nano alimentado pela ficha redonda e o
  jumper J48) abre `http://192.168.55.1:8080`, sem precisar de rede nem Wi-Fi. Por Ethernet, usa-se o
  IP do Nano. O `INSTALL.md` explica as duas formas.
- HTML/CSS/JS próprios, sem passos de build e sem recursos externos (funciona sem internet). Fonte do
  sistema. Atualizações ao vivo por polling a cada 1 s (mais robusto do que SSE com waitress).
- Funciona em ecrãs de PC e de telemóvel (layout responsivo).

**Papéis e permissões**
| Página / ação | Administrador | Operador |
|---|---|---|
| Ao vivo | ✓ | ✓ |
| Eventos (histórico com filtros) | ✓ | ✓ |
| Matrículas: ver, adicionar, editar, apagar | ✓ | ✓ |
| Revisão de falhas | ✓ | ✓ |
| Testar imagem | ✓ | ✓ |
| Estado do sistema (ver) | ✓ | ✓ |
| Definições | ✓ | — |
| Utilizadores | ✓ | — |
| Exportar dataset, ver modelos instalados | ✓ | — |
| Registo de auditoria | ✓ | — |
| Mudar modo de energia | ✓ | — |

**Páginas**
1. *Iniciar sessão.* Mudança de palavra-passe obrigatória quando `must_change_password`.
2. *Ao vivo.* Bloco dominante com o estado da cancela: **1** (verde, "permitido") ou **0** (cinzento
   quando em repouso, vermelho durante alguns segundos após uma recusa), com a matrícula, o país, o
   recorte, a confiança e o motivo. Pré-visualização da câmara. Últimos 10 eventos. Indicadores de
   saúde (câmara, reconhecimento, disco, temperatura).
3. *Eventos.* Tabela paginada com filtros (datas, matrícula, decisão, origem) e miniaturas.
4. *Matrículas.* Pesquisa, filtro por estado, adicionar/editar com validação (normalização automática,
   aviso se o texto não encaixar no formato do país escolhido), apagar com confirmação.
5. *Revisão.* Fila de falhas pendentes, com contador no menu. Para cada uma: imagem, recorte, palpite
   do OCR já preenchido para corrigir, país, botões Guardar/Descartar, atalhos de teclado (Enter
   guarda, D descarta, setas navegam).
6. *Testar imagem.* Carregar uma foto; mostra a caixa detetada, o texto, o país, as confianças e a
   decisão que seria tomada. Não altera o estado da cancela; fica registado como evento `test`.
7. *Estado do sistema.* CPU, GPU, RAM, temperaturas, potência (sensor INA3221 do Nano, se existir),
   modo de energia, ocupação de disco por pasta face às quotas, estado dos serviços, backend de
   inferência ativo, versões dos modelos, tempos médios e p95 da última hora, imagens descartadas.
8. *Definições* (admin). Limiares (deteção, leitura, K, percentagem de consenso), tempos (passagem,
   arrefecimento, `open_seconds`), câmara (dispositivo, resolução, fps), movimento (sensibilidade,
   taxas), quotas e retenção, opção `noplate`. Cada campo com explicação curta e valor por defeito.
9. *Utilizadores* (admin). Criar, desativar, mudar papel, repor palavra-passe. Não é possível
   desativar o último administrador.
10. *Dataset e modelos* (admin). Contagem de itens por país, exportação em ZIP no formato de treino,
    modelos instalados e ativos.

**Princípios de usabilidade aplicados** (heurísticas de Nielsen)
- Visibilidade do estado: a cancela, a câmara e o reconhecimento estão sempre visíveis.
- Linguagem do utilizador: "Permitida/Bloqueada", "Cancela aberta/fechada", nada de jargão técnico
  fora da página de estado.
- Controlo e liberdade: confirmação antes de apagar; cancelar em todos os formulários.
- Consistência: mesmo layout, cores com significado fixo (verde = 1, vermelho = recusa), ícones com
  texto.
- Prevenção de erros: validação e normalização das matrículas ao escrever; impossível desativar o
  último administrador.
- Reconhecer em vez de lembrar: palpite do OCR pré-preenchido; países em lista.
- Eficiência: atalhos de teclado na revisão; pesquisa instantânea.
- Desenho minimalista: um assunto principal por página.
- Mensagens de erro claras, com o que fazer a seguir.
- Ajuda contextual: explicação curta junto a cada definição.
- Acessibilidade: contraste AA, estados nunca indicados só por cor, navegação por teclado.

**Segurança**
- Palavras-passe com hash PBKDF2 (werkzeug); sessão por cookie assinado (HttpOnly, SameSite=Lax);
  token CSRF em todos os formulários e pedidos de escrita; limitação de tentativas de login.
- O primeiro administrador é criado pelo script de instalação (pede a palavra-passe).
- Todas as ações que alteram dados ficam no `audit_log`.
- Mudar o modo de energia usa uma regra sudoers limitada a `nvpmodel -m 0|1`.

### 7.7 Retreino e instalação de modelos
- **Dataset:** os itens guardados na revisão. A exportação gera um ZIP com `images/` e `labels.csv` com
  as colunas `image_path, plate_text, plate_region`, que é o formato do fast-plate-ocr.
- **Treino na cloud:** notebook Colab (GPU) incluído no repositório: instala `fast-plate-ocr[train]`,
  carrega o ZIP, afina o `cct-s-v2-global` a partir dos pesos Keras publicados pelo autor
  (`cct_s_v2_global.keras` e configuração do modelo, disponíveis nas releases do projeto), com
  separação treino/validação e comparação de precisão antes/depois, e exporta ONNX + configuração.
  Para não esquecer o que o modelo já sabe, o notebook documenta a opção de misturar dados públicos.
- **Instalação do novo modelo:** ferramenta de linha de comandos no Nano: valida o ONNX, mede a
  precisão no dataset local, gera o motor TensorRT, muda o link `current` e reinicia o recognizer.
  Mantém a versão anterior para reverter com um comando.
- O notebook é verificado com uma corrida curta no Colab (poucas épocas, poucos dados), só para provar
  que funciona de ponta a ponta. O Nano não treina.

### 7.8 Espaço em disco
- Orçamento de imagens configurável, 8 GB por defeito, gerido pelo `anpr-housekeeper` (timer de 10
  em 10 min):
  - `events/` (recortes): retenção de 90 dias, depois apagados os mais antigos;
  - `failed/`: quota de 3 GB; acima disso apagam-se as falhas pendentes mais antigas;
  - `dataset/`: nunca apagado automaticamente (é trabalho humano); aviso na dashboard acima de 2 GB;
  - `incoming/` e `jobs/`: ficheiros órfãos com mais de 10 min são removidos.
- Proteção global: com menos de 2 GB livres no cartão, a captura deixa de gravar e a dashboard mostra
  um alerta crítico.
- journald limitado a 200 MB; `VACUUM` semanal da base de dados.
- Os registos de eventos na base de dados (sem imagens) ficam guardados; ocupam pouco.

### 7.9 Energia e desempenho
- Sem arranque gráfico (passo opcional do utilizador, secção 3): menos RAM e menos consumo. O
  autoteste mede o consumo nos dois casos, se o utilizador o desligar.
- O trabalho pesado só acontece com movimento; em repouso, deteção a 0,5 fps.
- Modo de energia do Nano configurável pelo administrador: MAXN (10 W, modo 0) ou 5 W (modo 1).
  O valor por defeito escolhe-se depois de medir os dois no autoteste (latência e potência).
- Potência medida no sensor INA3221 do Nano e mostrada na página de estado; o autoteste regista
  potência em repouso e a processar, para o relatório.
- Métricas por imagem (deteção, OCR, total, latência captura→decisão) agregadas por minuto.
- Objetivo de desempenho: decisão em menos de 1,5 s desde que a foto fica parada diante da câmara.

### 7.10 Estabilidade e recuperação
- Serviços systemd com `Restart=always` e watchdog (os serviços enviam sinal de vida ao systemd
  através do socket de notificação, sem dependências extra); arranque automático no boot.
- Qualquer erro deixa a cancela a 0.
- Escritas atómicas de ficheiros; SQLite em WAL; no arranque, o recognizer trata ficheiros pendentes
  pelas regras de imagens antigas (secção 7.3).
- Alertas de temperatura (aviso a 75 °C, crítico a 85 °C) na dashboard; a caixa junto à cancela
  precisa de dissipador/ventoinha.
- Os logs estruturados vão para o journald.

## 8. Instalação no Jetson
- Guia passo a passo em português (`docs/INSTALL.md`): gravar a imagem oficial, primeiro arranque,
  atualizar para 4.6.6, desligar o arranque gráfico (opcional), acesso por micro-USB e por Ethernet,
  instalação do sistema, autoteste, criação de utilizadores, como recolher imagens de teste.
- `deploy/setup_jetson.sh` idempotente: pacotes apt, venv com `--system-site-packages`, dependências
  pip fixas para 3.6, utilizador de serviço `anpr`, pastas, units systemd, regra sudoers, limites do
  journald, criação do primeiro administrador, geração dos motores TensorRT.
- `tools/jetson_selftest.sh`: versões, câmara, motores TensorRT vs ONNX Runtime nas mesmas imagens
  (diferença de resultados), latência e potência por modo de energia, teste de ponta a ponta com
  imagens de exemplo, resultado final passa/falha com explicação.

## 9. Verificação
- Testes unitários (pytest) para: normalização e correção lituana, votação e passagens, decisão,
  ciclo de vida das imagens, quotas, permissões por papel, rotas Flask, CSRF, migrações.
- Teste de integração: fonte de pasta de imagens → captura → recognizer → eventos, estado da cancela
  e ficheiros nas pastas certas. Corre com o backend em CPU e, no Nano, também com TensorRT.
- Todos os testes correm no Python 3.6 e no SQLite 3.22 reais do Nano. Um teste procura no código as
  construções SQL proibidas (secção 3), para o caso de alguém correr os testes noutro sistema.
- Dados de teste, por esta ordem de importância:
  1. **Imagens reais da webcam:** uma ferramenta `tools/record_samples.py` grava imagens da Sandberg
     para uma pasta, com o nome da matrícula esperada. O utilizador mostra fotos no telemóvel à câmara
     (grandes planos e carros inteiros, a várias distâncias) e o construtor usa essas pastas para medir
     a precisão e afinar os limiares. Pedir ao utilizador estas gravações logo que a captura funcione.
  2. **Sintéticas:** matrículas lituanas geradas (formato real, fundo e moldura UE), com versões
     "fotografadas de um ecrã" (perspetiva, desfoque, reflexo, moiré). Provam a mecânica, não a
     precisão.
- Equivalência TensorRT vs CPU nas mesmas imagens; equivalência do pré-processamento com os valores de
  referência da biblioteca original (secção 3).
- Medir nas imagens reais a largura das matrículas em píxeis. Se ficarem abaixo de ~60 px a 1280×720,
  testar 1920×1080 e o detetor de 512/640 e escolher pelo compromisso precisão/latência medido.
- A interface é verificada visualmente num browser de PC e de telemóvel.

## 10. Entregáveis
- Repositório com: pacote `anpr/` (captura, recognizer, inferência, lógica, armazenamento, web),
  `deploy/`, `tools/` (preparação de modelos, motores, autoteste, instalação de modelos), `models/`
  (ONNX preparados e configurações), `training/` (notebook Colab), `tests/`, `docs/`.
- Código e comentários em inglês; documentação para a equipa em português.

## 11. Ordem de construção
A data da avaliação não é conhecida, por isso constrói-se primeiro o caminho mínimo da demonstração e
só depois o resto. Cada etapa termina com testes a passar no Nano e um commit.
1. Verificação do ambiente (secção 3) e download dos modelos.
2. Inferência: motores TensorRT a partir dos ONNX (ou preparação, se falhar), backend em CPU, e um
   script que lê uma imagem e imprime caixas, texto, país e confianças. **Primeiro ponto de controlo
   com o utilizador:** mostrar resultados numa foto real.
3. Captura com deteção de movimento e gravação em `incoming/`; `tools/record_samples.py`. Pedir ao
   utilizador as gravações de teste.
4. Recognizer: passagens, votação, decisão, ciclo de vida das imagens, base de dados.
5. Dashboard mínima: login, Ao vivo (0/1), Matrículas. Serviços systemd. **Isto já é uma demonstração
   completa.**
6. Revisão de falhas, Testar imagem, Eventos, Estado do sistema.
7. Definições, Utilizadores, Auditoria, housekeeper e quotas, modo de energia.
8. Dataset, notebook de afinação no Colab, ferramenta de instalação de modelos.
9. `setup_jetson.sh` limpo e idempotente, `jetson_selftest.sh`, `INSTALL.md`.

## 12. Deixado a quem constrói
- Pipeline exato de captura (GStreamer vs V4L2) e descodificação JPEG.
- Backend em CPU para o plano B: ONNX Runtime (se houver wheel para Python 3.6 aarch64, por exemplo do
  Jetson Zoo da NVIDIA) ou o módulo DNN do OpenCV; escolher o que funcionar e documentar.
- Estrutura interna do pacote, nomes de módulos e rotas.
- Detalhes visuais da interface, dentro dos princípios acima.
- Valores finais dos limiares, depois de testar com as gravações reais.

## 13. Decisões tomadas por defeito (o utilizador pode alterar)
- Três processos separados que comunicam por disco + SQLite (segue o enunciado e a divisão da equipa).
- Ao vivo por polling de 1 s.
- Correspondência só pelo texto, sem usar o país; nunca correspondência aproximada.
- `open_seconds` = 5 s; K = 3; confiança mínima 0,60; consenso 60%; passagem 1,5 s / 15 s.
- Recortes dos sucessos guardados 90 dias (o enunciado pede apagar a imagem; o recorte pequeno serve
  de prova na dashboard).
- `noplate` desligado por defeito.
- Registo de auditoria incluído (pequeno, e dá sentido aos papéis).
- Orçamento de imagens 8 GB.
- Dashboard vista num PC da aula ligado por micro-USB ou Ethernet; sem browser em ecrã inteiro no Nano.
- Interface da dashboard em inglês (o enunciado e o professor usam inglês), com todos os textos num
  único ficheiro para ser fácil traduzir para português.
- Data da avaliação desconhecida: daí a ordem de construção da secção 11.

## 14. Riscos
- TensorRT 8.2 não aceitar um dos modelos mesmo depois de preparado → plano B no CPU (mais lento, mas
  funciona); risco medido no autoteste.
- Precisão do OCR pré-treinado em fotos de ecrã de matrículas lituanas abaixo do esperado → afinar com
  as falhas reais; ajustar limiares; testar cedo com fotos reais.
- Disponibilidade de wheels para Python 3.6 no Nano (ONNX Runtime) → plano B com OpenCV DNN.
- Calor dentro da caixa → monitorização e alertas.
- Memória durante o desenvolvimento (ferramentas de desenvolvimento + testes + TensorRT nos mesmos 4 GB) → não correr
  tarefas pesadas em paralelo; fechar as ferramentas de desenvolvimento durante a demonstração.
