# Plano de implementação

Derivado de `docs/DESIGN.md` (secção 11). Cada etapa termina com testes a passar no Nano e um commit.
Estado atualizado a cada etapa.

| # | Etapa | Estado |
|---|---|---|
| 1 | Ambiente verificado, modelos descarregados, JetPack 4.6.6 | feito |
| 2 | Inferência: TensorRT + CPU, `tools/read_image.py` | feito; ponto de controlo OK (KOO990 LT, conf 1,00, foto de telemóvel) |
| 3 | Captura + movimento + `incoming/`; `tools/record_samples.py`; pedir gravações | feito (gravações: sessões 1 e 1_1080) |
| 4 | Recognizer: passagens, votação, decisão, ciclo de vida das imagens, SQLite | feito |
| 5 | Dashboard mínima (login, Ao vivo, Matrículas) + systemd → demonstração completa | feito (instalado e testado com matrículas reais) |
| 6 | Revisão, Testar imagem, Eventos, Estado do sistema | feito (instalado) |
| 7 | Definições, Utilizadores, Auditoria, housekeeper, modo de energia | feito (instalado) |
| 8 | Dataset, notebook Colab, instalação de modelos | instalado; falta correr o notebook uma vez no Colab |
| 9 | `setup_jetson.sh`, `jetson_selftest.sh`, `INSTALL.md` | código feito; falta instalar e correr o autoteste no Nano |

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

### Gravações reais (sessão 1, 2026-11-26) e decisões
Ferramentas: `tools/record_samples.py` (grava blocos por matrícula), `tools/eval_samples.py` (avalia).
As gravações ficam em `samples/` (fora do git: podem mostrar pessoas).

| Bloco | Situação | Largura | 384, margem 0 | 512, margem 8% |
|---|---|---|---|---|
| KOO990 LT | perto | ~600 px | todas as visíveis certas | idem |
| FM5463 LV | muito perto | 740–880 px | 32 certas, 11 `EM5463` | 37 certas, 8 `EM5463` |
| GMZ396 LT | longe | ~175 px | 2/45 (detetor falha) | 30/45 certas, 0 erradas |
| MPO495 LT | longe | 110–145 px | — | 40/45; erros com conf ≤ 0,72 |
| AYN291 LT | médio | ~135 px | — | 44/44 |
| MES424 LT | carro inteiro, 720p, foco manual 7 | 50–75 px | — | 0/45: ilegível (sobre-exposto, desfocado), conf ≤ 0,21 |
| MES424 LT | carro inteiro, 1080p, auto foco/exposição, sem compensação de contraluz | 143–158 px | — | 45/45, conf 1,00 |

Decisões:
- Detetor por defeito: **512** (o de 384 perde matrículas pequenas; o de 640 foi pior que o de 512).
  Motor TensorRT: ~41 ms (384: ~27 ms).
- Margem do recorte: **8%** (reduz a troca F→E quando a moldura encosta às letras).
- Limiar do detetor mantém-se 0,4 (0,25 só acrescenta leituras vazias).
- Câmara: a captura (etapa 3) tem de definir os controlos V4L2 no arranque — `focus_auto=1`,
  `exposure_auto=3`, `white_balance_temperature_auto=1`, `backlight_compensation=0` — porque a webcam
  guarda o último estado (encontrada com foco e exposição manuais). Avaliar 1920×1080 como resolução por
  defeito (custo de descodificação MJPEG a medir na etapa 3).
- Erro conhecido: F→E com confiança alta em matrículas muito próximas; a votação protege; candidato ao
  retreino.

Sessão `sessao1_1080` (1920×1080, controlos automáticos, detetor 512, margem 8%):

| Bloco | Situação | Largura | Resultado |
|---|---|---|---|
| MES424 LT | carro inteiro, distância | 143–158 px | 45/45, conf 1,00 |
| GGR144 LT | traseira, parado, inclinado | 257–413 px | 45/45, conf 1,00 |
| sem matrícula | fotos sem matrícula | — | 42/44 sem deteção; 2 frames com uma matrícula real meio tapada por dedos ao trocar de foto (`15C` 0,34; `H597` 0,74) |

Leituras parciais de matrículas tapadas existem e podem passar o limiar de confiança; são isoladas
(1–2 frames), por isso a votação (K=3, 60%) não decide, e um texto parcial só abriria se existisse
exatamente assim na base de dados.

### Etapa 3
- `python -m anpr.capture [--source camera|video:F|folder:D@fps]`; unit em `deploy/systemd/anpr-capture.service`.
- A câmara entrega os JPEG do próprio MJPEG (`CAP_PROP_CONVERT_RGB=0`); são gravados sem descodificar
  nem recodificar. Só a análise de movimento descodifica (10 fps, cinzento, 320×180).
- Medido no Nano a 1920×1080@30: 30 fps de entrada, ~26% de um núcleo, 73 MB RSS.
- Controlos V4L2 aplicados sempre que a câmara abre (`camera.controls`).
- Estado/heartbeat: `/dev/shm/anpr/capture.json` (a base de dados entra na etapa 4).
- O fundo por média móvel prolonga o "movimento" ~1–2 s depois de a cena parar (o fundo esquece o
  objeto), além dos 2 s de `motion.hold_s`; aceitável (só grava mais umas imagens).

### Etapa 4
- `python -m anpr.recognizer`; unit em `deploy/systemd/anpr-recognizer.service`.
- `anpr/logic/passage.py`: máquina de estados pura (passagens, votação, arrefecimento, falhas) que devolve
  ações (`Delete`, `Decide`, `Fail`); o serviço só as executa. Testada sem I/O (`tests/test_logic.py`).
- Base de dados: esquema completo da secção 7.5 (+ `settings_version`), migrações por `PRAGMA user_version`,
  WAL, `busy_timeout` 5 s. Um teste procura no código SQL que o SQLite 3.22 não suporta.
- Decisões tomadas na implementação (alteram/precisam o design):
  - **Segunda decisão na mesma passagem** (troca de foto sem pausa) exige também ≥ 60% das leituras válidas
    dos últimos 2 s, contando com o texto já decidido. Sem isto, as leituras erradas ocasionais do texto já
    decidido (F→E na FM5463, ~16%) chegavam a K=3 e geravam uma segunda decisão. Troca de foto decide ~1,2 s
    depois.
  - **Recusa fecha a cancela**: uma decisão 0 (desconhecida/bloqueada) põe o sinal a 0 mesmo que estivesse a
    1 por uma decisão anterior (na dúvida, 0).
  - A cancela guarda `until`; quem lê considera 0 depois desse instante, mesmo que o recognizer tenha morrido.
  - O recognizer move cada imagem de `incoming/` para `work/` antes de a processar (processada uma só vez; a
    melhor imagem da passagem espera aí por uma possível falha). `work/` é limpo no arranque.
  - Uma passagem só fecha "por tempo" quando não há imagens à espera: com atraso no processamento, as
    lacunas são avaliadas pelas horas de captura (senão o atraso partia as passagens).
  - Latência registada no evento = decisão − hora de captura do início da passagem.
  - A correção lituana **não** corrige `MPD495` (D é letra, válida nas posições 1–3); a votação é que protege.
- Captura: definições da tabela `settings` (recarregadas a cada 5 s) e heartbeat na tabela `heartbeats`.
- Limitação conhecida: em repouso a captura grava 0,5 fps (uma imagem a cada 2 s), mais do que a lacuna de
  1,5 s da passagem; um carro parado sem movimento nunca junta 3 leituras na mesma passagem. Não afeta a
  demonstração (mostrar o telemóvel gera movimento → 5 fps). A rever se for preciso apanhar carros parados.

## Etapa 5: notas

- Dashboard em Flask 2.0.3 + waitress 2.0.0 (versões fixas em `requirements.txt`; últimas com Python 3.6).
  Páginas: login, mudar palavra-passe, Ao vivo, Matrículas (lista com pesquisa e filtro, adicionar,
  editar, apagar com confirmação). Todos os textos estão em `anpr/web/strings.py`.
- Segurança:
  - palavras-passe com PBKDF2 do werkzeug (cerca de 0,25 s por login no Nano);
  - cookie de sessão assinado, HttpOnly e SameSite=Lax; token CSRF em todos os POST;
  - bloqueio de 60 s depois de 5 logins falhados;
  - redirecionamento depois do login só para caminhos locais;
  - todas as alterações ficam no `audit_log`.
- `/media/` serve apenas a pasta `events/`. Um teste encontrou uma falha: `events/../anpr.db` servia a
  base de dados. Foi corrigida e o teste ficou.
- "Ao vivo": polling de `/api/live` a cada 1 s. O 0/1 aparece em grande, com cor, palavra e o desenho
  da cancela, e nunca só com cor.
  - Uma recusa aparece a vermelho durante 5 s.
  - Se o recognizer não dá sinal de vida há 20 s, o estado da cancela mostra-se como desconhecido
    (fica a 0).
  - Indicadores de câmara, reconhecimento, disco e temperatura (aviso a 75 °C, crítico a 85 °C).
  - Uma matrícula que não está na lista tem o botão "Add to list", que abre o formulário já preenchido.
- O serviço web só avisa o watchdog do systemd depois de um pedido bem-sucedido ao próprio
  `/healthz`. Assim, um servidor bloqueado é reiniciado.
- `deploy/setup_jetson.sh` é idempotente e instala tudo: código em `/opt/anpr`, dados em
  `/var/lib/anpr`, modelos com versão e link `current`, journald limitado, três units, primeiro
  administrador. Guia em `docs/INSTALL.md`.
- Ficam para a etapa 6: as páginas Eventos, Falhas, Testar imagem, Definições, Utilizadores e Sistema.
  Os papéis já existem na base de dados; para já, operador e administrador veem as mesmas páginas,
  como prevê a tabela do design.

## Etapa 6: notas

- **Eventos:** filtros por datas, matrícula (normalizada), resultado (1/0) e origem (câmara/teste),
  paginação, miniaturas. Uma matrícula que não está na lista tem a ligação "Add to list".
- **Revisão:** fila das falhas pendentes, com contador no menu.
  - Mostra a imagem, o recorte, o motivo em linguagem simples e o que o sistema leu. O texto e o país
    vêm preenchidos com o palpite.
  - "Save to training data" copia o recorte para `dataset/images/<id>_<TEXTO>.jpg`, cria o registo em
    `dataset_items` e apaga a imagem, o recorte e o JSON de `failed/`. "Discard" apaga tudo.
  - Atalhos: Enter guarda. Esc sai da caixa de texto; depois D descarta e ← → navegam.
  - As falhas sem recorte (`noplate`) só podem ser descartadas.
- **Testar imagem:** a dashboard nunca corre os modelos.
  - Grava a foto em `jobs/` e cria uma linha em `test_jobs`. O recognizer trata estes pedidos antes
    das imagens da câmara, com uma só leitura e sem votação.
  - Fica registado um evento `test`, sem mexer na cancela. A página Ao vivo só mostra eventos da câmara.
  - A página mostra a caixa detetada sobre a foto, a decisão que seria tomada e todas as leituras.
  - Se o recognizer não responder em 15 s, a página diz isso.
  - As fotos de teste são apagadas ao fim de 1 hora.
- **Estado do sistema:**
  - serviços (sinal de vida) e indicadores de saúde;
  - CPU por núcleo, GPU, RAM, swap, temperaturas, modo de energia (`nvpmodel -q`) e potência por
    linha de alimentação (INA3221);
  - tamanho de cada pasta face às quotas do design;
  - backend, modelos e tempos médios e p95 da última hora;
  - atualiza-se a cada 10 s sem recarregar a página.

  O sensor de potência só é legível por root. Primeiro tentei uma regra em `/etc/tmpfiles.d`, mas não
  teve efeito, provavelmente porque o caminho em `/sys` passa por ligações simbólicas (não confirmado).
  Ficou um `ExecStartPre=+chmod 0444 …` na unit `anpr-web`: o `+` corre só esse passo como root e a
  permissão é reposta a cada arranque, porque o `/sys` é recriado sempre que o Nano liga.
- O teste de ponta a ponta com os modelos reais passou a esperar pelo primeiro sinal de vida do
  recognizer antes de escrever as imagens. Com o serviço instalado a partilhar a GPU, os modelos
  demoravam mais de 15 s a carregar e as imagens já eram "velhas", por isso não decidiam (comportamento
  correto, teste frágil). O teste também cobre agora um pedido de "Testar imagem" com os modelos reais.
- O teste de integração com dois processos falhava na bateria completa com `ENOMEM` ao lançar a
  captura. O pytest, depois de carregar os modelos reais noutros testes, tem muita memória virtual, e
  com os serviços instalados a correr o Linux recusava duplicá-lo. Passou a lançar os dois processos
  logo no início, com a captura à espera de um ficheiro-sinal. Isto não afeta o sistema real, onde cada
  serviço é lançado pelo systemd.
- **Pequena imprecisão conhecida:** uma passagem cujas imagens já são "velhas" quando chegam ao
  recognizer fica registada como `no_consensus`, mesmo com todas as leituras iguais. Não decidir está
  certo; o nome do motivo é que engana. Fica para rever na etapa 7.

## Etapa 7: notas

- **Definições (admin):** todas as definições agrupadas (cancela, reconhecimento, câmara, movimento,
  gravação de imagens, armazenamento).
  - Cada campo tem um nome simples, uma explicação, o valor por defeito e os limites permitidos.
  - Cada definição passou a ter limites (`RANGES` em `anpr/common/settings.py`). Os números aceitam
    vírgula decimal.
  - Se algum valor for inválido, nada é guardado e o erro aparece junto ao campo.
  - Um valor igual ao de origem remove a alteração. "Use default" repõe uma definição.
  - Os serviços aplicam as alterações em menos de 5 s, sem reiniciar; uma alteração à câmara faz a
    captura reabri-la. Tudo fica na auditoria, com os valores antes e depois.
- **Utilizadores (admin):**
  - criar (com palavra-passe temporária e mudança obrigatória no primeiro login), mudar o papel,
    desativar/ativar e definir uma palavra-passe temporária nova;
  - não é possível ficar sem nenhum administrador ativo, nem desativar a própria conta;
  - uma conta desativada perde logo a sessão.
- **Auditoria (admin):** lista paginada com filtros por ação e por utilizador. As ações do sistema
  (housekeeper) aparecem como "system".
- **Modo de energia (admin)**, na página System: chama `sudo -n /usr/sbin/nvpmodel -m 0|1`. A regra
  em `/etc/sudoers.d/anpr` só permite esses dois comandos e é validada com `visudo` antes de ser
  instalada.
- **`anpr-housekeeper`** corre a cada 10 min (timer do systemd), com prioridade baixa de CPU e disco:
  - imagens órfãs em `incoming/` (ao fim de 10 min) e em `jobs/` (ao fim de 1 h), e `.tmp`
    abandonados;
  - fotos das decisões com mais de 90 dias (os eventos ficam na base de dados);
  - quota de `failed/` (3 GB): remove as falhas pendentes mais antigas;
  - orçamento total de imagens (8 GB): remove primeiro as fotos de eventos mais antigas e depois as
    falhas; `dataset/` conta para o total mas nunca é apagado;
  - apaga métricas com mais de 30 dias e testes de imagem com mais de 7 dias; `VACUUM` semanal;
  - regista um sinal de vida e uma entrada na auditoria quando remove alguma coisa.

  Todos os limites estão nas Definições. A dashboard avisa quando o dataset passa os 2 GB.
- **Novo motivo de falha `too_late`:** as leituras concordavam, mas as imagens chegaram tarde demais
  para decidir. Corrige a imprecisão anotada na etapa 6. Dois testes antigos confirmavam o motivo
  errado e foram atualizados.
- O teste `test_service_survives_missing_camera` passou a correr 1,5 s em vez de 0,6 s. Com o Nano
  carregado só conseguia 2 das 3 tentativas esperadas.

## Etapa 8: notas

- **Página Dataset (admin):** mostra quantas matrículas corrigidas há por país e o espaço que ocupam,
  e tem um botão para descarregar um ZIP com `images/` e `labels.csv`. O CSV tem as colunas
  `image_path, plate_text, plate_region`, que é o formato do `fast-plate-ocr`. A região usa os nomes
  do modelo (por exemplo `Lithuania`) ou `Unknown` quando não há país. Os 66 nomes da configuração do
  modelo coincidem com `anpr/inference/regions.py`. O ZIP é feito num ficheiro temporário que é
  apagado logo que é aberto, por isso nada fica no cartão. A página lista também as versões de
  modelos instaladas.
- **Notebook `notebooks/finetune_ocr_colab.ipynb`** (Colab com GPU, `fast-plate-ocr[train]==1.1.0`):
  1. carrega o ZIP e divide treino e validação por matrícula, para a mesma matrícula nunca estar nos
     dois;
  2. verifica os dados com `validate-dataset`;
  3. mede o modelo publicado na nossa validação (`valid`);
  4. afina-o a partir dos pesos `cct_s_v2_global.keras` publicados (`train --weights-path`);
  5. volta a medir;
  6. exporta para ONNX (formato por defeito: uint8, canais no fim) e confirma a precisão do ONNX
     exportado, descodificado como no Nano;
  7. junta tudo num `anpr-model.zip` com um `results.json` (precisão antes e depois).

  `EXTRA_TRAIN_CSV` permite misturar um dataset público, só no treino, para o modelo não esquecer
  outros países. `QUICK_TEST = True` faz uma volta curta para provar o caminho completo. **Não pude
  correr o notebook** (não há Colab neste ambiente). As funções auxiliares foram testadas aqui. Os
  comandos e opções seguem a documentação do fast-plate-ocr 1.1.0, e o notebook lê o `train --help`
  para a opção de learning rate, cujo nome não está documentado.
- **`python -m anpr.models`** (`list`, `evaluate`, `install`, `activate`, `rollback`). O `install`:
  1. confirma que o pacote tem exatamente um ONNX e uma configuração de matrícula igual à instalada;
  2. valida o ONNX: entrada N×64×128×3, saídas `plate` 10×37 e `region` 66, só operadores do modelo
     original, sem `Reshape allowzero`;
  3. prepara-o como na etapa 2: entrada uint8 → float e opset → 13. O resultado é igual, byte a
     byte, ao modelo preparado à mão;
  4. mede a precisão do modelo atual e do novo nas matrículas do Nano e recusa um modelo mais de 2
     pontos pior (salvo com `--force`);
  5. pede confirmação;
  6. cria uma pasta de versão nova com o detetor atual e o OCR novo;
  7. para o `anpr-recognizer` e gera o motor TensorRT;
  8. testa a versão com TensorRT numa foto;
  9. muda o link `current`; a versão antiga fica como `previous`;
  10. volta sempre a arrancar o recognizer e confirma que ele carregou com TensorRT;
  11. regista a operação na auditoria.

  Testado aqui de ponta a ponta, sem serviços (`--no-service`), com o modelo publicado embrulhado
  num pacote: 3 min 38 s, leitura `5AU5341` com TensorRT.
- `deploy/setup_jetson.sh` deixou de repor o link `current` quando já há outra versão ativa. Antes,
  voltar a instalar o código desfazia um modelo afinado.
- `tools/onnx_wire.py` passou para `anpr/common/onnx_wire.py`. Em `tools/` ficou um wrapper com os
  mesmos comandos.

## Etapa 9: notas

- **`tools/jetson_selftest.sh`** corre `python -m anpr.selftest` como `anpr` sobre o sistema
  instalado e a funcionar:
  1. versões;
  2. serviços;
  3. as verificações de saúde da página System;
  4. versão de modelos ativa e recognizer em TensorRT;
  5. ponta a ponta: as fotos entram como pedidos de teste no recognizer em funcionamento, por isso
     passam pelo TensorRT real e a cancela não é tocada;
  6. as mesmas fotos lidas no próprio processo com ONNX Runtime em CPU, comparando textos e caixas;
  7. potência à entrada (INA3221) em repouso e a ler, e tempo de leitura, em MAXN e 5W. O modo
     original é sempre reposto.

  Os eventos de teste e as fotos copiadas são apagados no fim. O relatório JSON fica em
  `/var/lib/anpr/selftest/` e há uma entrada na auditoria.
- **Critérios:**
  - FAIL se faltar uma biblioteca, a plataforma não for L4T R32.7 com TensorRT 8.2, um serviço
    estiver parado, a câmara ou o reconhecimento estiverem parados, ou a foto de referência não der
    `5AU5341`;
  - WARN se menos de 70 % das fotos gravadas forem lidas, se TensorRT e CPU discordarem numa leitura
    confiante ou as caixas se sobrepuserem menos de 0,85, ou se o p95 de leitura passar 500 ms.
  - Diferenças só em leituras de baixa confiança (que são rejeitadas) não contam: são o efeito
    normal do FP16.
- **Ensaio aqui**, com um recognizer de desenvolvimento e sem câmara: 19 fotos da sessão 1
  (3 por matrícula, do meio de cada gravação) e 13 lidas sozinhas. As falhas são KOO990 sem deteção
  e MES424 com baixa confiança. TensorRT 106 ms contra CPU 917 ms por foto; mesmo texto em 16/19,
  e as 3 diferenças são leituras de baixa confiança. MAXN: 3,7 W em repouso, 4,3 W a ler, 84 ms de
  mediana e 120 ms de p95. O modo 5W só pode ser medido no sistema instalado, por causa da regra
  sudoers.
- O instalador sugere o autoteste no fim. O `INSTALL.md` passou a ter as secções do autoteste e de
  resolução de problemas.
- A página Dataset tem um botão para descarregar o notebook, para não ser preciso copiar ficheiros
  do Nano.
