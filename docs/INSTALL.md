# Instalação no Jetson Nano

Guia para pôr o sistema a correr num Jetson Nano já com JetPack 4.6.6 (L4T R32.7.6). Se o Nano
ainda tem uma versão anterior, ver primeiro `docs/ENVIRONMENT.md` e `deploy/upgrade_jetpack_r32.7.sh`.

## 1. Instalar

```bash
git clone <repositório> ~/anpr
cd ~/anpr
sudo deploy/setup_jetson.sh
```

O script pode voltar a ser corrido sempre que se quiser atualizar o código (por exemplo depois de
`git pull`). Faz o seguinte:

- instala os pacotes que faltarem e cria o utilizador de serviço `anpr`;
- copia o código para `/opt/anpr/app` e cria o ambiente Python em `/opt/anpr/venv`;
- cria as pastas de dados em `/var/lib/anpr` e instala os modelos em `/var/lib/anpr/models/current`;
- gera os motores TensorRT, caso ainda não existam motores feitos neste Nano (cerca de 15 minutos);
- limita os logs do sistema a 200 MB;
- instala e arranca os três serviços (`anpr-capture`, `anpr-recognizer` e `anpr-web`) e o
  temporizador `anpr-housekeeper.timer`, que limpa o disco a cada 10 minutos;
- autoriza a dashboard a mudar o modo de energia (só `nvpmodel -m 0` e `-m 1`);
- na primeira vez, pede o nome e a palavra-passe do primeiro administrador.

No fim, o script mostra o estado dos três serviços. Os três devem aparecer como `active`.
Depois disso, correr o autoteste (secção 2).

## 2. Verificar com o autoteste

```bash
/opt/anpr/app/tools/jetson_selftest.sh
```

Demora cerca de 1 minuto e pede a palavra-passe do `sudo`, porque corre como o utilizador de serviço
`anpr`. Cada verificação termina numa linha `PASS`, `WARN` ou `FAIL` com a explicação, e no fim aparece
`RESULT: PASS` ou `RESULT: FAIL` com as razões.

| Verificação | O que confirma |
|---|---|
| versions | L4T R32.7, Python 3.6, TensorRT 8.2, OpenCV, numpy, ONNX Runtime |
| services | os três serviços e o temporizador de limpeza estão ativos |
| camera, recognition, disk, temperature | as mesmas verificações da página **System** |
| models | a versão de modelos ativa está completa e o reconhecimento corre em TensorRT |
| end to end | uma foto de referência passa pelo serviço de reconhecimento e a matrícula é lida (a cancela não é tocada) |
| TensorRT vs CPU | as mesmas fotos lidas com TensorRT e com ONNX Runtime dão o mesmo texto e a mesma caixa |
| power MAXN, power 5W | potência à entrada em repouso e a ler, e o tempo de leitura por foto, em cada modo de energia |

Durante uns 20 segundos o modo de energia passa para 5W, e no fim volta ao que estava. As fotos de
teste não ficam nos eventos. O relatório completo fica em `/var/lib/anpr/selftest/` (útil para o
relatório do projeto).

Opções:

- `--samples ~/anpr/samples/sessao1`: lê também 3 fotos do meio de cada matrícula de uma sessão
  gravada com `tools/record_samples.py`. As fotos são lidas uma a uma; no portão o sistema combina
  várias fotos de cada passagem, por isso a percentagem por foto é mais baixa do que a do sistema;
- `--one-mode`: mede só o modo de energia atual;
- `--quick`: não mede potência nem tempos.

## 3. Abrir a dashboard

**Pelo cabo micro-USB (sem rede, como na aula)**

1. Alimentar o Nano pela ficha redonda, com o jumper J48 colocado.
2. Ligar um PC à porta micro-USB do Nano.
3. No PC, abrir `http://192.168.55.1:8080`.

**Pela rede (Ethernet ou Wi-Fi)**

Abrir `http://<IP do Nano>:8080`. O IP aparece no fim do script de instalação. Também se pode ver
com `hostname -I`.

## 4. Utilizadores

Para criar mais contas a partir do terminal do Nano:

```bash
cd /opt/anpr/app
sudo -u anpr ANPR_DATA_DIR=/var/lib/anpr /opt/anpr/venv/bin/python -m anpr.web create-user <nome> --role operator --must-change
```

`--must-change` obriga a pessoa a escolher uma palavra-passe nova no primeiro login. Os papéis são
`admin` e `operator`. Normalmente é mais simples usar a página **Users** da dashboard, que só os
administradores veem.

As definições (limiares, tempos, câmara, quotas de disco) mudam-se na página **Settings** e aplicam-se
em poucos segundos, sem reiniciar nada.

## 5. Operação do dia a dia

| Para... | Comando |
|---|---|
| ver se os serviços estão a correr | `systemctl status anpr-capture anpr-recognizer anpr-web` |
| ver os logs do reconhecimento em direto | `journalctl -u anpr-recognizer -f` |
| reiniciar tudo | `sudo systemctl restart anpr-capture anpr-recognizer anpr-web` |
| parar tudo | `sudo systemctl stop anpr-capture anpr-recognizer anpr-web` |
| ver a última limpeza do disco | `journalctl -u anpr-housekeeper -n 5` |
| correr a limpeza agora | `sudo systemctl start anpr-housekeeper` |
| verificar tudo | `/opt/anpr/app/tools/jetson_selftest.sh` |

Os serviços arrancam sozinhos quando o Nano liga e reiniciam sozinhos se falharem. Se o
reconhecimento parar, a cancela fica a 0.

**Usar as ferramentas de desenvolvimento.** `tools/read_image.py --camera` e
`tools/record_samples.py` precisam da câmara, que está ocupada pelo serviço de captura. Antes de as
usar é preciso parar a captura, com `sudo systemctl stop anpr-capture`, e no fim voltar a arrancá-la
com `sudo systemctl start anpr-capture`.

## 6. Melhorar o modelo de leitura

As matrículas corrigidas na página **Review** ficam guardadas como dados de treino. A página
**Dataset** (só para administradores) mostra quantas há por país e tem o botão para as descarregar
num ZIP.

1. Descarregar o ZIP na página **Dataset**.
2. Na mesma página, carregar em **Download notebook**. Em https://colab.research.google.com escolher
   *File → Upload notebook* e o ficheiro descarregado; depois *Runtime → Change runtime type → T4
   GPU* e *Runtime → Run all*. Quando o notebook pedir, escolher o ZIP do passo 1. No fim o Colab
   descarrega `anpr-model.zip`. Para um primeiro teste rápido (cerca de 5 minutos), pôr
   `QUICK_TEST = True` na secção 2 do notebook.
3. Copiar `anpr-model.zip` para o Nano e instalar:

   ```bash
   cd /opt/anpr/app
   sudo /opt/anpr/venv/bin/python -m anpr.models install ~/anpr-model.zip
   ```

   A ferramenta confirma que o modelo é compatível e mostra a precisão do modelo atual e do novo
   nas matrículas guardadas no Nano. Depois pede confirmação, gera o motor TensorRT e testa o
   modelo antes de o pôr em uso. Enquanto isto corre, a cancela fica a 0 durante cerca de 4
   minutos.
4. Para voltar ao modelo anterior:

   ```bash
   cd /opt/anpr/app
   sudo /opt/anpr/venv/bin/python -m anpr.models rollback
   ```

`sudo /opt/anpr/venv/bin/python -m anpr.models list` mostra as versões instaladas. A versão em uso
fica marcada com `*`.

## 7. Onde ficam os dados

| Pasta | Conteúdo |
|---|---|
| `/var/lib/anpr/anpr.db` | base de dados: matrículas, eventos, falhas, utilizadores, definições |
| `/var/lib/anpr/events/` | recorte da matrícula de cada decisão |
| `/var/lib/anpr/failed/` | imagens que falharam, guardadas para revisão |
| `/var/lib/anpr/models/` | versões de modelos; `current` aponta para a que está em uso e `previous` para a anterior |
| `/var/lib/anpr/dataset/` | matrículas corrigidas na revisão (dados de treino; nunca são apagadas automaticamente) |
| `/dev/shm/anpr/` | imagem ao vivo e estado da captura (apaga-se ao desligar) |

Para fazer uma cópia de segurança da base de dados com os serviços a correr:

```bash
sudo -u anpr sqlite3 /var/lib/anpr/anpr.db ".backup /tmp/anpr-backup.db"
```

Se o `sqlite3` não estiver instalado, instala-se com `sudo apt install sqlite3`.

## 8. Quando algo não funciona

| Sintoma | O que fazer |
|---|---|
| a página **System** ou o autoteste diz que a câmara está parada | confirmar que a câmara USB está ligada (`ls /dev/video*`); ver `journalctl -u anpr-capture -n 50`; o serviço volta a tentar sozinho a cada poucos segundos |
| o reconhecimento corre em CPU (aviso "slow") | os motores TensorRT faltam ou não correspondem aos modelos: voltar a correr `sudo deploy/setup_jetson.sh`, que os volta a gerar |
| depois de instalar um modelo novo, lê pior | `cd /opt/anpr/app && sudo /opt/anpr/venv/bin/python -m anpr.models rollback` |
| a dashboard não abre | `systemctl status anpr-web`; pelo cabo micro-USB o endereço é sempre `http://192.168.55.1:8080` |
| esqueci-me da palavra-passe de administrador | criar outro administrador no terminal (secção 4) e, na página **Users**, definir uma palavra-passe nova para a conta antiga |
| temperatura alta | o Nano precisa de dissipador e, numa caixa fechada, de ventoinha; em 5W aquece menos |
| disco cheio | a página **System** mostra o que ocupa espaço; a limpeza automática segue as quotas das **Settings**. O dataset nunca é apagado sozinho: se for ele, descarregá-lo na página **Dataset** e depois apagar imagens em `/var/lib/anpr/dataset/images/` (a exportação ignora as que faltarem) |
| o autoteste diz `FAIL` | a linha `FAIL` explica a causa; o relatório completo está em `/var/lib/anpr/selftest/` |
