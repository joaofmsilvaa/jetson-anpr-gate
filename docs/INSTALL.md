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

## 2. Abrir a dashboard

**Pelo cabo micro-USB (sem rede, como na aula)**

1. Alimentar o Nano pela ficha redonda, com o jumper J48 colocado.
2. Ligar um PC à porta micro-USB do Nano.
3. No PC, abrir `http://192.168.55.1:8080`.

**Pela rede (Ethernet ou Wi-Fi)**

Abrir `http://<IP do Nano>:8080`. O IP aparece no fim do script de instalação. Também se pode ver
com `hostname -I`.

## 3. Utilizadores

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

## 4. Operação do dia a dia

| Para... | Comando |
|---|---|
| ver se os serviços estão a correr | `systemctl status anpr-capture anpr-recognizer anpr-web` |
| ver os logs do reconhecimento em direto | `journalctl -u anpr-recognizer -f` |
| reiniciar tudo | `sudo systemctl restart anpr-capture anpr-recognizer anpr-web` |
| parar tudo | `sudo systemctl stop anpr-capture anpr-recognizer anpr-web` |
| ver a última limpeza do disco | `journalctl -u anpr-housekeeper -n 5` |
| correr a limpeza agora | `sudo systemctl start anpr-housekeeper` |

Os serviços arrancam sozinhos quando o Nano liga e reiniciam sozinhos se falharem. Se o
reconhecimento parar, a cancela fica a 0.

**Usar as ferramentas de desenvolvimento.** `tools/read_image.py --camera` e
`tools/record_samples.py` precisam da câmara, que está ocupada pelo serviço de captura. Antes de as
usar é preciso parar a captura, com `sudo systemctl stop anpr-capture`, e no fim voltar a arrancá-la
com `sudo systemctl start anpr-capture`.

## 5. Onde ficam os dados

| Pasta | Conteúdo |
|---|---|
| `/var/lib/anpr/anpr.db` | base de dados: matrículas, eventos, falhas, utilizadores, definições |
| `/var/lib/anpr/events/` | recorte da matrícula de cada decisão |
| `/var/lib/anpr/failed/` | imagens que falharam, guardadas para revisão |
| `/var/lib/anpr/models/` | modelos instalados; `current` aponta para os que estão em uso |
| `/dev/shm/anpr/` | imagem ao vivo e estado da captura (apaga-se ao desligar) |

Para fazer uma cópia de segurança da base de dados com os serviços a correr:

```bash
sudo -u anpr sqlite3 /var/lib/anpr/anpr.db ".backup /tmp/anpr-backup.db"
```

Se o `sqlite3` não estiver instalado, instala-se com `sudo apt install sqlite3`.
