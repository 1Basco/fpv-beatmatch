# FPV Beatmatch

Escolha uma música para seus voos FPV e monte uma timeline editável no DaVinci Resolve. O script lê o giroscópio e o acelerômetro dos MP4 originais da GoPro, identifica manobras e procura trechos em que elas coincidam com batidas ou ataques musicais.

## Instalação

Use Python 3.10+ com FFmpeg e FFprobe no PATH. Dentro da pasta do projeto, execute

```sh
python -m pip install -r requirements.txt
```

Para YouTube, mantenha o [yt-dlp](https://github.com/yt-dlp/yt-dlp) atualizado. Algumas faixas exigem um runtime JavaScript como Deno. Use apenas músicas que você tenha autorização para baixar e usar. Os downloads e as análises ficam em `.cache/`.

## Uma faixa inteira para vários vídeos

```sh
python fpv_beatmatch.py voo1.MP4 voo2.MP4 --playlist "https://www.youtube.com/playlist?list=ID_DA_PLAYLIST" --limit 10 --montage --preview 1 --resolve
```

Substitua a URL pela da playlist. Remova `--limit 10` para analisar a playlist inteira. Para usar músicas locais, substitua `--playlist URL` por `--music "Minhas músicas"` ou combine as duas fontes.

```sh
python fpv_beatmatch.py "voos" --music "musicas" --montage --cut 8 --preview 1
```

- Selecione arquivos na ordem desejada ou indique uma pasta. Na montagem, cada MP4 da pasta é um clipe independente, em ordem alfabética. Todos precisam de telemetria GPMF com GYRO. Um arquivo incompatível interrompe a montagem.
- Cada música candidata precisa caber na soma dos vídeos. O algoritmo divide a música inteira entre os clipes e alterna entre eles em rodadas, sem repetir imagens. Ajuste a duração aproximada de cada trecho com `--cut` (padrão de 10 segundos). Os cortes podem ocorrer entre batidas.
- Para cada trecho musical, o script procura uma janela de vídeo com muitos acertos acima do esperado por acaso e penaliza períodos sem voo. É uma estimativa de sincronia, sem garantia de que toda manobra coincida com uma batida. Use `--events beat` para considerar só batidas ou `--tol 60` para tolerância de 60 ms.
- A saída padrão fica em `beatmatch/` junto ao primeiro vídeo. Use `--out` para mudar. O arquivo `montage.json` lista as faixas classificadas e os pontos de corte em segundos. O parâmetro `--preview 1` renderiza uma prévia de 540p da vencedora.

## DaVinci Resolve

Com o Resolve aberto e a API de scripting local disponível, `--resolve` cria um projeto novo para a faixa vencedora, coloca os vídeos em V1 e a música contínua em A1, salva e exporta `FPV.drp`. A timeline usa 30 fps. Confira os cortes após a conversão de taxa de quadros.

Também é possível rodar apenas com `--montage`. Na pasta de saída, cada execução cria uma subpasta FPV com a trilha WAV, `timeline.json` e `build.py`. No Resolve, abra Workspace → Console, selecione Py3 e cole o comando impresso pelo programa. Essa opção usa a API interna e dispensa a conexão externa. Execute apenas scripts gerados por você.

O projeto referencia os vídeos originais e o WAV. Mantenha esses arquivos no lugar. O DRP é gerado pelo próprio Resolve. Se ele estiver fechado, os arquivos de montagem ficam disponíveis para executar depois.

## Comparar músicas por voo

```sh
python fpv_beatmatch.py "voos/GOPR0001.MP4" --music "musicas" --dur 60 --short 15 --preview 1
```

Sem `--montage`, o script agrupa capítulos GoPro consecutivos e cria rankings separados para trechos longos e curtos em `beatmatch.json`. Use `python fpv_beatmatch.py --help` para consultar as opções e `python -m unittest -v` para rodar os testes.
