# placa_synth — gerador de placas sintéticas

Gera imagens rotuladas de placas brasileiras (Mercosul, antiga, carro e moto) com augmentations que simulam condições de portaria, para treinar o reconhecedor do Emplaca.

## Setup
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # Linux/macOS: .venv/bin/python
```
Fontes: veja [fonts/README.md](fonts/README.md).

## Uso
```bash
# Folha de contato para inspeção visual (--pairs mostra a versão limpa ao lado)
python -m placa_synth preview --out preview.png --pairs

# Dataset: data/synth/images/*.png + data/synth/labels.csv
python -m placa_synth generate --out data/synth --count 100000 --seed 0
```
Opções principais: `--height` (altura de saída, padrão 64), `--width` (força largura), `--mercosul` (fração Mercosul, padrão 0.6), `--moto` (fração moto, padrão 0.2), `--ir` (probabilidade de IR), `--clean` (sem augmentations), `--workers`.

`--confusable P` (também em `placa_train.pack`) sorteia cada posição, com probabilidade P, entre os símbolos que o reconhecedor confunde em imagens reais (T/I/1/7, Q/O/K/D/0, B/8, S/5, ...); o padrão 0 não muda as placas já geradas. Serve para treinar com mais exemplos dos pares difíceis; o efeito só pode ser medido retreinando e avaliando em imagens reais.

Geração é **determinística**: o mesmo `--seed` produz o mesmo dataset, independente do número de workers.

### labels.csv
| coluna | exemplo | descrição |
|---|---|---|
| `image_path` | `images/0000042.png` | relativo ao CSV |
| `plate_text` | `ABC1D23` | 7 caracteres; moto: linha de cima + linha de baixo |
| `format` | `mercosul` / `legacy` | |
| `layout` | `car` / `moto` | |
| `category` | `private`, `commercial`, … | define as cores |
| `ir` | `0` / `1` | simulação de captura IR noturna |
| `font` | `bahnschrift.ttf` | fonte usada |

## Variação tipográfica (por placa)
Cada placa sorteia seu próprio estilo, porque um modelo treinado com uma única renderização falha em outra (medido: 91,7% → 69,2% só trocando de fonte):
- **fonte** do pool do formato (`mercosul*` / `legacy*` + fontes sem prefixo, que servem aos dois);
- **peso** (fontes variáveis), **espessura do traço**, **largura** dos caracteres, **inclinação** e pequena **oscilação** por caractere.

`--neutral-style` no treino desliga essa variação (útil para ablações).

### Validação em fontes inéditas
`fonts_holdout/` (Oswald, Saira Condensed, SIL OFL) **nunca** entra no treino. Para medir se o modelo lê fontes que não viu, gere um conjunto de validação com elas e passe ao treino:
```bash
python -m placa_train.pack --out data/val_holdout --count 5000 --seed 10000019 --neutral-style --font-dir fonts_holdout
python -m placa_train.train --packed-dir data/synth_packed --val-packed-dir data/val_holdout --out runs/x
```

## Augmentations
Na ordem do processo físico:
1. **Superfície:** sujeira, sombra, reflexo.
2. **Geometria:** perspectiva, rotação, recorte impreciso do detector sobre fundos variados.
3. **Sensor:** IR noturno (placa retrorrefletiva estourada, cena escura, halo) ou variação de cor/exposição.
4. **Óptica:** borrão de movimento e desfoque.
5. **Digitalização:** baixa resolução, ruído, compressão JPEG.

## Imagens reais: coleta e normalização
Para reunir capturas que estão em zips (inclusive zips dentro de zips) e pastas:
```bash
python -m placa_train.ingest D:/capturas.zip D:/outra_pasta --out data/real
python -m placa_train.ingest D:/capturas.zip --out data/real --dry-run   # só conta, não grava
```
Gera `data/real/images/img_000001.png...`, `manifest.csv` (largura, altura, hash, **de qual zip/pasta cada imagem veio**) e `rejected.csv` (o que foi ignorado e por quê).
- Normaliza sem perder informação: aplica a orientação EXIF, converte para RGB de 8 bits (transparência sobre branco) e grava PNG. **Nunca redimensiona nem recorta**.
- Remove duplicatas exatas (hash do conteúdo) e ignora arquivos que não são imagem, lixo de macOS e imagens menores que `--min-side`.
- A numeração é reproduzível (percurso em ordem alfabética). Os zips são lidos em memória e nunca extraídos em disco.
- O `manifest.csv` guarda a origem de cada imagem porque a divisão avaliação/treino deve ser **por câmera ou dia, nunca por imagem aleatória**. Use `--hide-origin` para tirar do manifesto os nomes originais, que muitas vezes contêm a placa.
- São dados pessoais (LGPD): `data/` está no `.gitignore`; não suba nem compartilhe a pasta.

### Divisão treino / validação / teste (por placa)
```bash
python -m placa_train.realmeta data/real     # metadados a partir dos nomes dos arquivos
python -m placa_train.crops data/real        # recortes (precisa de detections.jsonl: emplaca read ... --json)
python -m placa_train.split data/real        # split_frames.csv, split_crops.csv, split_lock.json
```
- A unidade é a **placa (veículo)**, não a imagem: uma placa chega a ter 600+ imagens, e um sorteio por imagem poria quase-cópias dos dois lados, inflando todo número medido no teste. Placa antiga e a sua conversão Mercosul (`ABC1234` ↔ `ABC1C34`) são o mesmo veículo.
- A atribuição é um hash da placa, portanto **estável**; `split_lock.json` fixa a atribuição de toda placa já vista, então mudar as frações ou acrescentar imagens nunca move uma placa para fora do teste.
- O **teste é congelado**: serve só para medir, nunca para treinar nem para ajustar nada. Use apenas as linhas `kept = 1` (no máximo 10 imagens por placa na validação/teste e 40 no treino, para nenhum veículo dominar uma média) e, no treino, só `split = train`.
- Só entram imagens cujo nome tem uma placa de formato válido; o nome é a leitura do sistema da empresa, uma **dica**, não verdade confirmada. Antes de tratar o teste como verdade, confira uma amostra à mão.

### Conferência humana (revisão)
O nome do arquivo é a leitura do sistema da empresa, não a verdade. Para ter números confiáveis, uma pessoa confere a placa que **vê** contra a do nome:
```bash
python -m placa_train.review build data/real --split test --sample 150   # gera data/real/review/test.html (sem --sample: todos)
# abra o arquivo no navegador (clique duas vezes), revise, "Exportar CSV" e salve como data/real/review/test_answers.csv
python -m placa_train.review import data/real --split test     # gera verified_test.csv e imprime o acerto real do modelo
```
- Atalhos: `o`/`Enter` = é esta, `n` = o recorte mostra outra placa (digite a que você vê), `x` = o recorte não mostra placa (chão, para-choque...; use mesmo que o nome esteja certo para o veículo), `i` = ilegível ou cortada, `Backspace` = desfazer, `↑`/`↓` = mover. O progresso fica salvo no navegador.
- **Não precisa conferir tudo.** `--sample 150` sorteia uma amostra estratificada: onde o modelo e o nome concordam com alta confiança (a maioria, quase certamente certa) entra pouco; os casos duvidosos entram muito. O `import` repondera cada estrato ao tamanho real e mostra cada número com **intervalo de confiança de 95%**, então a margem de erro fica explícita. Com ~150 respostas o intervalo é de uns ±8 pontos; com ~300, ±5. A amostra é aninhada: pedir mais depois mantém o que já foi respondido.
- A **leitura do modelo fica escondida** por padrão, para não influenciar o julgamento (há uma caixa para mostrá-la).
- Roda offline, a partir da pasta do conjunto; nada é enviado. São imagens de veículos de terceiros: não publique nem compartilhe a página nem os recortes.

### Cabeçalho gravado no quadro
As câmeras de 1280×720 gravam no topo do quadro `data hora PLACA Pixels:N`, ou seja, a resposta. Por isso:
- a divisão ignora recortes que tocam essas linhas (`header_overlap`, ver `HEADER_TEXT_ROWS` em `split.py`);
- para avaliar quadros inteiros dessas câmeras, apague o cabeçalho antes do detector: `emplaca read quadros/ --mask-header 1280:48` (também em `bench` e `track`). As câmeras de 1080p não têm cabeçalho e não são afetadas.

## Testes
```bash
python -m pytest
```
As regras de formato usam os casos de teste compartilhados com o .NET em [`tests/fixtures/plate-format-cases.json`](../tests/fixtures/plate-format-cases.json).
