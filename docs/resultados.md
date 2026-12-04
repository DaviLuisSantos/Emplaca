# Resultados em imagens reais (registro dos experimentos)

Todas as medições são de **uma única instalação** (5 câmeras de portaria: `.10`–`.13` em 1280x720 com cabeçalho gravado, `.14`–`.15` em 1920x1080 sem cabeçalho). As imagens ficam só em `data/` e nunca entram no repositório; aqui só há números agregados.

Divisão por placa (veículo), travada em `data/real/split_lock.json`. Conjunto de teste: 771 quadros de 188 placas. Validação: 407 quadros.

## Métricas

- **Rendimento do pipeline** (`yield`): fração dos quadros em que alguma caixa é lida **exatamente** como a placa do evento (nome do arquivo) com probabilidade ≥ 0,5. O nome do arquivo é uma dica do sistema da empresa e está errado em ~6% dos casos, então o teto prático fica abaixo de 100%.
- **Leitura exata em recortes verificados**: 126 recortes legíveis de uma amostra estratificada revisada à mão (recortes feitos pelo detector sintético antigo, então medem mais o reconhecedor que o pipeline atual).
- Comparações entre modelos são **pareadas** (mesmos quadros): "a/b" = quadros que só o primeiro / só o segundo acerta.

## Modelos atuais (melhores)

- Detector: `data/detector/run2/detector_candidate.onnx`
- Reconhecedor: `data/finetune/run3/recognizer_candidate.onnx`
- `models/` ainda tem o par treinado só com dados sintéticos.

| Medida (teste) | Sintético | Atual |
|---|---|---|
| Reconhecedor, leitura exata em placas legíveis | 39,7% | ~80% |
| Detector, recall em placas visíveis (revisão humana) | 54,6% | 91,5% quadro inteiro / 99,4% com tiles |
| Rendimento, quadro inteiro (~67 ms/quadro) | 28,5–34,5% | 55,3% |
| Rendimento, com tiles sempre (~250 ms/quadro) | — | 64,1% |
| Rendimento, tiles só como fallback (~216 ms/quadro) | — | 52,4% |

Resultados negativos ou pequenos:
- Votação multi-frame: ~+0,5 ponto (teto de 54,1% quando qualquer quadro do evento conta).
- Fusão de vários recortes da mesma caixa: +1,0 / +1,4 ponto, intervalos incluem zero; não implementada.
- Baixar o limiar do detector: sem ganho.

O que ainda se perde (teste, com tiles): cerca de 30% dos quadros com placa encontrada mas mal lida, ~70% deles por **um** caractere, de forma sistemática por placa (T/I, Q/O/K, D/0).

## Generalização: câmeras deixadas fora do treino (2026-10-13)

Proxy de "instalação nova": toda a cadeia de treino refeita **sem** as câmeras `.14`/`.15` (`--exclude-cameras .14 .15`), avaliada nelas. Mesma instalação, então mede troca de câmera/resolução, não de local.

Cadeia (igual para as duas variantes): reconhecedor ajustado do modelo base → detector com pseudo-rótulos de quadro inteiro (det1) → pipeline com tiles em treino/val → mineração de placas pequenas → detector det2 (de det1, quadro inteiro + tiles) → reconhecedor rec2 (do primeiro, recortes normais + de tiles, `--relabel`).

Rendimento no teste:

| Modelos | `.10`–`.13` (586) | `.14`/`.15` (185) | Total (771) |
|---|---|---|---|
| Sintético | 14,5% | 15,7% | 14,8% |
| Estágio 1, todas as câmeras, quadro inteiro | 30,9% | 45,9% | 34,5% |
| Estágio 1, sem `.14`/`.15`, quadro inteiro | 30,7% | 40,5% | 33,1% |
| Atual, quadro inteiro | 52,0% | 65,4% | 55,3% |
| Sem `.14`/`.15`, quadro inteiro | 54,3% | 54,1% | 54,2% |
| Atual, com tiles | 60,9% | 74,1% | 64,1% |
| **Sem `.14`/`.15`, com tiles** | 64,8% | **74,6%** | 67,2% |
| Retreino completo com a mesma cadeia, com tiles | 61,3% | 74,6% | 64,5% |

Conclusões:
1. **Com tiles, nenhuma perda nas câmeras não vistas** (74,6% vs 74,1%; pareado 9/8).
2. **Sem tiles, perda real de ~11 pontos** nelas (54,1% vs 65,4%; pareado 5/26): o detector de quadro inteiro não aprende a escala das placas 1080p sem vê-las. Os tiles compensam.
3. O reconhecedor também generaliza: nos recortes verificados de `.14`/`.15`, 28,9% (sintético) → 73,7% treinado sem elas, contra 78,9% com elas (n=38, intervalo largo).
4. **Variação entre treinos ≈ 3 pontos.** O modelo sem `.14`/`.15` ficou acima do retreino completo da mesma receita (pareado 58/37) sem ter mais dados, e o retreino completo empatou com o atual (39/36). Ganhos menores que isso, vistos num único treino, não são prova.
5. Validação (com tiles): atual 69,0%, retreino completo 71,7%, sem `.14`/`.15` 72,0%. Mesma ordem de grandeza da variação; a validação também escolhe o checkpoint, então é otimista.

Decisão: manter o par atual; retreinar com a mesma receita não passa de 64–67% no teste.

## Vários locais, rótulos revisados (2026-10-14)

Dados: local A, lote novo do local A (A2, dias 05–11/10, quadros novos de veículos em boa parte já vistos) e local B (segunda instalação). Cada local tem o próprio cabeçalho (`header.json`; o local B grava também em 1920 e 2880 de largura). Testes congelados: A 771, A2 542, B 569 quadros. Rendimento com tiles (`--tile 640 --tile-always`), máscara de cada local.

| Par (detector + reconhecedor) | A | A2 | B | Total | Pareado contra a linha anterior |
|---|---|---|---|---|---|
| run2 + run3 (só local A) | 64,1% | — | 83,1% | — | — |
| det3 + rec4 (A + B) | 70,3% | 77,1% | 88,9% | 77,9% | A 15/63, B 8/41 |
| det4 + rec5 (A + A2 + B) | 70,0% | 76,9% | 90,2% | 78,4% | empate (37/35, 17/16, 10/17) |
| **det3 + rec6a** (rótulos revisados) | **71,6%** | **79,0%** | **90,0%** | **79,3%** | 20/46 contra det3 + rec4 |

1. **Segunda instalação sem treino nela**: o par run2 + run3 rende 83,1% no local B (mais que no A, onde foi treinado; o local B tem placas maiores). Com os dois locais no treino, +6 a +9 pontos nos dois.
2. **Mais quadros dos mesmos veículos (A2) não ajudam** (det4 + rec5 empata).
3. **Nomes de arquivo errados de forma sistemática**: revisão humana de 78 placas de treino em que o reconhecedor discordava com confiança do nome: o nome estava errado em 62 (o sistema do parceiro grava `I` por `T` na 1ª letra e dígito por letra na 5ª posição Mercosul, entre outros). Esses rótulos ensinavam exatamente a troca T/I.
4. **Vazamento corrigido**: a divisão é pelo nome, então 10 dessas placas eram, na verdade, veículos de validação (3) ou teste (7) com fotos no treino. Saíram de todas as divisões (`other_split`); o teste congelado não mudou. Os números de teste anteriores a esta correção são levemente otimistas.
5. **Rótulos revisados: +1,4 ponto** (79,3% contra 77,9%), consistente nos três locais (pareado 20/46). O controle sem revisão (rec5) empata com rec4 (48/40). Sintéticos ricos em símbolos confundíveis (`--confusable 0.35`, rec6b) não acrescentam.
6. **Nomes de validação e teste revisados às cegas (2026-10-15)** (`placa_train.eval_review`: opções em ordem aleatória, sem dizer qual é o nome nem qual modelo propôs cada uma; 115 veículos que algum de 4 reconhecedores disputava). Além de corrigir textos, a revisão achou **o vazamento ao contrário: 28 veículos de treino tinham fotos no teste** (e 21 na validação) pelo nome errado; esses quadros saíram da avaliação. Testes agora: A 742, A2 517, B 560 quadros (`eval_label_fixes.csv` em cada dataset; `load_frames` aplica). Os números anteriores a esta data eram otimistas por esse vazamento e pessimistas pelos nomes errados.

   | Teste, nomes corrigidos (tiles) | A | A2 | B | Total | Pareado |
   |---|---|---|---|---|---|
   | det3 + rec4 | 74,0% | 81,6% | 90,5% | 81,3% | — |
   | **det3 + rec6a** | **75,2%** | **83,6%** | **91,6%** | **82,6%** | 20/45 |

   A ordem dos reconhecedores não mudou com a revisão (rec6a > rec6b > rec4 > rec5 também na validação corrigida).

Comparação rápida de reconhecedores: `training/scripts/reread_compare.py` lê as caixas de uma rodada com cada reconhecedor (minutos em vez de uma rodada do pipeline por reconhecedor); confirma com o CLI o resultado do escolhido.

## Reconhecedor maior (2026-10-15)

Pré-treino sintético das larguras 24 e 32 no Kaggle (2 GPUs, mesma receita do modelo base de largura 16: 200 mil placas *styled*, 12 épocas; notebook `train_kaggle.ipynb`), depois ajuste fino local com a **mesma receita para todas as larguras** (`training/scripts/width_finetune.sh`: dados reais dos três locais, rótulos revisados, recortes de tiles; 12 épocas por etapa). O controle é a largura 16 partindo do mesmo modelo base.

Validação (861 quadros, nomes revisados), leitura das caixas do det3 com tiles:

| Reconhecedor | Parâmetros | Validação | Pareado contra largura 16 com 2 etapas |
|---|---|---|---|
| largura 16, 1 etapa | 3,6 M | 83,6% | — |
| largura 16, 2 etapas (controle) | 3,6 M | 85,2% | — |
| largura 24, 1 etapa | 5,5 M | 87,5% | 26/45 |
| **largura 24, 2 etapas (rec8_w24)** | 5,5 M | **87,6%** | 22/42 |
| largura 32, 1 etapa | 7,6 M | 86,9% | 29/43 |
| largura 32, 2 etapas | 7,6 M | 87,8% | empata com a largura 24 (24/26) |
| rec6a (largura 16, cinco etapas acumuladas) | 3,6 M | 86,9% | — |

Teste (CLI, det3 + reconhecedor, tiles, nomes revisados):

| Teste | det3 + rec6a | det3 + rec8_w24 | Pareado |
|---|---|---|---|
| A (742) | 75,2% | 77,5% | 24/41 |
| A2 (517) | 83,6% | 82,6% | 17/12 |
| B (560) | 91,6% | 92,0% | 12/14 |
| Total (1819) | 82,6% | 83,4% | 53/67 |

Custo do reconhecedor por recorte (ONNX Runtime, 1 núcleo do Xeon): largura 16 4,3 ms, largura 24 9,9 ms, largura 32 16,6 ms.

1. **Com a mesma receita, o tamanho ajuda**: largura 24 +2,4 pontos sobre a 16 na validação (pareado 22/42), já na primeira etapa.
2. **A largura 32 não supera a 24** (empate), custando 1,7x mais.
3. **Contra o rec6a (cinco etapas de ajuste), a largura 24 com duas etapas só empata**: +0,7 na validação, +0,8 no teste (53/67), abaixo da variação entre treinos. A segunda etapa já quase não acrescenta na largura 24 (+0,1), então mais etapas da mesma receita provavelmente não abrem a diferença.
4. Decisão: **o par oficial continua det3 + rec6a** (mesma precisão dentro do ruído, reconhecedor 2,3x mais barato). A largura 24 fica como candidata (`data/combined/rec8_w24`) para quando houver mais dados reais, que é onde um modelo maior tende a render mais.

## Local A: a câmera .11 (2026-10-16)

Diagnóstico na validação do local A (A + A2, 624 quadros, det3 + rec6a com tiles): a câmera `.11` tem um terço dos quadros e acerta 72% (21% achados mas lidos errado, 7% não achados); as outras câmeras do local acertam 79–96%. As placas da `.11` têm ~60 px de largura (as câmeras boas, 150–190 px) e borrão de movimento; numa amostra de 16 erros, uns 2/3 são legíveis a olho com esforço e o resto não.

Teste: `finetune --degrade 0.3` (recortes reais encolhidos para 45–85 px e borrados, rótulo mantido), uma etapa a partir do rec6a, contra uma etapa igual sem degradação:

| Validação | rec6a | etapa extra | etapa extra + degradação |
|---|---|---|---|
| câmera .11 (207) | 72,5% | 73,4% | 69,6% (pareado contra a etapa extra: 9/1) |
| outras (654) | 91,4% | 91,7% | 91,3% |

**Resultado negativo**: a degradação artificial não imita a da câmera e piora a `.11`; a etapa extra sem degradação não muda nada. A `.11` parece limitada pela imagem (tamanho e borrão), não pelo modelo.

## Velocidade: tiles só na região de cada câmera (2026-10-21)

Tempo por quadro, det3 + rec6a com tiles sempre, **1 núcleo** do Xeon (`--threads 1`, carregamento dos modelos descontado; num ARM de portaria, conte 2–4x mais). Sem tiles (só o quadro inteiro): ~110 ms.

A região de cada câmera (`training/scripts/camera_roi.py`, gravada em `data/rois.json`) é o retângulo que contém 99% das placas confirmadas dos quadros de TREINO daquela câmera, mais uma largura de placa de margem; os tiles cobrem só ela (`emplaca read --tile-roi x1,y1,x2,y2`) e o passo no quadro inteiro continua.

| Câmera | Sem região | Com região |
|---|---|---|
| A .11 (1280x720) | 472 ms | 147 ms |
| A .12 / .13 | ~465 ms | ~327 ms |
| A .14 / .15 (1920x1080) | ~800 ms | ~620 ms |
| B .181 1920x1080 | 800 ms | 256 ms |
| B .181 2880x1620 | 1721 ms | 606 ms |
| B .183 / .188 | ~775 ms | ~465 ms |
| A .10, B .182 (placas em toda a imagem) | ~460–780 ms | sem ganho |
| **Média** | **731 ms** | **460 ms (−37%)** |

Precisão no teste (CLI, nomes revisados): A 75,2% → 75,5% (pareado 16/18), A2 83,6% → 83,8% (8/9), B 91,6% → 92,1% (9/12): **igual**. Todas as placas da validação, menos 1 de 45, ficaram dentro da região da sua câmera.

Em produção, a região é uma configuração por câmera, calculada uma vez a partir de alguns dias de capturas daquela câmera.

## Modelo aberto: reconhecedor sintético maior (2026-12-04)

Os pré-treinos das larguras 24 e 32 (`data/kaggle/recognizer_w24.onnx`, `recognizer_w32.onnx`) usaram **só dados sintéticos** (200 mil placas *styled*, a mesma receita do reconhecedor aberto de largura 16), então podem substituir o reconhecedor de `models/`. Medidos com o detector aberto (`models/detector.onnx`), pelo CLI, nos três testes congelados com nomes revisados (A 742, A2 517, B 560 quadros):

| Rendimento (1819 quadros) | aberto atual (largura 16) | largura 24 | largura 32 |
|---|---|---|---|
| Quadro inteiro | 19,0% (345) | 20,7% (377) | **22,6% (411)** |
| Com tiles | 28,4% (517) | 31,8% (578) | **35,0% (636)** |
| Pareado contra o atual, tiles | — | 110/171 | 111/230 |
| Pareado contra o atual, quadro inteiro | — | 74/106 | 72/138 |

Por local, com tiles: A 25,9 → 28,3 (w24) → 28,8% (w32); A2 31,9 → 30,9 → 33,1%; B 28,6 → 37,1 → 44,8%. A largura 32 ganha da 24 com tiles (pareado 115/173).

Com as caixas do det3 (reconhecedor isolado, `reread_compare.py`): atual 31,9%, largura 24 34,7%, largura 32 35,8%.

1. **A largura 32 é o melhor reconhecedor aberto**: +6,6 pontos com tiles e +3,6 no quadro inteiro sobre o atual, com o ganho concentrado no local B (+16 pontos) e quase nada no A2.
2. Custo: 16,6 ms por recorte contra 4,3 ms (3,9x), num pipeline em que o detector domina o tempo.
3. O teto do pacote aberto está no detector: com o det3, o mesmo reconhecedor aberto sobe de 28,4% para 31,9%. O par ajustado com dados reais segue muito acima (82,6%).
4. Os números do README para o modelo aberto (28,5–34,5% no quadro inteiro) vêm de um conjunto antigo, só do local A e com nomes não revisados; nos testes atuais, o par aberto rende 19,0% no quadro inteiro. README atualizado com os números deste conjunto.
5. Referência no mesmo conjunto: det3 + rec6a rende 75,6% no quadro inteiro (A 66,0%, A2 77,4%, B 86,8%) e 82,6% com tiles.
6. **Decisão: o reconhecedor aberto em `models/` passa a ser o de largura 32** (fixture de paridade regerada, `dotnet test` passando).
7. `reread_compare.py` não reproduz bem as leituras do CLI com o detector aberto (conferência "ref = run" de 37–87%), mas a ordem dos reconhecedores foi a mesma; o resultado acima é do CLI.

Saídas em `data/free_eval/` (fora do git).

## Ressalvas gerais

- Dois locais (A e B); os números não valem como estimativa para qualquer instalação.
- O conjunto de teste foi consultado em várias decisões; trate os números como levemente otimistas.
- Tempos medidos em CPU de servidor (Xeon); sem medição em hardware embarcado.

## Como reproduzir

```bash
# pipeline nos quadros de teste (cabeçalho das câmeras 720p apagado)
src/Emplaca.Cli/bin/Release/net10.0/emplaca.exe read data/real/eval_frames_test --json --mask-header 1280:48 --tile 640 --tile-always --detector <detector.onnx> --recognizer <recognizer.onnx> > run.jsonl

# cadeia de treino sem câmeras: --exclude-cameras .14 .15 em finetune, detector_real e tiled_mining
```

Os scripts e saídas destes experimentos estão em `data/loco/` (sem `.14`/`.15`) e `data/full2/` (retreino completo), fora do git.
