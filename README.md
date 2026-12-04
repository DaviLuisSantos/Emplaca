# Emplaca

> 🇧🇷 Reconhecimento de placas veiculares brasileiras (ALPR) leve e nativo em .NET.
> 🇬🇧 Lightweight, .NET-native license plate recognition (ALPR) for Brazilian plates. [English below](#english).

**Status: alfa (0.1.0-alpha).** O pipeline completo funciona e foi medido em imagens reais de portaria, mas os modelos abertos distribuídos aqui foram treinados **só com dados sintéticos** e acertam bem menos que os ajustados com imagens reais (veja [Resultados](#resultados-em-imagens-reais)).

## O que é

```
quadro(s) → detector → recorte → reconhecedor (CTC) → decodificador sintático → votação multi-frame → placa + confiança
```

- **Placas Mercosul** (`LLL0L00`) e **antigas** (`LLL0000`), de carro e de moto (duas linhas).
- **Decodificador sintático** independente do modelo: restringe cada posição a letra ou dígito e escolhe o formato mais provável pelas probabilidades por caractere. Funciona também com a saída em texto de outro OCR.
- **Detector com tiles** para placas pequenas em quadros de alta resolução.
- **Votação multi-frame** e casamento com lista de placas cadastradas (tolera 1 caractere, trata antiga ↔ Mercosul).
- .NET 10 e ONNX Runtime, em CPU. `Emplaca.Core` não tem dependências.

| Pacote | Conteúdo |
|---|---|
| `Emplaca.Core` | tipos, regras de formato, decodificador sintático, pipeline |
| `Emplaca.Onnx` | detector e reconhecedor via ONNX Runtime, detector com tiles |
| `Emplaca.Tracking` | rastreio por veículo, votação multi-frame, lista cadastrada |
| `Emplaca.Cli` | ferramenta `emplaca` (leitura e benchmark), já com os modelos abertos |

## Uso

### Linha de comando

```bash
dotnet tool install -g Emplaca.Cli --prerelease   # depois da publicação no NuGet
emplaca read foto.jpg                              # detecta e lê as placas do quadro
emplaca read quadros/ --tile 640 --json            # pasta inteira, com tiles, saída JSON por linha
emplaca track quadros/ --whitelist cadastradas.txt # quadros em ordem: confirma a placa de cada veículo
```

Sem instalar, a partir do código: `dotnet run --project src/Emplaca.Cli -c Release -- read foto.jpg`. Os modelos são procurados na pasta `models/` mais próxima; use `--models <pasta>` ou `--detector`/`--recognizer` para outros. Câmeras que gravam data/hora/placa no topo do quadro: apague essa faixa com `--mask-header 1280:48` (largura:altura), senão o detector lê o texto gravado.

### Biblioteca

```csharp
using Emplaca.Core;
using Emplaca.Onnx;

using var detector = new OnnxPlateDetector("models/detector.onnx");
using var recognizer = new OnnxPlateRecognizer("models/recognizer.onnx");
var pipeline = new PlatePipeline(new TiledPlateDetector(detector), recognizer);

var frame = new GrayImage(pixels, width, height);   // 8-bit grayscale, row by row
foreach (var reading in pipeline.Process(frame))
{
    if (reading.Reading.Best is { } best && best.JointProbability >= 0.5)
        Console.WriteLine($"{best.Plate.ToDisplayString()} ({best.Plate.Format}, p={best.JointProbability:F2})");
}
```

Só o decodificador, com texto de outro OCR:

```csharp
var result = new PlateDecoder().Decode("A8C-1Z34");   // "B" lido como "8"; "Z" na 5ª posição pode ser "2"
result.Plate!.Value.Value;       // "ABC1Z34" (Mercosul; a leitura antiga "ABC1234" fica como 2º candidato)
result.FormatConfidence;         // 0.9: certeza relativa entre Mercosul e antiga
result.Best!.CorrectedPositions; // [1]: posições corrigidas pela restrição de formato
```

## Resultados em imagens reais

Medidos em capturas de câmeras de portaria de **duas instalações** (9 câmeras, 1280 a 2880 px de largura), em **conjuntos de teste congelados** divididos por veículo (1819 quadros), com os nomes de arquivo revisados às cegas. As imagens são dados pessoais e não fazem parte do projeto; só números agregados são publicados. Detalhes e ressalvas em [docs/resultados.md](docs/resultados.md).

**Rendimento**: fração dos quadros em que a placa é lida exatamente, com probabilidade ≥ 0,5.

| Rendimento (teste, 1819 quadros) | Modelos abertos (só sintéticos, neste repositório) | Ajustados com imagens reais (não distribuídos) |
|---|---|---|
| Quadro inteiro | 22,6% | 75,6% |
| Com tiles (`--tile 640 --tile-always`) | 35,0% | 82,6% |

Os modelos abertos servem para experimentar o pipeline e como base de ajuste fino; para uso em produção, espere precisar ajustar com imagens da sua instalação. Tempo por quadro do par ajustado num núcleo de CPU de servidor: ~110 ms no quadro inteiro, ~460 ms com tiles restritos à região de cada câmera (`--tile-roi`).

Numa instalação que ainda não tinha entrado no treino, o par ajustado com a primeira instalação rendeu 75,6% (quadro inteiro) e 83,1% (com tiles).

**O que não funcionou ou ganhou pouco:** votação multi-frame, cerca de +0,5 ponto em imagens reais (em dados sintéticos o ganho é maior, veja [docs/sinteticos.md](docs/sinteticos.md)); fundir vários recortes da mesma caixa, ganho não comprovado; baixar o limiar do detector, sem ganho.

**Limitações:**
- Duas instalações; não é uma estimativa para qualquer câmera.
- Os rótulos vêm do sistema que já existia no local e erram em ~6% dos casos, então o teto prático fica abaixo de 100%.
- O conjunto de teste foi consultado em mais de uma decisão: trate os números como levemente otimistas.
- A variação entre dois treinos com a mesma receita é de ~3 pontos.
- A perda restante é, na maior parte, de um caractere, com confusões sistemáticas (T/I, Q/O/K, D/0).
- Tempos medidos em CPU de servidor; sem medição em hardware embarcado.

## Treino e dados

- `training/`: gerador de placas sintéticas (Mercosul, antiga, moto; IR noturno, desfoque, sujeira, perspectiva), treino em PyTorch e exportação para ONNX. Veja [training/README.md](training/README.md).
- O modelo aberto é treinado só com dados sintéticos. Medições sintéticas: [docs/sinteticos.md](docs/sinteticos.md).

## Build e testes

```bash
dotnet test
cd training && python -m pytest
```

Os testes de paridade Python ↔ .NET usam os modelos de `models/`; se um modelo ou fixture faltar, os testes correspondentes são ignorados em vez de falhar.

## Licença

[Apache 2.0](LICENSE). As fontes em `training/fonts*` seguem a SIL Open Font License 1.1 (veja [NOTICE](NOTICE)).

---

## English

**Status: alpha (0.1.0-alpha).** The full pipeline works and was measured on real gate-camera images, but the open models shipped here are trained **on synthetic data only** and are much less accurate than models fine-tuned on real images.

**What it is:** detector → crop → CTC recognizer → model-independent syntactic decoder (per-position letter/digit constraints for Mercosul `LLL0L00` and legacy `LLL0000` plates, cars and two-line motorcycle plates) → multi-frame voting and whitelist matching. .NET 10 and ONNX Runtime on CPU; `Emplaca.Core` has no dependencies.

**Packages:** `Emplaca.Core` (types, format rules, decoder, pipeline), `Emplaca.Onnx` (ONNX detector/recognizer, tiled detector), `Emplaca.Tracking` (per-vehicle tracking, voting, whitelist), `Emplaca.Cli` (the `emplaca` tool, bundled with the open models). Usage examples are in the Portuguese section above; the code is the same.

**Results on real images** (gate cameras at two installations, 9 cameras, 1280 to 2880 px wide; frozen test sets split by vehicle, 1819 frames, file-name labels reviewed blind; only aggregate numbers are published, the images are personal data):

| Test-set yield (1819 frames) | Open models (synthetic only, in this repo) | Fine-tuned on real images (not distributed) |
|---|---|---|
| Whole frame | 22.6% | 75.6% |
| With tiles (`--tile 640 --tile-always`) | 35.0% | 82.6% |

Yield is the fraction of frames where the plate is read exactly with probability ≥ 0.5. The open models are for trying the pipeline and as a fine-tuning base; for production, expect to fine-tune on images from your own installation. Fine-tuned pair on one server CPU core: ~110 ms per frame whole-frame, ~460 ms with tiles limited to each camera's region (`--tile-roi`). On an installation not yet seen in training, the pair tuned on the first one yielded 75.6% (whole frame) and 83.1% (tiles). Multi-frame voting added only ~0.5 points on real images.

**Limitations:**
- Two installations only.
- Labels come from the site's existing system and are wrong ~6% of the time.
- The test set informed more than one decision, so treat the numbers as slightly optimistic.
- Run-to-run variation is ~3 points.
- The remaining errors are mostly one systematic character confusion (T/I, Q/O/K, D/0).
- Timings are from a server CPU; embedded hardware has not been measured.

**Build and test:** `dotnet test`; `cd training && python -m pytest`.

**License:** [Apache 2.0](LICENSE). Fonts under `training/fonts*` are SIL OFL 1.1 (see [NOTICE](NOTICE)).
