# Fontes / Fonts

Fontes usadas na renderização das placas sintéticas. Todas sob **SIL Open Font License 1.1** (uso comercial e redistribuição permitidos; ver `OFL-*.txt`):

| Arquivo | Origem | Uso |
|---|---|---|
| `mercosul-BarlowSemiCondensed-Bold.ttf` | [Barlow](https://github.com/jpt/barlow) | placas Mercosul |
| `legacy-BarlowCondensed-Bold.ttf` | [Barlow](https://github.com/jpt/barlow) | placas antigas |
| `RobotoCondensed-Variable.ttf` | [Roboto Condensed](https://github.com/googlefonts/roboto-flex) | ambos (pool compartilhado) |

Regras de descoberta (`placa_synth/fonts.py`):
- `mercosul*.ttf/.otf` → só Mercosul; `legacy*.ttf/.otf` → só antigas; qualquer outro → ambos (somado às específicas do formato).
- Se este diretório tiver fontes, as do sistema **não** são usadas (resultado igual em qualquer máquina).
- Sem nenhuma fonte aqui, usa fontes do sistema (Bahnschrift/Arial Bold no Windows, DejaVu Sans Bold no Linux).

Para melhorar o realismo, adicione clones licenciados da FE-Schrift (Mercosul) e da "Mandatory" (antigas). **Verifique a licença antes de incluir** — fontes do sistema operacional e a FE-Schrift original não são redistribuíveis.
