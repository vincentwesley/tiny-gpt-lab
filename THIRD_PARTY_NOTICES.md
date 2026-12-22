# Third-party notices

Every third-party asset in this repository (code, fonts, texts), with author, licence and source.

Bundled fonts (`src/fonts/`), all under the SIL Open Font License 1.1, full text in `src/fonts/OFL.txt`:
- Space Grotesk
- Inter
- Silkscreen
- JetBrains Mono

| Item | Author | Licence | Source | Where it is used |
|------|--------|---------|--------|------------------|
| llm.c (structure of the GPT-2 forward and backward passes, adapted and rewritten in TypeScript) | Andrej Karpathy | MIT (text below) | https://github.com/karpathy/llm.c | `src/model/layers.ts`, `src/model/gpt.ts` |
| Tiny Shakespeare (`input.txt`, about 1.1 MB of Shakespeare's plays) | Collected by Andrej Karpathy | Shakespeare's plays are public domain; the char-rnn repository is MIT | https://github.com/karpathy/char-rnn (`data/tinyshakespeare/input.txt`) | `public/texts/shakespeare.txt` (unchanged) |
| `names.txt` (32,033 baby names) | Andrej Karpathy, from US Social Security Administration baby name data | MIT (makemore repository); the SSA data is US government public data | https://github.com/karpathy/makemore | `public/texts/names.txt` (unchanged) |
| motion | Motion contributors | MIT | https://github.com/motiondivision/motion | npm dependency (house style animations) |

SHA-256 of the bundled texts, so you can check they match the sources:
- `public/texts/shakespeare.txt`: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`
- `public/texts/names.txt`: `0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d`

## llm.c licence

```
MIT License

Copyright (c) 2024 Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
