# Third-party code

`spoofgen/copying.py` reproduces `compute_alpha_precision` from vanderschaarlab/evaluating-generative-models
(`metrics/evaluation.py`; fork of ahmedmalaa/evaluating-generative-models), used only for the authenticity score.
That repository is distributed under the MIT License; its `LICENSE.txt` reads (verbatim, including the copyright line as
published there):

```
MIT License

Copyright (c) [year] [fullname]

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

External tools used but not included: FLARE (Pan et al., 2025), NIST NBIS 5.0.0, junyanz/pytorch-CycleGAN-and-pix2pix,
the released weights of Abbas et al., SourceAFIS, torch-fidelity, pytorch-fid, prdc. Each keeps its own licence.

`tools/sourceafis` builds a small runner around SourceAFIS for Java 3.18.1 (com.machinezoo.sourceafis:sourceafis,
https://sourceafis.machinezoo.com, Apache License 2.0), with Jackson 2.18.3 (Apache License 2.0) and SLF4J 2.0.17 (MIT
License). These libraries are downloaded by Maven when the runner is built; none of their code is included here.
