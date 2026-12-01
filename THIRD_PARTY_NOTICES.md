# Third-party notices

Fiore-lab's own files are under the Apache License 2.0 (`LICENSE`, `NOTICE`). The parts below are other people's work
and keep their own licenses.

## In the package: M PLUS 1 Code (font)

`k31_panel.html` embeds a subset of the font M PLUS 1 Code (only the characters the page draws).
Copyright 2021 The M+ FONTS Project Authors (https://github.com/coz-m/MPLUS_FONTS). It is under the SIL Open Font
License, Version 1.1; the full text is at the end of this file.

## Fetched by the install, not in the package

The package holds no other third-party software. `k31-bootstrap.sh` (through `k31-install.sh assemble`) builds the
runtime `k31-runtime:r3` on your head from the sources below (the recipe: `runtime_dockerfile` in `k31-install.sh`) and
puts Fiore-lab's files over it. Fiore-lab does not redistribute these parts: you get them from their publishers, and
their licenses apply to you as you install them. The image then holds their texts: `/NGC-DL-CONTAINER-LICENSE`,
`/usr/share/doc/<package>/copyright` and the Python packages' `*.dist-info/`.

| part | from | version | license |
|---|---|---|---|
| NVIDIA's CUDA base image (Ubuntu 24.04, the CUDA 13.0.1 base) | Docker Hub `nvidia/cuda:13.0.1-base-ubuntu24.04`, pinned by digest | 13.0.1 | NVIDIA Deep Learning Container License (`/NGC-DL-CONTAINER-LICENSE`); its Ubuntu packages their own |
| the CUDA runtime (`cuda-cudart-13-0`), cuBLAS (`libcublas-13-0`) | NVIDIA's CUDA repository for Ubuntu 24.04 | 13.0.96, 13.1.1.3 | NVIDIA CUDA Toolkit End User License Agreement |
| rdma-core (`libibverbs1`, `ibverbs-providers`), libnl, Python 3.12, pip, openssh-client, curl, iputils-ping, ca-certificates | the Ubuntu 24.04 archive | Ubuntu 24.04 | each package's own (`/usr/share/doc/<package>/copyright`) |
| NCCL (`nvidia-nccl-cu13`) | PyPI | 2.30.7 | BSD-3-Clause |
| transformers, tokenizers, huggingface_hub, hf-xet, safetensors, requests | PyPI | 5.15.1, 0.22.2, 1.28.0, 1.8.0, 0.8.0, 2.34.2 | Apache-2.0 |
| regex | PyPI | 2026.7.19 | Apache-2.0 AND CNRI-Python |
| packaging | PyPI | 26.3 | Apache-2.0 OR BSD-2-Clause |
| tiktoken, PyYAML, pydantic, pydantic_core | PyPI | 0.14.0, 6.0.4, 2.14.4, 2.50.5 | MIT |
| anyio, h11, filelock, charset-normalizer, urllib3 | PyPI | 4.16.0, 0.16.0, 4.3.0, 3.5.2, 2.8.0 | MIT |
| rich, typer, markdown-it-py, mdurl | PyPI | 15.0.0, 0.29.2, 4.3.0, 0.1.2 | MIT |
| annotated-doc, annotated-types, typing-inspection | PyPI | 0.0.7, 0.8.0, 0.4.5 | MIT |
| numpy, Jinja2, MarkupSafe, click, fsspec, httpcore, httpx, idna | PyPI | 2.2.6, 3.1.6, 3.0.4, 8.5.1, 2026.9.0, 1.0.9, 0.28.1, 3.20 | BSD-3-Clause |
| Pygments | PyPI | 2.21.0 | BSD-2-Clause |
| tqdm | PyPI | 4.70.1 | MPL-2.0 AND MIT |
| certifi | PyPI | 2026.11.20 | MPL-2.0 |
| shellingham | PyPI | 1.5.4 | ISC |
| typing_extensions | PyPI | 4.16.0 | PSF-2.0 |
| the registry's image (CNCF Distribution, https://github.com/distribution/distribution) | Docker Hub `registry:2.8.3` | 2.8.3 | Apache-2.0; its Alpine packages their own |

The engine and the Pendant daemon load the CUDA runtime, cuBLAS, NCCL and libibverbs at run time. The front loads the
model's own tokenizer and chat encoding from the model's folder (Moonshot AI, under the Kimi K3.1-Pro License); they are
not in the package either.

## The weights, not in the package

The model ([moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)), the DSpark draft model
([Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)) and Fiore-lab's EXL3 weights made
from the model (fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit, fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit) come from
Hugging Face, each with the Kimi K3.1-Pro License (Moonshot AI) in its `LICENSE`.

## SIL Open Font License 1.1 (M PLUS 1 Code)

```
Copyright 2021 The M+ FONTS Project Authors (https://github.com/coz-m/MPLUS_FONTS)

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
https://scripts.sil.org/OFL


-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded, 
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```
