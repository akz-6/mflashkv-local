# mflashkv-local

Implementação em C++20 e CUDA (Driver API) para PC doméstico da ideia de pré-busca de KV-Cache em SSD com antecipação de 2 camadas (*2-layer lookahead*), originalmente proposta pela equipe chinesa da **MiniMax-AI** no projeto [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) ([arXiv:2612.09588](https://arxiv.org/abs/2612.09588)) em conjunto com a atenção esparsa [MSA2](https://arxiv.org/abs/2612.07395).

Todo o mérito da concepção original (pré-buscar blocos de KV-Cache do NVMe duas camadas antes da camada de atenção precisar deles, ocultando a latência do disco atrás do cálculo da GPU) é dos pesquisadores da **MiniMax-AI**. Este repositório é uma adaptação independente feita do zero para rodar em desktop comum com Windows 11, GPU doméstica de 8 GB e SSD NVMe particionado em NTFS.

---

## O problema de rodar o projeto original em um PC normal

O MFlashKV original foi projetado para servidor de datacenter, com quatro exigências que travam qualquer máquina doméstica:

1. **GPU NVIDIA Hopper (`sm_90+`)** com GPUDirect Storage e RDMA via DOCA. Uma placa Turing (`sm_75`, como a RTX 2060 Super) ou Ampere comum não tem esse caminho de hardware.
2. **Acesso cru ao SSD (LBA 0) via módulo de kernel Linux**, o que sobrescreve a tabela de partições do disco. No seu PC de uso diário isso significa perder o Windows e seus arquivos.
3. **Retreinamento de ~420 bilhões de tokens** para alinhar o modelo com a previsão aproximada das camadas futuras sem perda de acurácia.
4. **Assunção de SSD enterprise de alta durabilidade**, sem controle rígido de desgaste (TBW) para unidades NVMe de 256 GB ou 512 GB.

O `mflashkv-local` substitui essas quatro peças por alternativas seguras em espaço de usuário no Windows 11. O disco continua intacto, não existe módulo de kernel e os pesos do modelo não precisam ser retreinados.

---

## O que mudou e o que entrou no upgrade (v2.0)

Em vez de mexer em partição crua ou exigir placa de servidor, o motor foi organizado em cinco bibliotecas C++20 independentes (`mflash_io`, `mflash_kv`, `mflash_cuda_pipe`, `mflash_prefetch` e `mflash_runtime`):

- **I/O assíncrono em arquivo NTFS comum (`mflash_io`)**: usa a API nativa **Windows 11 IoRing** (`ioringapi.h`) com **BypassIO** (`FSCTL_MANAGE_BYPASS_IO`) sobre arquivos comuns alinhados em 4 KiB (`FILE_FLAG_NO_BUFFERING`). Na versão 2.0, entrou o modo `open_read_only_external`, que registra a própria memória pinned do CUDA diretamente no anel do IoRing. Os bytes saem do NVMe direto para o buffer de DMA da GPU, com zero cópia extra na CPU.
- **Pipeline assíncrono de 3 estágios para GPUs domésticas (`mflash_cuda_pipe`)**: carrega `nvcuda.dll` dinamicamente (sem depender do CUDA Toolkit completo instalado) e separa o fluxo em leitura NVMe -> buffer pinned na RAM -> cópia H2D assíncrona em *Copy Stream* para um *Triple Buffer* na VRAM sincronizado por `CUevent`. Também inclui sonda de limite WDDM para `cuMemHostAlloc` e medição comparativa entre estágio síncrono e sobreposto.
- **Agendador de Lookahead de 2 camadas + Leituras Corretivas (`mflash_prefetch`)**: `TwoLayerLookaheadScheduler` projeta a query da camada `L` a partir do estado oculto em `L-2` (MLP em AVX2/FMA rodando em ~49 µs na CPU), pontua resumos comprimidos dos blocos de KV com sobreamostragem leve (`96` candidatos para `top-77`) e dispara o IoRing em paralelo. Quando a execução chega em `L`, `reconcile_exact` compara o conjunto exato contra o que já chegou do SSD e busca apenas os blocos faltantes. Com isso a atenção continua 100% exata, sem os 420B tokens de retreinamento. Também traz pré-buscador determinístico para tabelas Engram/PLE (`EngramPrefetcher`) e preditor de especialistas MoE (`SpecPrefetchAdapter`).
- **Cache em camadas, proteção de vida útil do SSD e verificação CRC32 (`mflash_kv`)**: combina `ClassLRUCache` (8 classes de promoção com decaimento por meia-vida) + filtro de admissão `TinyLFU` + política `GandalfAdmission`, que descarta estados transitórios de camadas lineares (GDN), bloqueia blocos de baixa atenção e impõe teto diário de escrita em GB/dia baseado no TBW do SSD. O upgrade v2.0 adicionou verificação `CRC32` por bloco na releitura, escrita coalescida de 256 KiB com handle persistente e invalidação reversa automática quando o pool circular dá a volta (*ring wrap-around*), evitando corrupção silenciosa.
- **Leitor GGUF v3 com separação automática de Trunk, MoE e Engram (`mflash_gguf`, `mflash_runtime`)**: lê o cabeçalho real de qualquer modelo `.gguf`, separa o que fica residente em VRAM (trunk), o que é peso de especialista MoE e o que é tabela Engram/PLE (`per_layer_token_embd`), e mede a banda real de streaming direto do arquivo do modelo no SSD.

Um detalhe curioso que apareceu nos testes: em arquiteturas híbridas 3:1 (como Qwen4, com 3 camadas Gated DeltaNet para 1 de atenção esparsa), tentamos antecipar 3 camadas (`d=3`) em vez de 2 (`d=2`). Na prática, como `d=2` já cobre o tempo de leitura de 77 páginas 4K no NVMe (~1,07 ms), antecipar 3 camadas só aumentou o desvio da query prevista (`Recall` caiu de 86,3% para 82,0%) e forçou mais leituras corretivas síncronas. O ponto de 2 camadas da ideia original ganhou no cronômetro.

---

## Benchmarks reais medidos em PC doméstico

Todos os números abaixo foram coletados diretamente com os binários em `Release` na seguinte máquina:

- **GPU:** NVIDIA GeForce RTX 2060 Super 8 GB (`sm_75`, Turing)
- **CPU:** AMD Ryzen 5 5500 (6C/12T, AVX2)
- **RAM:** 24 GB DDR4 (teto real de memória pinned medido sob WDDM: `11,00 GiB`)
- **Armazenamento:** SSD NVMe consumer em partição NTFS (Windows 11 Pro)

| Teste / Binário | Métrica medida | Resultado |
| :--- | :--- | :--- |
| `mflash_tests` (`ctest`) | Suíte unitária e de integração (CRC32, TinyLFU, Gandalf TBW, wrap-around, IoRing zero-copy, Lookahead `d=2`, parser GGUF v3, CUDA) | **394 / 394 passaram (0 falhas)** |
| `mflash_bench` | Leitura aleatória 4 KiB (QD=77, rajada QSA) via Windows 11 IoRing + BypassIO | **72.705 IOPS (284,0 MB/s)**, P50 = `1,03 ms` |
| `mflash_bench` | Leitura de pacote contíguo de especialista (1,76 MiB) | **1.313,6 MB/s (1,28 GB/s)**, `1,31 ms/expert` |
| `mflash_kv_test` | Redução de escrita no SSD (Gandalf sobre fluxo 3:1 GDN/QSA) | **79,72% menos escrita** (`3,17 MiB` vs `15,63 MiB`) |
| `mflash_kv_test` | Hit rate ClassLRU + TinyLFU e integridade CRC32 | **91,25% hit rate**, `0,18 ms/camada`, **32/32 CRC32 OK** |
| `mflash_pipe_bench` | IoRing Zero-Copy direto em CUDA Pinned RAM (`cuMemHostAlloc`) | **ATIVO (0 memcpy na CPU)**, `BypassIO=ATIVO` |
| `mflash_pipe_bench` | Banda PCIe 3.0 x16 H2D (Pinned -> VRAM) | **12,27 GiB/s** |
| `mflash_pipe_bench` | Estágio síncrono vs. Pipeline 3 estágios sobreposto (`1,76 MiB`) | `2,79 ms` -> **`1,37 ms/camada` (2,04x speedup)** |
| `mflash_e2e_sim` | 40 camadas sem lookahead (`d=0`) vs. Lookahead `d=2` + corretivas | `37,00 ms/tok` (`27,03 tok/s`) -> **`31,15 ms/tok` (`32,10 tok/s`, 1,19x)**, stall reduzido para `2,70 ms/tok`, `Recall=86,31%` |
| `mflash_e2e_sim` | Overhead dos MLPs de previsão em AVX2 na CPU | `GDN_LA`: **49,4 µs** / `SpecPrefetch`: **21,5 µs** |
| `mflash_gguf_stream` | Streaming real sobre modelo GGUF `24,61 GiB` (912 tensores: `1,96 GiB` trunk, `11,91 GiB` MoE, `10,73 GiB` Engram) | **1,19 GiB/s** (`1,41 ms/slice`, `BypassIO=ATIVO`) |

---

## Requisitos

- **Sistema operacional:** Windows 11 (22H2 ou superior, necessário para `IoRing` v2+ e `BypassIO`).
- **Compilador:** Visual Studio 2022 ou Build Tools for Visual Studio 2022 com suporte a C++20 (MSVC) e Windows 11 SDK (`10.0.22621` ou superior).
- **CMake:** versão `3.20` ou mais nova.
- **CPU:** processador x86_64 com AVX2.
- **GPU (opcional para testes de I/O/KV, obrigatória para `mflash_pipe_bench`):** placa NVIDIA com driver instalado (`nvcuda.dll` no sistema). Não precisa instalar o CUDA Toolkit.

---

## Como baixar e compilar

### 1. Clonar o repositório

```powershell
git clone https://github.com/akz-6/mflashkv-local.git
cd mflashkv-local
```

### 2. Configurar e compilar em Release

```powershell
cmake -S . -B build
cmake --build build --config Release
```

Os executáveis ficam em `build\Release\`.

### 3. Rodar os testes automatizados

```powershell
ctest --test-dir build -C Release --output-on-failure --verbose
```

Se tudo estiver certo no seu ambiente, o `mflash_tests` encerra com `Passed: 394 | Failed: 0`. (Em máquinas sem driver NVIDIA, o teste CUDA é pulado automaticamente e os demais continuam rodando.)

---

## Tutorial de uso dos binários

Todos os benchmarks criam arquivos temporários automaticamente na pasta temporária do sistema (`%TEMP%`) e removem tudo ao finalizar. Nenhum comando toca em disco cru ou partição.

### Testar seu SSD NVMe (IOPS 4K, escrita coalescida e pacotes MoE)

```powershell
.\build\Release\mflash_bench.exe
```

Para testar em outro drive (por exemplo, um segundo NVMe em `D:` ou `E:`) com 1024 MiB:

```powershell
.\build\Release\mflash_bench.exe D:\teste_mflash.bin 1024
```

### Testar o KV-Store (Gandalf TBW, ClassLRU + TinyLFU e CRC32)

```powershell
.\build\Release\mflash_kv_test.exe
```

Aceita caminho e tamanho opcional em MiB: `mflash_kv_test.exe D:\pool.mflk 512`.

### Testar o pipeline NVMe -> CUDA Pinned Zero-Copy -> VRAM

```powershell
.\build\Release\mflash_pipe_bench.exe
```

Mede o teto real de memória pinned que o Windows WDDM libera na sua máquina, verifica se o zero-copy do IoRing entrou em ação e compara o tempo por camada com e sem sobreposição de 3 estágios.

### Rodar o simulador End-to-End (d=0 vs. d=2 vs. d=3 + leituras corretivas)

```powershell
.\build\Release\mflash_e2e_sim.exe
```

Para rodar com mais tokens (ex.: 50 tokens):

```powershell
.\build\Release\mflash_e2e_sim.exe D:\e2e_tmp.mflk 50
```

### Inspecionar qualquer modelo GGUF e medir streaming real do disco

Ver a divisão exata entre Trunk (VRAM), MoE Experts e tabela Engram/PLE de um arquivo `.gguf`:

```powershell
.\build\Release\mflash_pack.exe inspect C:\caminho\do\seu-modelo.gguf
```

Pré-alocar um container contíguo alinhado em 4 KiB (ex.: 4 GiB) para cache persistente:

```powershell
.\build\Release\mflash_pack.exe prealloc D:\kv_pool.mflk 4096
```

Medir a taxa real de leitura dos tensores MoE/Engram direto do arquivo `.gguf` via IoRing + BypassIO:

```powershell
.\build\Release\mflash_gguf_stream.exe C:\caminho\do\seu-modelo.gguf
```

---

## Estrutura do repositório

```text
mflashkv-local/
├── CMakeLists.txt
├── LICENSE
├── README.md
├── include/
│   ├── mflash_io.hpp          # Abstração Windows 11 IoRing + BypassIO + buffer externo zero-copy
│   ├── mflash_kv.hpp          # ClassLRU, TinyLFU, Gandalf TBW guard, CRC32 e pool circular
│   ├── mflash_cuda_pipe.hpp   # Pipeline 3 estágios via CUDA Driver API (nvcuda.dll)
│   ├── mflash_prefetch.hpp    # Engram, GDN lookahead, SpecPrefetch e agendador d=2 com reconciliação
│   ├── mflash_gguf.hpp        # Parser de cabeçalho GGUF v3
│   └── mflash_runtime.hpp     # Streaming real de tensores MoE/Engram sobre arquivos GGUF
└── src/
    ├── mflash_io_win.cpp
    ├── mflash_kv.cpp
    ├── mflash_cuda_pipe.cpp
    ├── mflash_prefetch.cpp
    ├── mflash_gguf.cpp
    ├── mflash_runtime.cpp
    ├── mflash_bench.cpp
    ├── mflash_kv_test.cpp
    ├── mflash_pipe_bench.cpp
    ├── mflash_e2e_sim.cpp
    ├── mflash_pack.cpp
    ├── mflash_gguf_stream.cpp
    └── mflash_tests.cpp
```

---

## Limitações conhecidas

- **Apenas Windows 11 por enquanto:** o backend de I/O usa `ioringapi.h` nativo do Windows. Uma porta para Linux exigiria um backend equivalente em `io_uring` (`liburing`) implementando a mesma interface `MFlashIO`.
- **Motor standalone (ainda fora do `llama.cpp`):** os binários validam os quatro pilares isoladamente e em conjunto (incluindo leitura real de arquivos `.gguf` e transferência real para a VRAM), mas a integração direta como backend plugável dentro do `llama-server` é uma etapa separada.
- **BypassIO depende de filtros de sistema de arquivos:** se algum antivírus ou filtro de disco de terceiros estiver anexado ao volume NTFS, o Windows desativa o `BypassIO` e o código cai automaticamente para `IoRing` padrão (`FALLBACK_IORING`), sem quebrar a execução.

---

## Créditos e referências

- **Projeto original (equipe chinesa MiniMax-AI):** [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) — *MFlashKV: High-Performance SSD-Backed KV Cache Engine* ([arXiv:2612.09588](https://arxiv.org/abs/2612.09588)).
- **Atenção esparsa de referência:** *MSA2* ([arXiv:2612.07395](https://arxiv.org/abs/2612.07395)).

Licenciado sob a [MIT License](LICENSE).
