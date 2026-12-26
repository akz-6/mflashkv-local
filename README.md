# mflashkv-local

Implementação em C++20 e CUDA (Driver API) para PC doméstico da pré-busca de KV-Cache em SSD com antecipação de 2 camadas (*2-layer lookahead*), originalmente proposta pela equipe chinesa da **MiniMax-AI** no projeto [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) ([arXiv:2612.09588](https://arxiv.org/abs/2612.09588)) em conjunto com a atenção esparsa [MSA2](https://arxiv.org/abs/2612.07395).

Todo o crédito pela ideia original (buscar blocos de KV-Cache no NVMe duas camadas antes da atenção precisar deles, escondendo a latência do disco atrás do cálculo da GPU) é dos pesquisadores da **MiniMax-AI**. Este repositório é uma adaptação independente feita do zero para Windows 11, GPU doméstica de 8 GB e SSD NVMe particionado em NTFS.

---

## Por que o projeto original não roda em PC normal

O MFlashKV de datacenter depende de quatro requisitos que barram máquinas domésticas:

1. **GPU NVIDIA Hopper (`sm_90+`)** com GPUDirect Storage e RDMA via DOCA. Placas Turing (`sm_75`, como a RTX 2060 Super) ou Ampere comuns não têm esse suporte.
2. **Acesso cru ao SSD (LBA 0) via módulo de kernel Linux**, o que apaga a tabela de partições do disco. Em um PC de uso diário isso destrói o sistema e os arquivos.
3. **Retreinamento de ~420 bilhões de tokens** para ajustar o modelo à previsão aproximada das camadas futuras sem queda de acurácia.
4. **SSD enterprise de alta resistência**, sem controle de desgaste (TBW) pensado para unidades NVMe domésticas de 256 GB ou 512 GB.

O `mflashkv-local` troca essas quatro peças por alternativas seguras em espaço de usuário no Windows 11. O disco continua intacto, não existe driver de kernel e os pesos do modelo não precisam ser retreinados.

---

## O que mudou e o que entrou no upgrade (v2.0)

O motor está dividido em cinco bibliotecas C++20 (`mflash_io`, `mflash_kv`, `mflash_cuda_pipe`, `mflash_prefetch` e `mflash_gguf`):

- **I/O assíncrono em arquivo NTFS comum (`mflash_io`)**: usa **Windows 11 IoRing** (`ioringapi.h`) com **BypassIO** (`FSCTL_MANAGE_BYPASS_IO`) sobre arquivos comuns alinhados em 4 KiB (`FILE_FLAG_NO_BUFFERING`). Na v2.0 entrou `open_read_only_external`, registrando a memória pinned do CUDA direto no anel do IoRing para transferir do NVMe para o buffer de DMA da GPU sem cópia extra na CPU.
- **Pipeline assíncrono de 3 estágios (`mflash_cuda_pipe`)**: carrega `nvcuda.dll` dinamicamente (dispensa o CUDA Toolkit completo) e separa o fluxo em leitura NVMe -> buffer pinned -> cópia H2D assíncrona em *Copy Stream* para um *Triple Buffer* na VRAM sincronizado por `CUevent`. Também mede o limite real de memória pinned liberado pelo Windows WDDM.
- **Lookahead de 2 camadas + Leituras Corretivas (`mflash_prefetch`)**: `TwoLayerLookaheadScheduler` projeta a query da camada `L` a partir do estado oculto em `L-2` (MLP em AVX2/FMA rodando em ~43 µs na CPU), pontua resumos comprimidos dos blocos de KV com sobreamostragem (`96` candidatos para `top-77`) e dispara o IoRing em paralelo. Ao chegar em `L`, `reconcile_exact` confere o conjunto exato contra o que já veio do disco e lê apenas os blocos faltantes, mantendo 100% de exatidão na atenção sem retreinamento. Inclui ainda `EngramPrefetcher` e `SpecPrefetchAdapter`.
- **Cache em classes, proteção de TBW e verificação CRC32 (`mflash_kv`)**: junta `ClassLRUCache` (8 classes com decaimento por meia-vida), filtro `TinyLFU` e política `GandalfAdmission`, que descarta estados transitórios de camadas lineares (GDN), barra blocos de baixa atenção e aplica teto diário de escrita baseado no TBW do SSD. A v2.0 trouxe CRC32 com tabela `constexpr` em tempo de compilação, staging direto no buffer alinhado de 256 KiB (sem buffer intermediário nem `memcpy` extra) e invalidação reversa automática quando o pool circular dá a volta (*ring wrap-around*).
- **Leitor e streaming GGUF v3 (`mflash_gguf`)**: faz o parse do cabeçalho real de qualquer `.gguf`, classifica automaticamente os tensores em Trunk (VRAM), MoE Experts e tabela Engram/PLE (`per_layer_token_embd`), e mede a banda real de leitura direto do arquivo do modelo no SSD.

Um achado prático dos benchmarks: quando o NVMe está frio (~1,07 ms por rajada de 77 blocos 4K), antecipar 2 camadas (`d=2`, janela de `1,30 ms`) bate 3 camadas (`d=3`), porque `d=3` acumula mais desvio na query prevista (`Recall` cai de 86,3% para 82,0%) e gera mais leituras corretivas. Já quando o SSD está mais carregado e a rajada passa de `1,3 ms`, `d=3` assume a frente (`1,33x` contra `1,12x` no simulador).

---

## Benchmarks reais medidos em PC doméstico

Números coletados diretamente com os binários em `Release`:

- **GPU:** NVIDIA GeForce RTX 2060 Super 8 GB (`sm_75`, Turing)
- **CPU:** AMD Ryzen 5 5500 (6C/12T, AVX2)
- **RAM:** 24 GB DDR4 (teto real de pinned RAM sob WDDM: `11,00 GiB`)
- **Disco:** SSD NVMe consumer em NTFS (Windows 11 Pro)

| Binário | Métrica | Resultado medido |
| :--- | :--- | :--- |
| `mflash_tests` (`ctest`) | Suíte unitária e de integração (CRC32, TinyLFU, Gandalf TBW, wrap-around, IoRing zero-copy, Lookahead `d=2`, parser/classificador GGUF v3, CUDA) | **396 / 396 passaram (0 falhas)** |
| `mflash_bench` | Leitura aleatória 4 KiB (QD=77) via Windows 11 IoRing + BypassIO | **72.705 IOPS (284,0 MB/s)**, P50 = `1,03 ms` |
| `mflash_bench` | Pacote contíguo de especialista (1,76 MiB) | **1.313,6 MB/s (1,28 GB/s)**, `1,31 ms/expert` |
| `mflash_kv_test` | Redução de escrita no SSD (Gandalf em fluxo 3:1 GDN/QSA) | **79,72% menos escrita** (`3,17 MiB` vs `15,63 MiB`) |
| `mflash_kv_test` | Hit rate ClassLRU + TinyLFU e integridade CRC32 | **91,25% hit rate**, `0,18–0,21 ms/camada`, **32/32 CRC32 OK** |
| `mflash_pipe_bench` | IoRing Zero-Copy direto em CUDA Pinned RAM (`cuMemHostAlloc`) | **ATIVO (0 memcpy na CPU)**, `BypassIO=ATIVO` |
| `mflash_pipe_bench` | Banda PCIe 3.0 x16 H2D (Pinned -> VRAM) | **12,15–12,27 GiB/s** |
| `mflash_pipe_bench` | Estágio síncrono vs. Pipeline 3 estágios sobreposto (`1,76 MiB`) | `2,79 ms` -> **`1,37 ms/camada` (2,04x speedup)** |
| `mflash_e2e_sim` | 40 camadas sem lookahead (`d=0`) vs. `d=2` / `d=3` com corretivas | **1,19x** (`d=2` em NVMe frio, stall `2,70 ms/tok`) / **1,33x** (`d=3` sob carga, stall `4,77 ms/tok`) |
| `mflash_e2e_sim` | Overhead dos MLPs de previsão em AVX2 na CPU | `GDN_LA`: **43,3 µs** / `SpecPrefetch`: **19,7 µs** |
| `mflash_pack stream` | Streaming real sobre modelo GGUF `24,61 GiB` (912 tensores: `1,96 GiB` trunk, `11,91 GiB` MoE, `10,73 GiB` Engram) | **1,17–1,19 GiB/s** (`1,41–1,44 ms/slice`, `BypassIO=ATIVO`) |

---

## Requisitos

- **Windows 11** (22H2 ou superior, para `IoRing` v2+ e `BypassIO`)
- **Visual Studio 2022/2026** (ou Build Tools com MSVC C++20 e Windows 11 SDK `10.0.22621+`)
- **CMake 3.20+**
- **CPU x86_64 com AVX2**
- **GPU NVIDIA com driver instalado** (`nvcuda.dll`, sem precisar instalar o CUDA Toolkit) para `mflash_pipe_bench`

---

## Como baixar e compilar

```powershell
git clone https://github.com/akz-6/mflashkv-local.git
cd mflashkv-local

cmake -S . -B build
cmake --build build --config Release

ctest --test-dir build -C Release --output-on-failure --verbose
```

Os executáveis saem em `build\Release\`. Sem driver NVIDIA instalado, o teste CUDA dentro do `mflash_tests` é pulado automaticamente e os demais continuam passando (`396/396` com GPU NVIDIA).

---

## Como usar cada binário

Os benchmarks criam arquivos temporários em `%TEMP%` e apagam tudo ao encerrar. Nenhum comando acessa disco cru ou partição.

**SSD NVMe (IOPS 4K, escrita coalescida 256 KiB e pacotes 1,76 MiB):**

```powershell
.\build\Release\mflash_bench.exe
.\build\Release\mflash_bench.exe D:\teste_mflash.bin 1024
```

**KV-Store (Gandalf TBW, ClassLRU + TinyLFU e CRC32):**

```powershell
.\build\Release\mflash_kv_test.exe
.\build\Release\mflash_kv_test.exe D:\pool.mflk 512
```

**Pipeline NVMe -> CUDA Pinned Zero-Copy -> VRAM:**

```powershell
.\build\Release\mflash_pipe_bench.exe
```

**Simulador End-to-End (`d=0` vs. `d=2` vs. `d=3` + leituras corretivas):**

```powershell
.\build\Release\mflash_e2e_sim.exe
.\build\Release\mflash_e2e_sim.exe D:\e2e_tmp.mflk 50
```

**Ferramenta GGUF (inspeção de tensores, pré-alocação de pool e streaming real do SSD):**

```powershell
.\build\Release\mflash_pack.exe inspect C:\caminho\modelo.gguf
.\build\Release\mflash_pack.exe stream C:\caminho\modelo.gguf
.\build\Release\mflash_pack.exe prealloc D:\kv_pool.mflk 4096
```

---

## Estrutura do projeto

| Pasta / Arquivo | Papel |
| :--- | :--- |
| `include/` | Headers públicos C++20 (`mflash_io`, `mflash_kv`, `mflash_cuda_pipe`, `mflash_prefetch`, `mflash_gguf`) |
| `src/` | Implementação das cinco bibliotecas estáticas |
| `bench/` | Benchmarks e utilitários CLI (`mflash_bench`, `mflash_kv_test`, `mflash_pipe_bench`, `mflash_e2e_sim`, `mflash_pack`) |
| `tests/` | Suíte automatizada `mflash_tests` registrada no CTest |
| `CMakeLists.txt` | Configuração de build CMake + CTest |

---

## Limitações atuais

- **Apenas Windows 11:** a camada de I/O usa `ioringapi.h`. Para Linux, falta implementar a mesma interface `MFlashIO` sobre `io_uring` (`liburing`).
- **Motor standalone:** os binários testam os quatro pilares em hardware real (incluindo streaming de `.gguf` e transferência para a VRAM), mas ainda não estão plugados dentro do `llama-server`.
- **BypassIO e filtros de disco:** antivírus ou filtros de sistema de arquivos anexados ao volume NTFS podem fazer o Windows desativar o `BypassIO`; nesse caso o código cai para `IoRing` padrão (`FALLBACK_IORING`) sem erro.

---

## Créditos e licença

- **Projeto original (equipe chinesa MiniMax-AI):** [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) — *MFlashKV: High-Performance SSD-Backed KV Cache Engine* ([arXiv:2612.09588](https://arxiv.org/abs/2612.09588)).
- **Atenção esparsa de referência:** *MSA2* ([arXiv:2612.07395](https://arxiv.org/abs/2612.07395)).

Distribuído sob a [MIT License](LICENSE).
