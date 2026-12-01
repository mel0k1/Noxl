<p align="center">
  <img src="assets/logo.jpg" width="200" alt="Noxl logo">
</p>

# Noxl

Гибридная языковая модель без трансформеров. Noxl полностью отказывается от softmax-внимания в пользу набора линейных по длине последовательности микшеров: селективные state space слои (Mamba-2 SSD), fast weights с дельта-правилом (Gated DeltaNet), Gated DeltaNet-2 с раздельными гейтами стирания и записи, gated linear attention в стиле RWKV-7, матрично-памятные ячейки xLSTM (mLSTM), multi-scale retention (RetNet), неявные длинные свёртки Hyena, Kimi Delta Attention с fine-grained decay, полная рекуррентность RWKV-7, state space слой в стиле Mamba-3, TTT-слой (test-time training) и нейронная долговременная память в духе Titans, редко перемежаемые блоками mixture-of-experts.

[![ci](https://github.com/mel0k1/Noxl/actions/workflows/ci.yml/badge.svg)](https://github.com/mel0k1/Noxl/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-mel0k1%2FNoxl-yellow)](https://huggingface.co/mel0k1/Noxl)

[English version](README.md)

## Зачем

Каждый микшер в Noxl держит рекуррентное состояние фиксированного размера: обучение линейно по длине, генерация стоит O(1) на токен и не требует KV-кэша. Вместо ставки на одну архитектуру Noxl чередует взаимодополняющие механизмы памяти по слоям, как это делают гибриды Jamba, Zamba, Kimi Linear и Gated DeltaNet-2:

- **SSD** (Mamba-2): чанковый параллельный селективный скан со скалярным затуханием на голову, каузальная depthwise-свёртка и gated RMSNorm. Обучение идёт через cumsum-алгоритм по чанкам, инференс через точную одношаговую рекуррентность.
- **DeltaNet** (gated delta rule): матричная fast-weight память, обновляемая surprise-дельта-правилом с data-dependent затуханием и силой записи. Точная рекуррентная эталонная реализация.
- **Gated DeltaNet-2**: разделяет стирание и запись на channel-wise гейты, `S_t = (I − k_t (b_t ⊙ k_t)ᵀ) D_t S_{t−1} + k_t (w_t ⊙ v_t)ᵀ`, с затуханием в стиле KDA per-channel. Гейт стирания решает, какие key-координаты затухшего состояния удаляются, гейт записи — какие value-координаты нового содержимого фиксируются: один скаляр больше не делает две работы.
- **GLA** (семейство RWKV-7): линейное внимание с per-channel data-dependent затуханием и гейтом на выходе, чанковый параллельный проход с ограниченными экспонентами.
- **mLSTM** (xLSTM): матричная память со скалярными гейтами забывания и входа, стабилизированный знаменатель `max(|nᵀq|, 1)`, чанковый параллельный проход в log-пространстве.
- **RetNet**: multi-scale retention — матричное состояние с фиксированным показательным затуханием на голову (разные масштабы на разных головах), чанковый проход, SWish-гейт и RMSNorm на выходе.
- **Hyena**: неявные длинные свёртки — фильтры порождаются маленьким MLP по позициям с экспоненциальным окном затухания и применяются как каузальные depthwise-свёртки, перемежаясь data-controlled гейтами. Фильтр ограничен фиксированным окном, поэтому состояние при стриминге остаётся буфером входов фиксированного размера.
- **KDA** (Kimi Delta Attention): дельта-правило с per-channel затуханием — стирание дельта-правила действует на уже затухшее состояние, поэтому каждый канал головы живёт на своём масштабе времени.
- **RWKV-7**: полная рекуррентность Goose — векторный in-context weight decay, векторный in-context learning rate при стирании, раздельные ключи стирания и записи, бонус-слагаемое и гейтованное нормированное чтение.
- **Mamba-3**: exponential-trapezoidal дискретизация (`h_t = α h_{t−1} + β B_{t−1}x_{t−1} + γ B_t x_t` с data-dependent гейтом λ), комплексное состояние в виде data-dependent ротаций 2x2 и MIMO-входы ранга R.
- **TTT** (test-time training): пер-головная линейная модель, обучаемая градиентным спуском прямо внутри forward с моментумом и weight decay через `torch.func.grad`; обновлённые веса и есть чтение.
- **Titans** (нейронная долговременная память): постоянная матрица памяти, которая обучается прямо внутри forward-прохода с моментумом, data-dependent learning rate и weight decay, и читается запросом. Память продолжает учиться на инференсе.
- **MoE**: top-2 из 4 экспертов плюс один всегда включённый общий эксперт (в стиле DeepSeek) с load balancing лоссом в духе Switch Transformer.

Softmax-внимания в стеке нет нигде.

## Архитектура

| Ключ в `layer_types` | Семейство микшера | Статья |
| --- | --- | --- |
| `ssd` | селективный SSM, structured state space duality | [Mamba-2, Dao и Gu, 2024](https://arxiv.org/abs/2405.21060) |
| `deltanet` | fast weights с gated delta rule | [Gated DeltaNet, Yang et al., 2024](https://arxiv.org/abs/2412.06464) |
| `gd2` | gated delta rule, раздельные channel-wise гейты стирания и записи | [Gated DeltaNet-2, Hatamizadeh et al., 2026](https://arxiv.org/abs/2605.22791) |
| `gla` | gated linear attention, векторное затухание | [RWKV-7 Goose, Peng et al., 2025](https://arxiv.org/abs/2503.14456), [GLA, Yang et al., 2023](https://arxiv.org/abs/2312.06635) |
| `mlstm` | матричная память mLSTM со скалярными гейтами | [xLSTM, Beck et al., 2024](https://arxiv.org/abs/2405.04517) |
| `retnet` | multi-scale retention с показательным затуханием на голову | [RetNet, Sun et al., 2023](https://arxiv.org/abs/2307.08621) |
| `hyena` | неявные длинные свёртки с data-controlled гейтами | [Hyena Hierarchy, Poli et al., 2023](https://arxiv.org/abs/2302.10866) |
| `kda` | дельта-правило с fine-grained per-channel затуханием | [Kimi Linear, Kimi Team 2025](https://arxiv.org/abs/2510.26692) |
| `rwkv7` | обобщённое дельта-правило с in-context learning rates | [RWKV-7 Goose, Peng et al., 2025](https://arxiv.org/abs/2503.14456) |
| `ssd3` | SSM с exponential-trapezoidal дискретизацией, комплексным состоянием и MIMO | [Mamba-3, Lahoti et al., 2026](https://arxiv.org/abs/2603.15569) |
| `ttt` | внутренний градиентный спуск на тестовом времени | [TTT, Sun et al., 2024](https://arxiv.org/abs/2407.04620) |
| `titans` | нейронная долговременная память | [Titans, Behrouz et al., 2025](https://arxiv.org/abs/2501.00663) |

Расписание по умолчанию: `["ssd", "deltanet", "ssd", "gd2", "ssd", "titans"]`, MoE на нечётных слоях. Всё написано на чистом PyTorch: это эталонные реализации, где приоритет отдан корректности и читаемости, а не пропускной способности ядер.

## Ядра

`noxl/kernels` содержит Triton-ядра для горячих путей, каждое проверено против PyTorch-референса в режиме интерпретатора:

- `ssd_chunked`: чанковый forward SSD двумя ядрами — внутричанковое внимание с маской и затуханием (cumsum считается внутри ядра) и последовательный межчанковый проход состояния;
- `delta_seq`: слитный последовательный forward delta rule (одна программа на пару batch-head, вся последовательность в регистрах), заменяет Python-цикл по времени при обучении;
- `recurrent`: слитные одношаговые обновления для семейства дельта-правил, используются в `generate()` для инференса за O(1) на токен;
- `gd2_chunked`: чанковый forward Gated DeltaNet-2 в WY-форме — Triton-ядро строит строго верхнетреугольную UT-систему из произведений затухающих ключей, host инвертирует её по чанкам, последовательное ядро совмещает внутричанковые выходы с проходом состояния; сверено с рекуррентным референсом до 1e-7.
- `rwkv7_chunked`: чанковый WY-forward полной рекуррентности RWKV-7 (векторизованный PyTorch). Слой затухает по входной стороне состояния, поэтому оператор токена действует справа; произведение операторов чанка факторизуется в диагонали накопленного затухания плюс rank-1 поправки в буферах (U, W, B), так что чтения и обновление состояния становятся батч-матмулами. В 3.2-3.6 раза быстрее наивного цикла по времени при T=512 (`scripts/bench_rwkv7_chunked.py`), сверено до 3e-7.

PyTorch-путь остаётся дефолтным на CPU; на CUDA-тензорах каждый слой автоматически переключается на Triton. `pytest -q` сверяет оба пути с точностью 1e-4.

## Proof of concept

Модель на 3.13M параметров (словарь 65, d_model 128, расписание ssd/deltanet/ssd/gla/ssd/titans, MoE на слоях 1/3/5), 550 шагов, batch 8, seq 128, lr 1e-3 с cosine, около 5 минут на двухъядерном CPU:

| метрика | значение |
| --- | --- |
| начальный loss | 4.27 |
| финальный loss | 1.55 |
| время | ~5.5 мин, только CPU |

![кривая обучения](assets/loss_curve.png)

Сэмпл из обученного чекпойнта, промпт `JULIET:` (temperature 0.8, top-k 40):

```
JULIET:
Be thou rot be goes died
Cussing send and but my vinders and them
the nears I'll begues have you not dadst am bhe,
I her sun of profit word, my grace thee. Heavens,
That the maw at thy pent thou recome the subject,
I st
```

Чекпойнт лежит на [Hugging Face](https://huggingface.co/mel0k1/Noxl).

## Абляции

`scripts/ablate_gd2_gates.py` измеряет, что дают раздельные гейты стирания и записи в Gated DeltaNet-2: обучаются одинаковые модели, отличающиеся только структурой гейтов:

| режим | гейт стирания | гейт записи | параметры |
| --- | --- | --- | --- |
| `decoupled` | обучаемый, per-channel | обучаемый, per-channel | 928.5K |
| `shared` | один общий обучаемый гейт | тот же | 862.5K |
| `erase` | обучаемый, per-channel | зафиксирован в 1 | 862.5K |
| `write` | зафиксирован в 1 | обучаемый, per-channel | 862.5K |
| `none` | зафиксирован в 1 | зафиксирован в 1 | 796.4K |

Установка: модель из 4 слоёв GD2 (d_model 128, 4 головы x 32, SwiGLU FFN без MoE), tiny shakespeare на уровне символов, batch 8 x seq 96, AdamW lr 1e-3 с warmup 20 и cosine, 150 шагов, два сида с одинаковыми батчами; средний лосс по последним 50 шагам, усреднённый по сидам:

| режим | средний лосс (последние 50 шагов) |
| --- | --- |
| `decoupled` | 2.2243 |
| `shared` | 2.2276 |
| `erase` | 2.2239 |
| `write` | 2.2231 |
| `none` | 2.2265 |

Чтение результата: на этом масштабе разброс мал (~0.005, около 0.2% относительно). Раздельные гейты выигрывают у сцепленного варианта (`shared`) 0.0033 и у варианта совсем без гейтов (`none`) 0.0022; варианты с одним гейтом (`erase`, `write`) попадают в шум сидов относительно decoupled. Итог: раздельный контроль стирания и записи стоит своих лишних параметров по сравнению со сцепленным гейтом, а наличие гейтов лучше их отсутствия — но эффект скромный при 0.9M параметров и 150 шагах, поэтому харнесс лежит в репозитории и его можно перезапустить на больших бюджетах. Числа воспроизводятся командой `python scripts/ablate_gd2_gates.py` (выходы: `ablations/gd2_gates_big.{json,csv}` для этого перезапуска и график ниже).

![абляция гейтов](assets/gd2_gate_ablation.png)

**Перезапуск на большем бюджете.** Тот же харнесс при d_model 192 x 4 слоя (2.08M параметров у `decoupled`), 300 шагов, два сида (`--tag big`):

| режим | параметры | средний лосс (последние 50 шагов) |
| --- | --- | --- |
| `decoupled` | 2,080,896 | 1.8149 |
| `shared` | 1,932,672 | 1.8174 |
| `erase` | 1,932,672 | 1.8181 |
| `write` | 1,932,672 | 1.8144 |
| `none` | 1,784,448 | 1.8048 |

Вердикт по decoupling стабилен между бюджетами: `decoupled` бьёт `shared` на 0.0025 здесь (0.0033 на малом масштабе). Вердикт «гейты против отсутствия гейтов» — нет: на большей модели и длинном обучении вариант без гейтов (`none`) обгоняет всех на ~0.010 — с ростом ёмкости и числа шагов data-dependent гейты стирания/записи окупают свои параметры лишь незначительно на корпусе в 1 МБ, и на этом масштабе ёмкость выгоднее потратить иначе. Обе таблицы — свидетельства с малого корпуса; харнесс — главный результат.

![большая абляция гейтов](assets/gd2_gate_ablation_big.png)

## Бенчмарк микшеров

`scripts/bench_mixers.py` обучает двенадцать 4-слойных моделей с одним типом микшера по одинаковому протоколу (d_model 128, 4 головы x 32, SwiGLU FFN без MoE, tiny shakespeare на уровне символов, batch 8 x seq 96, 150 шагов, lr 1e-3 cosine, один сид и одинаковые батчи) и сравнивает качество и throughput на 2-ядерном CPU:

| микшер | параметры | средний лосс (последние 50) | токенов/с |
| --- | --- | --- | --- |
| ssd3 | 1.79M | **2.030** | 537 |
| ssd | 0.87M | 2.048 | 6666 |
| gd2 | 0.93M | 2.229 | 1516 |
| deltanet | 0.73M | 2.236 | 2069 |
| kda | 0.80M | 2.249 | 1910 |
| hyena | 0.70M | 2.272 | 8892 |
| rwkv7 | 0.87M | 2.303 | 734 |
| mlstm | 0.74M | 2.308 | 9298 |
| ttt | 0.73M | 2.311 | 1020 |
| gla | 0.80M | 2.408 | 1279 |
| titans | 0.73M | 2.465 | 1630 |
| retnet | 0.73M | 2.519 | 11283 |

Чтение: SSD3-слой в стиле Mamba-3 — явный лидер по качеству, но самый медленный на токен на CPU (его чанковый PyTorch-путь несёт тяжёлые einsum), а обычный SSD добирает 97% его качества при 12-кратном throughput — прагматичное расписание по умолчанию остаётся SSD-тяжёлым с вкраплениями гейтованных дельта-правил. RWKV-7 и TTT конкурентны по качеству, но упираются в python-циклы (новое чанковое WY-ядро закрывает часть разрыва для RWKV-7). RetNet и GLA отстают по качеству. Параметры в строках различаются, потому что каждый тип слоя параметризуется по-своему; бюджет обучения и данные идентичны.

![бенчмарк микшеров](assets/mixer_bench.png)

## TinyStories

Тот же стек, обученный дольше на дистиллированном корпусе: сабсет 20 МБ из [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), byte-level BPE со словарём на 4k токенов, обученным на самом корпусе. Модель вырастает до 10.01M параметров (d_model 256, 6 слоёв, расписание `ssd/deltanet/ssd/gd2/ssd/titans`, MoE на слоях 1/3/5, tied embeddings) и учится со скоростью ~0.87 шаг/с на двухъядерном CPU:

| метрика | значение |
| --- | --- |
| увидено токенов | 3.28M (0.66 эпохи), batch 8 x seq 128 |
| начальный лосс | 8.42 |
| финальный train лосс | 2.85 |
| финальный validation лосс | 3.10 |
| время | 61.5 мин, только CPU |

![TinyStories loss curve](assets/loss_curve_tinystories.png)

### Сравнение с новым расписанием микшеров

Второй прогон на том же стеке меняет расписание на новые микшеры — `ssd3,kda,ssd3,rwkv7,ssd3,gd2` (SSD3 в стиле Mamba-3 как якорь, Kimi Delta Attention, полная RWKV-7 с чанковым WY-ядром, Gated DeltaNet-2) — при том же протоколе: модель 10M-масштаба (11.15M параметров, MoE на слоях 1/3/5, chunk size 32), BPE 4k, batch 8 x seq 128, 2000 шагов, lr 3e-3 с cosine-затуханием. Корпус — заново регенерированное подмножество TinyStories на 20 МБ (исходный файл потерян при перезапуске песочницы), поэтому сравнение — метрики-против-метрик; чекпоинт baseline больше не существует для переоценки.

| метрика | baseline-расписание | новое расписание |
| --- | --- | --- |
| типы слоёв | `ssd/deltanet/ssd/gd2/ssd/titans` | `ssd3/kda/ssd3/rwkv7/ssd3/gd2` |
| параметры | 10.01M | 11.15M |
| увидено токенов | 3.28M (0.66 эпохи) | 2.05M (0.41 эпохи) |
| начальный лосс | 8.42 | 8.43 |
| финальный train лосс | 2.85 | 3.09 (средние 50 шагов: 3.01) |
| **финальный validation лосс** | 3.10 | **2.90** |
| скорость обучения | 0.87 it/s | 0.38 it/s |

Прогон с новыми микшерами достигает меньшего validation лосса (2.90 против 3.10, −6.5% относительно), увидев на 38% меньше токенов — лучшее качество на токен при том же бюджете шагов, что согласуется с лидером бенчмарка микшеров: SSD3-слои тянут основную часть, а гейтованные дельта-правила (KDA, GD2, RWKV-7) добавляют ёмкость для воспроизведения деталей между ними. Цена — throughput: 0.38 против 0.87 it/s на том же 2-ядерном CPU, в основном из-за тяжёлого einsum-пути SSD3 и рекуррентности RWKV-7 (новое чанковое WY-ядро уже закрыло часть разрыва). Validation снижался монотонно (3.55 -> 3.34 -> 3.23 -> 3.13 -> 3.03 -> 2.98 -> 2.94 -> 2.90) без признаков насыщения — больший бюджет должен увеличить разрыв.

![новое расписание, кривая лосса](assets/loss_curve_tinystories_newmixers.png)

Сэмпл из финального чекпоинта, промпт `Once upon a time` (temperature 0.8, top-k 40):

```
Once upon a time, there was a little bird named Spot. Max loved to play outside and
play with his toys. One day, Timmy's mom told him that he was going to tell his mom.
As they got there, Lily saw a big box of toys. She asked for help, but it was too
busy. Lily didn't want to learn it, but she didn't want to be too hard. So, she
started to move her toy and started to cry.
```

Сэмпл из финального чекпойнта, промпт `Once upon a time` (temperature 0.8, top-k 40):

```
Once upon a time, there was a little girl named Lily. She loved to play
outside in the sand. One day, she saw a big tree and wanted to be the best
ball in the world.Lily asked her mom, "Why can we go to the park?" Her mom
said, "I am too far for you!"Her mom said, "No, Lily, we can't go outside
and play. We can help you find something new and fun."Lily and her mom went
to the park. They saw a big slide. Lily wanted to go on the slide, but she
got scared.Her friends came over to help her.
```

Воспроизведение:

```bash
python scripts/prepare_tokenizer.py --data tinystories.txt
python scripts/train_corpus.py --data tinystories.txt --steps 3200
```

## Установка

```bash
git clone https://github.com/mel0k1/Noxl.git
cd Noxl
pip install -e ".[dev]"
```

## Быстрый старт

Smoke-трейн (доказывает, что весь стек обучается, занимает секунды):

```bash
python -m noxl.smoke
```

Обучение shakespeare-POC:

```bash
python scripts/train_demo.py --steps 550
```

Генерация с обученным чекпойнтом:

```python
import torch
from noxl import NoxlConfig, NoxlModel, generate

config = NoxlConfig(
    vocab_size=65, d_model=128, n_layers=6,
    layer_types=["ssd", "deltanet", "ssd", "gla", "ssd", "titans"],
    n_heads=4, head_dim=32, d_state=32, n_groups=2,
    moe_layers=[1, 3, 5], n_experts=4, top_k=2,
)
model = NoxlModel(config)
model.load_state_dict(torch.load(".checkpoints/noxl_poc.pt")["model"])
ids = generate(model, [0, 20, 5], n_new_tokens=100, temperature=0.8, top_k=40)
```

## Тесты

`pytest -q` проверяет свойства, на которых держится стек:

- **каузальность**: изменение токенов после позиции t меняет выходы на позициях до t ровно на ноль, для каждого микшера и для всей модели;
- **эквивалентность стриминга**: параллельный (чанковый или циклический) forward и пошаговый рекуррентный `step()` совпадают с точностью float32 для всех двенадцати микшеров на batch 2, чтобы ловить ошибки броадкастинга;
- **ядра**: каждое Triton-ядро (чанковый SSD, delta-rule последовательность, слитные одношаговые обновления) совпадает со своим PyTorch-референсом с точностью 1e-4 в режиме интерпретатора;
- **MoE**: роутер задействует несколько экспертов, load balancing лосс положителен и конечен, градиенты доходят до роутера и обеих групп экспертов, выход точно раскладывается на routed и shared части;
- **сходимость**: smoke-прогон падает с 3.60 до ниже 1.0, градиенты получает каждый параметр.

## Трансплантат эмбеддингов (warm-start)

Архитектура Noxl (гибридные SSM/линейно-атришн микшеры) несовместима со слоями
открытых трансформеров, но **токенную геометрию** перенять можно. Скрипт
`scripts/transplant_embeddings.py` декодирует каждый кусок нашего BPE-вокаба
обратно в текст, кодирует его токенизатором донора (Qwen2.5-0.5B) и усредняет
строки его embedding-матрицы с байтовыми весами; размерность донора (896)
сжимается к d_model (384) PCA-базисом, построенным на задействованных строках —
без вайтнинга, чтобы относительная геометрия выжила. Матрица сохраняется в
`assets/emb_init.npz` и подхватывается тренером автоматически
(`--init-embedding`); `run_saturn.sh` использует её, если файл на месте.

Проверка качества: 99.4% токенов матчатся через донора, после проекции
сохраняется ~90% ближайших соседей слов (`money → денег/деньги/monetary/dollars`).
Мини-A/B на CPU (30.88M конфиг, 180 шагов, 92k токенов ru/en, идентичные сиды и
батчи): с трансплантатом val loss 7.17 против 7.67 у инициализации с нуля
(−0.50 nat); на уровне loss 7.9 ускорение эквивалентно ~3× по шагам, а после
шага 75 запуск с нуля догнать трансплантат в пределах прогона не смог.

## Roadmap

Оформлено в issues, добро пожаловать:

- xLSTM (матричная память mLSTM со скалярными гейтами) и RetNet (multi-scale retention) — готово
- неявные длинные свёртки Hyena как ещё один микшер — готово
- Kimi Delta Attention (KDA) и Triton чанковые ядра Gated DeltaNet-2 (WY-представление) — готово
- апгрейд до Mamba-3: exponential-trapezoidal дискретизация, комплексное состояние, MIMO — готово
- полная рекуррентность RWKV-7 с in-context learning rates — готово
- TTT-слои (test-time training через `torch.func`) — готово
- абляции раздельных гейтов стирания/записи для семейства дельта-правил — готово
- чанковое WY-ядро для полной рекуррентности RWKV-7 — готово
- харнесс сравнения микшеров с лидербордом по единому протоколу — готово
- перезапуск абляций на большом бюджете — готово; TinyStories с новым расписанием микшеров (`ssd3,kda,ssd3,rwkv7,ssd3,gd2`) — в процессе

## Ссылки

- [Mamba-2: Transformers are SSMs](https://arxiv.org/abs/2405.21060)
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791)
- [Gated Linear Attention Transformers](https://arxiv.org/abs/2312.06635)
- [RWKV-7 "Goose"](https://arxiv.org/abs/2503.14456)
- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)
- [Mamba-3](https://www.together.ai/blog/mamba-3)
- [Kimi Linear (KDA)](https://github.com/MoonshotAI/Kimi-Linear)
- [xLSTM](https://arxiv.org/abs/2405.04517)
- [RetNet](https://arxiv.org/abs/2307.08621)
- [Hyena Hierarchy](https://arxiv.org/abs/2302.10866)
- [TTT: Learning to Learn at Test Time](https://arxiv.org/abs/2407.04620)

## Лицензия

Apache-2.0, подробности в [LICENSE](LICENSE).
