# verl-tune — HotpotQA PPO + Qwen2.5-7B-Instruct (LoRA)

PPO обучение Qwen2.5-7B-Instruct на датасете HotpotQA (distractor config) с LoRA адаптерами.  
Reward: rule-based Exact Match + Token F1. Логи в WandB.

---

## Структура проекта

```
configs/
  ppo_hotpotqa.yaml     — конфиг veRL PPO (LoRA, H200, single GPU)
reward/
  hotpotqa_reward.py    — кастомная reward-функция (EM + F1)
scripts/
  prepare_data.py       — препроцессинг HotpotQA → parquet
  run_ppo.sh            — лаунч-скрипт с выбором GPU
data/
  hotpotqa/             — создаётся после prepare_data.py
    train.parquet
    val.parquet
checkpoints/            — создаётся автоматически при обучении
```

---

## Быстрый старт

### 1. Авторизация в WandB

```bash
wandb login
```

### 2. Скачать модель

```bash
huggingface-cli download Qwen/Qwen2.5-7B-Instruct
```

Если модель уже лежит локально — укажи путь в `configs/ppo_hotpotqa.yaml`:
```yaml
actor_rollout_ref:
  model:
    path: /path/to/local/Qwen2.5-7B-Instruct
```

### 3. Подготовить данные

```bash
python scripts/prepare_data.py --save_dir data/hotpotqa
```

Опции:
```
--config      distractor (default) | fullwiki
--train_size  N  — ограничить train (по умолчанию все ~90k)
--val_size    N  — ограничить val   (по умолчанию все ~7.4k)
```

Для быстрого теста:
```bash
python scripts/prepare_data.py --save_dir data/hotpotqa --train_size 2000 --val_size 200
```

### 4. Запустить обучение

```bash
bash scripts/run_ppo.sh <gpu_id>
```

Примеры:
```bash
bash scripts/run_ppo.sh 0          # GPU 0
bash scripts/run_ppo.sh 3          # GPU 3
bash scripts/run_ppo.sh 2 trainer.total_epochs=5          # GPU 2 + override
bash scripts/run_ppo.sh 0 data.train_batch_size=64        # уменьшить батч
```

---

## Конфиг — ключевые параметры

Все настройки в `configs/ppo_hotpotqa.yaml`. Наиболее важные:

| Параметр | Дефолт | Описание |
|---|---|---|
| `data.max_prompt_length` | `2048` | Контекст HotpotQA ≈ 800–1200 токенов |
| `data.max_response_length` | `256` | Макс. длина ответа модели |
| `data.train_batch_size` | `128` | Промптов за один rollout-шаг |
| `actor_rollout_ref.model.lora_rank` | `64` | Ранг LoRA (↑ rank = ↑ качество, ↑ VRAM) |
| `actor_rollout_ref.rollout.n` | `4` | Ответов на промпт (для PPO advantage) |
| `actor_rollout_ref.rollout.name` | `hf` | `hf` — стабильный; `vllm` — быстрее |
| `trainer.total_epochs` | `3` | Эпох по датасету |
| `trainer.test_freq` | `25` | Валидация каждые N шагов |
| `trainer.save_freq` | `50` | Чекпоинт каждые N шагов |

### Переключение на vllm rollout (быстрее ~2–3x)

После успешной установки vllm измени в `configs/ppo_hotpotqa.yaml`:
```yaml
rollout:
  name: vllm
  gpu_memory_utilization: 0.55
```

---

## Метрики в WandB

После запуска в проекте `verl_hotpotqa` появятся:

| Метрика | Что показывает |
|---|---|
| `train/reward_mean` | Средняя EM+F1 награда за шаг |
| `val/reward_mean` | Reward на валидации |
| `train/kl` | KL-дивергенция политики от референса |
| `train/entropy` | Энтропия — разнообразие ответов |
| `train/actor_lr` | Learning rate актора |
| `val/generations` | Примеры генераций модели (log_val_generations=10) |

---

## Проверить reward-функцию

```bash
python reward/hotpotqa_reward.py
```

Ожидаемый вывод:
```
Prediction                     Ground truth         Score
------------------------------------------------------------
Paris                          Paris                 1.000  OK
paris                          Paris                 1.000  OK
The Eiffel Tower               Eiffel Tower          1.000  OK
Eiffel Tower in Paris          Eiffel Tower          0.333
completely wrong               Paris                 0.000  OK
                               Paris                 0.000  OK
```

---

## Troubleshooting

**`RuntimeError: CUDA version mismatch`** при установке vllm  
→ vllm в `pyproject.toml` указан как prebuilt wheel для CUDA 13.0. Проверь, что `uv sync` скачал именно его, а не версию с PyPI.

**OOM на GPU**  
→ Уменьши `ppo_micro_batch_size_per_gpu` до `1–2` и `rollout.n` до `2`.

**Parquet files not found**  
→ Запусти `python scripts/prepare_data.py --save_dir data/hotpotqa` перед стартом обучения.

**WandB не логирует**  
→ Убедись что `WANDB_API_KEY` задан или выполнен `wandb login`. В конфиге: `trainer.logger: ["console", "wandb"]`.
