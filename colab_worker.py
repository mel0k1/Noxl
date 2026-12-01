# ══════════════════════════════════════════════════════════════════════
#  Noxl Colab Worker v4 — вставить в ОДНУ ячейку Colab и запустить
#  Runtime → Change runtime type → T4 GPU
#
#  Google Drive НЕ нужен и не используется.
#  Хранилище — HuggingFace: чекпоинты → mel0k1/Noxl-runs (корень репо),
#  датасет → mel0k1/Noxl-data. Смерть сессии не страшна: каждые 30 мин
#  автопуш, новый запуск продолжает с последнего чекпоинта (resume).
#
#  Обязательно: панель «Секреты» (ключик слева в Colab) → HF_TOKEN
#  (write-токен). Нет секрета — воркер спросит токен скрытым вводом.
#
#  Управление: коммит в GitHub с тегом [train] в сообщении → обучение,
#  [force] → игнорировать всю логику пропуска. Первый запуск обучает сразу.
#  Останов: Runtime → Interrupt execution.
# ══════════════════════════════════════════════════════════════════════
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

REPO_URL = "https://github.com/mel0k1/Noxl"
REPO_DIR = "/content/Noxl"
STATE_DIR = "/content/noxl_worker"  # вне репо: переживает git clean
DATA_FILE = f"{STATE_DIR}/data/mix_ru_en.txt"
STEPS = 20000
POLL_SEC = 60
TRAIN_TIMEOUT_H = 6
TESTS_BEFORE_TRAIN = False  # CI гоняет pytest на каждый коммит; Triton-тесты на T4 (sm_75)
# раньше не запускались — не блокируем ими тренинг. Поставь True, если хочешь строгий режим.
TRAIN_TAG, FORCE_TAG = "[train]", "[force]"
CKPT_REPO = "mel0k1/Noxl-runs"
DATA_REPO = "mel0k1/Noxl-data"

os.makedirs(STATE_DIR, exist_ok=True)
STATE = Path(STATE_DIR) / "state.json"
state = json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state():
    STATE.write_text(json.dumps(state, indent=2))


def sh(cmd, quiet=False):
    if not quiet:
        print("$", cmd)
    return subprocess.run(cmd, shell=True).returncode


def gpu_info():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
        ).strip()
    except Exception:
        return None


GPU = gpu_info()
print("[i] GPU:", GPU or "НЕТ! Runtime → Change runtime type → T4 GPU")

HF_TOKEN = ""
try:
    from google.colab import userdata

    HF_TOKEN = userdata.get("HF_TOKEN")
    print("[i] HF_TOKEN взят из Секретов")
except Exception:
    try:
        from getpass import getpass

        HF_TOKEN = getpass("Вставь HF_TOKEN (write, ввод скрытый): ").strip()
    except Exception:
        HF_TOKEN = ""
if not HF_TOKEN:
    print(
        "[!] HF_TOKEN пуст: приватный датасет не скачается и чекпоинты не запушатся.\n"
        "    Добавь токен в Секреты Colab (ключик слева) и перезапусти ячейку."
    )
os.environ["HF_TOKEN"] = HF_TOKEN

if not os.path.exists(REPO_DIR):
    assert sh(f"git clone {REPO_URL} {REPO_DIR}") == 0, "git clone не удался"
os.chdir(REPO_DIR)
print(
    "[i] warm-start:",
    "assets/emb_init.npz найден (трансплантат Qwen будет использован)"
    if os.path.exists("assets/emb_init.npz")
    else "НЕТ — warm-start отключится",
)


def setup_deps():
    key = subprocess.check_output(
        ["git", "rev-parse", "--short=8", "HEAD"], text=True
    ).strip()
    marker = Path(STATE_DIR) / f".deps_{key}"
    if marker.exists():
        return True
    print("[i] ставлю зависимости (~2-3 мин)...")
    if sh('pip install -q -e ".[dev,train]"') == 0:
        marker.write_text("ok")
        return True
    return False


def run_streaming(cmd, log, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    print("[*]", cmd)
    print("[i] лог:", log)
    with open(log, "w") as f:
        try:
            proc = subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=e)
        except Exception as ex:
            print("[!] не удалось запустить:", ex)
            return -1
        t0 = time.time()
        try:
            while proc.poll() is None:
                if time.time() - t0 > TRAIN_TIMEOUT_H * 3600:
                    print(f"[!] таймаут {TRAIN_TIMEOUT_H} ч — убиваю процесс")
                    proc.kill()
                    return -9
                time.sleep(30)
                try:
                    lines = Path(log).read_text(errors="replace").splitlines()
                    if lines:
                        print("   |", lines[-1][:120], flush=True)
                except Exception:
                    pass
        except KeyboardInterrupt:
            proc.kill()
            raise
        return proc.returncode


def tail(path, n=25):
    try:
        print("\n".join(Path(path).read_text(errors="replace").splitlines()[-n:]))
    except Exception:
        print("(лог пуст)")


print(f"[+] Воркер запущен. Опрос GitHub каждые {POLL_SEC} с. Останов — Interrupt execution.")
sha = ""
first_boot = True
beat = 0
try:
    while True:
        try:
            subprocess.run(["git", "fetch", "origin", "main"], check=False, capture_output=True)
            sha = subprocess.check_output(
                ["git", "rev-parse", "origin/main"], text=True
            ).strip()
            if sha != state.get("last_seen"):
                msg = subprocess.check_output(
                    ["git", "log", "-1", "--pretty=%B", "origin/main"], text=True
                ).strip()
                print(f"\n[!] коммит {sha[:7]}: {(msg.splitlines()[0][:90] if msg else '')}")
                state["last_seen"] = sha
                save_state()
                sh("git reset --hard origin/main && git clean -fd", quiet=True)
                setup_deps()
                low = msg.lower()
                trained = state.get("last_trained") == sha
                want = (FORCE_TAG in low) or ((TRAIN_TAG in low) or first_boot) and not trained
                if GPU is None:
                    print("[!] нет GPU — коммит скачан, обучение пропущено")
                elif not want:
                    print("[i] обучение пропущено (нет тега [train] / уже обучен)")
                else:
                    log = f"{STATE_DIR}/train_{sha[:7]}.log"
                    ckpt = "runs/colab"  # gitignored, переживает git clean
                    os.makedirs(ckpt, exist_ok=True)
                    ok = True
                    if TESTS_BEFORE_TRAIN and FORCE_TAG not in low:
                        tlog = f"{STATE_DIR}/test_{sha[:7]}.log"
                        print("[i] pytest...")
                        rc = run_streaming("pytest -q", tlog)
                        if rc != 0:
                            print("[!] тесты упали — обучение отменено. Лог:", tlog)
                            tail(tlog, 15)
                            ok = False
                    if ok:
                        rc = run_streaming(
                            "bash run_saturn.sh",
                            log,
                            {
                                "NOXL_DATA": DATA_FILE,
                                "NOXL_OUT_DIR": ckpt,
                                "NOXL_STEPS": str(STEPS),
                                "NOXL_TOKENIZER": "assets/tokenizer_ru_en_16k.json",
                                "NOXL_HF_CKPT_REPO": CKPT_REPO,
                                "NOXL_HF_DATA_REPO": DATA_REPO,
                            },
                        )
                        if rc == 0:
                            state["last_trained"] = sha
                            save_state()
                            print(f"[+] прогон {sha[:7]} готов; чекпоинт на HF: {CKPT_REPO}")
                        else:
                            print(f"[!] прогон упал/прерван (rc={rc}) — лог: {log}")
                            tail(log, 25)
                            print(
                                "[i] прогресс уже на HF (автопуш каждые 30 мин), resume подхватит"
                            )
                first_boot = False
            beat += 1
            if beat % 20 == 0:
                print(f"[.] живой {time.strftime('%H:%M:%S')} | HEAD {sha[:7]}", flush=True)
            time.sleep(POLL_SEC)
        except KeyboardInterrupt:
            raise
        except Exception:
            traceback.print_exc()
            print("[!] сбой цикла — повтор через 30 с")
            time.sleep(30)
except KeyboardInterrupt:
    print("\n[!] воркер остановлен. Чекпоинты: huggingface.co/", CKPT_REPO)
