"""Batch-transcribe a directory tree of WAV files through visible Qwen Chrome UI.

Each immediate child directory of --root is processed in natural numeric order.
Progress is committed after every result so an interrupted run can resume safely.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from selenium import webdriver
from selenium.webdriver import ChromeOptions

from qwen_audio_transcribe import (
    DEFAULT_PROMPT,
    QWEN_URL,
    close_optional_popups,
    save_debug,
    select_model,
    send_and_wait,
    upload_audio,
    wait_for_manual_login,
)


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE / "0" / "release1" / "train" / "0"
DEFAULT_OUTPUT = HERE / "results.txt"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def natural_key(value: str):
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", value)]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def discover_wavs(root: Path) -> list[Path]:
    folders = sorted((item for item in root.iterdir() if item.is_dir()), key=lambda p: natural_key(p.name))
    files: list[Path] = []
    for folder in folders:
        wavs = sorted(
            (item for item in folder.iterdir() if item.is_file() and item.suffix.casefold() == ".wav"),
            key=lambda p: natural_key(p.name),
        )
        files.extend(wavs)
    return files


def read_completed_from_results(output: Path, valid_stems: set[str]) -> set[str]:
    """Treat results.txt as a write-ahead record to avoid duplicates after a crash."""
    completed: set[str] = set()
    if not output.exists():
        return completed
    for line in output.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if parts and parts[0] in valid_stems:
            completed.add(parts[0])
    return completed


def load_state(checkpoint: Path, root: Path, output: Path, total: int) -> dict:
    root_text = str(root.resolve())
    output_text = str(output.resolve())
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        saved_root = str(Path(state.get("root", "")).resolve())
        if saved_root.casefold() != root_text.casefold():
            raise RuntimeError(
                f"Checkpoint thuộc root khác: {state.get('root')}. "
                "Hãy dùng checkpoint khác hoặc xóa checkpoint cũ nếu muốn bắt đầu lại."
            )
        saved_output = str(Path(state.get("output", output_text)).resolve())
        if saved_output.casefold() != output_text.casefold():
            raise RuntimeError(
                f"Checkpoint đang gắn với output khác: {state.get('output')}."
            )
        state.setdefault("completed_files", [])
        state["total_files"] = total
        return state

    return {
        "version": 1,
        "root": root_text,
        "output": output_text,
        "status": "new",
        "current_folder": None,
        "current_file": None,
        "last_completed_folder": None,
        "last_completed_file": None,
        "completed_count": 0,
        "total_files": total,
        "completed_files": [],
        "last_error": None,
        "updated_at": utc_now(),
    }


def save_state(checkpoint: Path, state: dict) -> None:
    state["updated_at"] = utc_now()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
    temporary.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, checkpoint)


def append_result(output: Path, stem: str, transcript: str) -> None:
    # The requested format is one record per line: "filename transcript".
    one_line = " ".join(transcript.split())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{stem} {one_line}\n")
        handle.flush()
        os.fsync(handle.fileno())


def make_driver(profile_dir: Path):
    profile_dir.mkdir(parents=True, exist_ok=True)
    options = ChromeOptions()
    options.add_argument(f"--user-data-dir={profile_dir.resolve()}")
    options.add_argument("--start-maximized")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)
    return webdriver.Chrome(options=options)


def prepare_chat(driver, login_timeout: int, first_chat: bool) -> None:
    driver.get(QWEN_URL)
    if first_chat:
        wait_for_manual_login(driver, login_timeout)
    close_optional_popups(driver)
    select_model(driver)


def transcribe_one(driver, audio: Path, prompt: str, response_timeout: int) -> str:
    upload_audio(driver, audio)
    return send_and_wait(driver, prompt, response_timeout)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe all WAV files below the immediate child folders of a root."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Default: <root>/.qwen_batch_checkpoint.json",
    )
    parser.add_argument("--profile-dir", type=Path, default=HERE / ".qwen_chrome_profile")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--login-timeout", type=int, default=1200)
    parser.add_argument("--response-timeout", type=int, default=600)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=5.0)
    parser.add_argument("--between-files-delay", type=float, default=2.0)
    parser.add_argument(
        "--restart-browser-every",
        type=int,
        default=100,
        help="Restart visible Chrome after this many successful files; 0 disables it.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        help="Process at most N pending files in this run (useful for testing).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    checkpoint = (
        args.checkpoint.resolve()
        if args.checkpoint
        else root / ".qwen_batch_checkpoint.json"
    )

    if not root.is_dir():
        print(f"Không tìm thấy root: {root}", file=sys.stderr)
        return 2
    if args.max_retries < 1:
        print("--max-retries phải >= 1", file=sys.stderr)
        return 2

    wavs = discover_wavs(root)
    if not wavs:
        print(f"Không có WAV trong các folder con của: {root}", file=sys.stderr)
        return 2

    stems = [path.stem for path in wavs]
    if any(any(char.isspace() for char in stem) for stem in stems):
        print("Tên WAV có khoảng trắng, không thể bảo toàn format 'tên transcript'.", file=sys.stderr)
        return 2
    duplicates = sorted({stem for stem in stems if stems.count(stem) > 1})
    if duplicates:
        print(f"Tên WAV bị trùng giữa các folder: {', '.join(duplicates[:20])}", file=sys.stderr)
        return 2

    state = load_state(checkpoint, root, output, len(wavs))
    completed = set(state.get("completed_files", []))
    completed.update(read_completed_from_results(output, set(stems)))
    # Keep only paths still present under this root.
    valid_relpaths = {path.relative_to(root).as_posix() for path in wavs}
    completed.intersection_update(valid_relpaths | set(stems))
    # Older/output-derived entries are stems; convert them to relative paths.
    stem_to_relative = {path.stem: path.relative_to(root).as_posix() for path in wavs}
    completed = {stem_to_relative.get(item, item) for item in completed}
    state["completed_files"] = sorted(completed, key=natural_key)
    state["completed_count"] = len(completed)
    pending = [path for path in wavs if path.relative_to(root).as_posix() not in completed]
    if args.max_files is not None:
        pending = pending[: args.max_files]

    print(f"Root: {root}")
    print(f"Tổng WAV: {len(wavs)} | Đã xong: {len(completed)} | Sẽ chạy lượt này: {len(pending)}")
    print(f"Output: {output}")
    print(f"Checkpoint: {checkpoint}")

    if not pending:
        state["status"] = "complete" if len(completed) == len(wavs) else "idle"
        state["current_folder"] = None
        state["current_file"] = None
        save_state(checkpoint, state)
        print("Không còn file pending trong lượt chạy này.")
        return 0

    driver = None
    successes_this_browser = 0
    first_chat = True
    try:
        for run_index, audio in enumerate(pending, start=1):
            relative = audio.relative_to(root).as_posix()
            state.update(
                {
                    "status": "processing",
                    "current_folder": audio.parent.name,
                    "current_file": audio.name,
                    "last_error": None,
                }
            )
            save_state(checkpoint, state)
            print(f"\n[{len(completed) + 1}/{len(wavs)}] {relative}")

            last_error = None
            for attempt in range(1, args.max_retries + 1):
                try:
                    restart_due = (
                        driver is None
                        or (
                            args.restart_browser_every > 0
                            and successes_this_browser >= args.restart_browser_every
                        )
                    )
                    if restart_due:
                        if driver is not None:
                            driver.quit()
                        driver = make_driver(args.profile_dir)
                        successes_this_browser = 0
                        first_chat = True

                    prepare_chat(driver, args.login_timeout, first_chat)
                    first_chat = False
                    transcript = transcribe_one(
                        driver, audio, args.prompt, args.response_timeout
                    )
                    append_result(output, audio.stem, transcript)

                    completed.add(relative)
                    state.update(
                        {
                            "status": "running",
                            "last_completed_folder": audio.parent.name,
                            "last_completed_file": audio.name,
                            "completed_count": len(completed),
                            "completed_files": sorted(completed, key=natural_key),
                            "last_error": None,
                        }
                    )
                    save_state(checkpoint, state)
                    successes_this_browser += 1
                    print(f"Đã lưu: {audio.stem} {transcript.strip()}")
                    break
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    state["last_error"] = last_error
                    state["status"] = "retrying" if attempt < args.max_retries else "error"
                    save_state(checkpoint, state)
                    print(f"Lỗi lần {attempt}/{args.max_retries}: {last_error}", file=sys.stderr)
                    if driver is not None:
                        try:
                            driver.quit()
                        except Exception:
                            pass
                        driver = None
                    if attempt < args.max_retries:
                        time.sleep(args.retry_delay)
            else:
                print(
                    f"Dừng tại {relative}; lần chạy sau sẽ resume đúng file này. {last_error}",
                    file=sys.stderr,
                )
                return 1

            if run_index < len(pending):
                time.sleep(args.between_files_delay)

        all_done = len(completed) == len(wavs)
        state["status"] = "complete" if all_done else "paused"
        state["current_folder"] = None
        state["current_file"] = None
        save_state(checkpoint, state)
        print(f"\nHoàn tất lượt chạy. Tổng đã xong: {len(completed)}/{len(wavs)}")
        return 0
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        save_state(checkpoint, state)
        print("\nĐã lưu checkpoint trước khi dừng.")
        return 130
    finally:
        if driver is not None:
            driver.quit()


if __name__ == "__main__":
    raise SystemExit(main())
