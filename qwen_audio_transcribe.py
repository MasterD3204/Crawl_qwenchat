"""Upload an audio file to Qwen Chat and save the returned transcription.

The browser is intentionally visible: authentication is completed manually by the
user, so no Google credentials are stored in this script.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import pyautogui
import pyperclip
from selenium import webdriver
from selenium.common.exceptions import StaleElementReferenceException, TimeoutException
from selenium.webdriver import ChromeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


QWEN_URL = "https://chat.qwen.ai/"
DEFAULT_PROMPT = "transcribe audio sau sang tiếng việt"
FINAL_MODEL = "Qwen3.5-Omni-Plus"
VERIFICATION_MARKERS = (
    "please drag the slider below to complete the verification",
    "drag the slider",
    "slide to verify",
    "complete the verification",
)

# Windows terminals may still default to a legacy code page.  Keep Vietnamese
# progress/error messages from terminating the automation with UnicodeEncodeError.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def verification_present(driver) -> bool:
    """Detect Qwen's slider verification in the page or a nested iframe."""

    def current_frame_has_challenge() -> bool:
        try:
            text = driver.execute_script(
                "return document.body ? document.body.innerText.toLowerCase() : ''"
            )
            return any(marker in text for marker in VERIFICATION_MARKERS)
        except Exception:
            return False

    try:
        driver.switch_to.default_content()
        if current_frame_has_challenge():
            return True

        frames = driver.find_elements(By.CSS_SELECTOR, "iframe")
        for frame in frames:
            try:
                attributes = " ".join(
                    filter(
                        None,
                        (
                            frame.get_attribute("src"),
                            frame.get_attribute("title"),
                            frame.get_attribute("name"),
                            frame.get_attribute("class"),
                        ),
                    )
                ).lower()
                if any(token in attributes for token in ("captcha", "verify", "slider", "challenge")):
                    return True
                driver.switch_to.frame(frame)
                if current_frame_has_challenge():
                    return True
            except Exception:
                pass
            finally:
                driver.switch_to.default_content()
        return False
    finally:
        try:
            driver.switch_to.default_content()
        except Exception:
            pass


def bring_controlled_chrome_to_front(driver) -> bool:
    """Restore and foreground only the Chrome instance owned by this driver."""
    try:
        chrome_pid = int(driver.capabilities.get("goog:processID"))
    except (TypeError, ValueError):
        return False

    user32 = ctypes.windll.user32
    target_handles: list[int] = []
    enum_callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    @enum_callback_type
    def collect_window(hwnd, _lparam):
        process_id = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
        if process_id.value == chrome_pid and user32.IsWindowVisible(hwnd):
            target_handles.append(hwnd)
        return True

    user32.EnumWindows(collect_window, 0)
    if not target_handles:
        return False

    hwnd = target_handles[0]
    SW_RESTORE = 9
    SWP_NOSIZE = 0x0001
    SWP_NOMOVE = 0x0002
    HWND_TOPMOST = -1
    HWND_NOTOPMOST = -2
    user32.ShowWindow(hwnd, SW_RESTORE)
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    # A brief topmost pulse works around Windows foreground-stealing rules.
    flags = SWP_NOSIZE | SWP_NOMOVE
    user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, flags)
    user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, flags)
    return True


def wait_for_verification_if_needed(driver) -> bool:
    """Bring Chrome forward and pause until the user completes verification."""
    if not verification_present(driver):
        return False

    print("\nQwen yêu cầu kéo slider xác minh. Đã đưa Chrome lên màn hình chính.")
    print("Hãy hoàn tất slider; script sẽ tự tiếp tục và không bỏ qua file hiện tại.")
    bring_controlled_chrome_to_front(driver)
    clear_checks = 0
    last_foreground = 0.0
    while clear_checks < 2:
        if verification_present(driver):
            clear_checks = 0
            if time.time() - last_foreground >= 5:
                bring_controlled_chrome_to_front(driver)
                last_foreground = time.time()
        else:
            clear_checks += 1
        time.sleep(1)
    print("Đã hoàn tất xác minh; tiếp tục xử lý.")
    return True


def verification_aware(condition):
    """Wrap a Selenium wait predicate with slider handling."""
    def guarded(driver):
        wait_for_verification_if_needed(driver)
        return condition(driver)

    return guarded


def visible(elements):
    result = []
    for element in elements:
        try:
            if element.is_displayed():
                result.append(element)
        except StaleElementReferenceException:
            pass
    return result


def click_element(driver, element) -> None:
    """Click an element, or the nearest clickable parent if it is only a label."""
    target = driver.execute_script(
        "return arguments[0].closest(\"button,[role='button'],[role='menuitem'],"
        "[role='option'],[class*='item']\") || arguments[0]",
        element,
    )
    driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", target)
    try:
        target.click()
    except Exception:
        driver.execute_script("arguments[0].click();", target)


def find_text(driver, text: str, exact: bool = True):
    if exact:
        xpath = f"//*[normalize-space(.)={text!r}]"
    else:
        xpath = f"//*[contains(normalize-space(.), {text!r})]"
    # XPath returns ancestors whose complete text also equals the label. DOM
    # animations can invalidate references while sizes are being inspected, so
    # prefer the last (normally innermost) match without reading geometry.
    return list(reversed(visible(driver.find_elements(By.XPATH, xpath))))


def click_text(driver, text: str, timeout: int = 20) -> None:
    """Refetch and click a text label, retrying while animated menus redraw."""
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        wait_for_verification_if_needed(driver)
        try:
            matches = find_text(driver, text)
            if matches:
                click_element(driver, matches[0])
                return
        except StaleElementReferenceException as exc:
            last_error = exc
        time.sleep(0.3)
    raise RuntimeError(f"Không thể bấm mục {text!r}") from last_error


def close_optional_popups(driver) -> None:
    wait_for_verification_if_needed(driver)
    for selector in (
        "button[aria-label='Close']",
        "button[aria-label='close']",
        ".guidance-pc-close-btn",
    ):
        for element in visible(driver.find_elements(By.CSS_SELECTOR, selector)):
            try:
                element.click()
            except Exception:
                pass


def wait_for_manual_login(driver, timeout: int) -> None:
    print("\nTrình duyệt đã mở. Hãy bấm Log in và tự đăng nhập bằng Google/Gmail.")
    print(f"Script sẽ tự chạy tiếp sau khi nhận ra đăng nhập (chờ tối đa {timeout // 60} phút).")

    def logged_in(d):
        wait_for_verification_if_needed(d)
        login_buttons = [
            e
            for e in visible(d.find_elements(By.XPATH, "//button[normalize-space()='Log in']"))
            if e.rect.get("y", 10_000) < 250
        ]
        composer = visible(
            d.find_elements(
                By.CSS_SELECTOR,
                "textarea.message-input-textarea, textarea[placeholder], [contenteditable='true']",
            )
        )
        return bool(composer) and not login_buttons

    WebDriverWait(driver, timeout, poll_frequency=1).until(logged_in)
    print("Đã nhận ra phiên đăng nhập.")
    close_optional_popups(driver)


def select_model(driver, timeout: int = 45) -> None:
    wait_for_verification_if_needed(driver)
    wait = WebDriverWait(driver, timeout)
    selector = wait.until(
        verification_aware(
            EC.element_to_be_clickable((By.CSS_SELECTOR, "[aria-label='Select Model']"))
        )
    )
    current = selector.text.strip()
    print(f"Model đang hiển thị: {current or '(không đọc được tên)'}")
    # Refetch in JavaScript at click time because Qwen immediately rebuilds the
    # selector node as the animated dropdown opens.
    driver.execute_script(
        "document.querySelector(\"[aria-label='Select Model']\").click()"
    )
    time.sleep(1)

    # Newer Qwen layouts show this model directly; other layouts put it behind
    # an "Expand/More models" row.
    final_matches = find_text(driver, FINAL_MODEL)
    if not final_matches:
        expand_labels = (
            "Expand More Models",
            "Expand more models",
            "More Models",
            "More models",
            "View more models",
            "Show more models",
        )
        expanded = False
        for label in expand_labels:
            matches = find_text(driver, label)
            if matches:
                click_text(driver, label)
                expanded = True
                time.sleep(1)
                break

        if not expanded:
            # Some revisions render the expander as an icon. In that case, look
            # for an element whose accessible label/title contains both concepts.
            icon_expanders = visible(
                driver.find_elements(
                    By.XPATH,
                    "//*[@aria-label or @title][contains(translate(concat(@aria-label,@title),"
                    " 'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'more') and "
                    "contains(translate(concat(@aria-label,@title),"
                    " 'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'model')]",
                )
            )
            if icon_expanders:
                click_element(driver, icon_expanders[0])
                time.sleep(1)

    try:
        wait.until(verification_aware(lambda d: bool(find_text(d, FINAL_MODEL))))
    except TimeoutException as exc:
        body_text = driver.find_element(By.TAG_NAME, "body").text
        nearby = [line for line in body_text.splitlines() if "Qwen" in line or "model" in line.lower()]
        raise RuntimeError(
            f"Không tìm thấy model {FINAL_MODEL}. Các mục liên quan đang hiện: "
            + " | ".join(nearby[-20:])
        ) from exc

    click_text(driver, FINAL_MODEL)
    wait.until(
        verification_aware(
            lambda d: FINAL_MODEL.lower()
            in d.find_element(By.CSS_SELECTOR, "[aria-label='Select Model']").text.lower()
        )
    )
    print(f"Đã chọn model {FINAL_MODEL}.")


def upload_audio(driver, audio_path: Path, timeout: int = 60) -> None:
    # Follow the visible Qwen UI. Directly assigning the hidden file input is
    # silently discarded by the current site revision.
    wait_for_verification_if_needed(driver)
    mode_button = WebDriverWait(driver, 20).until(
        verification_aware(
            EC.element_to_be_clickable((By.CSS_SELECTOR, "[aria-label='Select Mode']"))
        )
    )
    click_element(driver, mode_button)
    try:
        WebDriverWait(driver, 10, poll_frequency=0.2).until(
            verification_aware(lambda d: bool(find_text(d, "Upload attachment")))
        )
    except TimeoutException as exc:
        raise RuntimeError("Không tìm thấy mục Upload attachment trong menu +.") from exc
    click_text(driver, "Upload attachment")

    # The click opens Chrome's native Windows file chooser, which Selenium does
    # not control. Paste the exact path so a Vietnamese keyboard layout/IME
    # cannot alter individual keystrokes.
    time.sleep(2)
    previous_clipboard = pyperclip.paste()
    try:
        pyperclip.copy(str(audio_path))
        pyautogui.hotkey("ctrl", "v")
        pyautogui.press("enter")
    finally:
        time.sleep(0.5)
        pyperclip.copy(previous_clipboard)

    WebDriverWait(driver, timeout).until(
        verification_aware(
            EC.presence_of_element_located(
                (By.CSS_SELECTOR, ".file-card-list .fileitem-btn, .fileitem-file-name")
            )
        )
    )

    def upload_ready(d):
        try:
            current_card = d.find_element(By.CSS_SELECTOR, ".file-card-list .fileitem-btn")
            size_nodes = current_card.find_elements(By.CSS_SELECTOR, ".fileitem-file-size")
            has_size = any(node.text.strip() for node in size_nodes)
            busy = current_card.find_elements(
                By.CSS_SELECTOR,
                ".ant-spin-spinning, [role='progressbar'], [class*='uploading'], "
                "[class*='upload-progress'], [class*='loading']",
            )
            return has_size and not visible(busy)
        except Exception:
            return False

    WebDriverWait(driver, timeout, poll_frequency=0.5).until(
        verification_aware(upload_ready)
    )
    # Qwen can render local metadata just before its backend finishes processing
    # a small audio file. Keep a short safety window, then verify it stayed ready.
    time.sleep(8)
    wait_for_verification_if_needed(driver)
    if not upload_ready(driver):
        WebDriverWait(driver, timeout, poll_frequency=0.5).until(
            verification_aware(upload_ready)
        )
    print(f"Đã tải lên {audio_path.name}.")


def composer(driver):
    fields = visible(
        driver.find_elements(
            By.CSS_SELECTOR,
            "textarea.message-input-textarea, textarea[placeholder], [contenteditable='true']",
        )
    )
    if not fields:
        raise RuntimeError("Không tìm thấy ô nhập prompt.")
    return fields[-1]


def response_candidates(driver, prompt: str) -> list[str]:
    """Return likely assistant-response texts, ordered as they appear in the DOM."""
    selectors = (
        "[data-message-author-role='assistant']",
        "[data-role='assistant']",
        "[class*='assistant-message']",
        "[class*='message-content'] [class*='markdown']",
        "[class*='message-content']",
        "[class*='markdown-body']",
        "[class*='markdown']",
    )
    nodes = driver.find_elements(By.CSS_SELECTOR, ",".join(selectors))
    candidates: list[str] = []
    for node in nodes:
        try:
            if not node.is_displayed():
                continue
            value = node.get_attribute("innerText").strip()
        except StaleElementReferenceException:
            continue
        if not value or value == prompt or value.endswith(prompt):
            continue
        if value not in candidates:
            candidates.append(value)
    return candidates


def send_and_wait(driver, prompt: str, timeout: int = 600) -> str:
    wait_for_verification_if_needed(driver)
    field = composer(driver)
    if field.tag_name.lower() == "textarea":
        field.clear()
        field.send_keys(prompt)
    else:
        driver.execute_script("arguments[0].focus(); arguments[0].innerText = '';", field)
        field.send_keys(prompt)

    send = WebDriverWait(driver, 30).until(
        verification_aware(
            EC.element_to_be_clickable(
                (By.CSS_SELECTOR, "button[aria-label='Send'], [role='button'][aria-label='Send']")
            )
        )
    )
    click_element(driver, send)
    print("Đã gửi prompt; đang chờ Qwen trả lời...")

    deadline = time.time() + timeout
    last_text = ""
    stable_since = time.time()
    generation_seen = False
    while time.time() < deadline:
        wait_for_verification_if_needed(driver)
        stop_controls = visible(
            driver.find_elements(
                By.CSS_SELECTOR,
                "button[aria-label*='Stop'], [role='button'][aria-label*='Stop']",
            )
        )
        if stop_controls:
            generation_seen = True

        candidates = response_candidates(driver, prompt)
        # Qwen renders one assistant answer as a containing message node plus
        # nested Markdown nodes (often one per paragraph). Taking the last node
        # drops every paragraph except the final one. The complete containing
        # answer is the longest candidate in a fresh one-message chat.
        current = max(candidates, key=len, default="")
        if current != last_text:
            last_text = current
            stable_since = time.time()

        send_controls = visible(driver.find_elements(By.CSS_SELECTOR, "button[aria-label='Send']"))
        finished = generation_seen and not stop_controls and bool(send_controls)
        # Allow for layouts where the Stop control never exposes an aria-label.
        quietly_complete = bool(current) and time.time() - stable_since >= 8
        if current and ((finished and time.time() - stable_since >= 3) or quietly_complete):
            return current
        time.sleep(1)

    raise TimeoutException(f"Qwen chưa trả lời xong sau {timeout} giây.")


def save_debug(driver, directory: Path) -> None:
    try:
        (directory / "qwen_debug.html").write_text(driver.page_source, encoding="utf-8")
        driver.save_screenshot(str(directory / "qwen_debug.png"))
        print("Đã lưu qwen_debug.html và qwen_debug.png để kiểm tra lỗi.")
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, default=here / "0-2-0.wav")
    parser.add_argument("--output", type=Path, default=here / "qwen_transcription.txt")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--login-timeout", type=int, default=1200)
    parser.add_argument("--response-timeout", type=int, default=600)
    parser.add_argument("--profile-dir", type=Path, default=here / ".qwen_chrome_profile")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audio_path = args.audio.resolve()
    output_path = args.output.resolve()
    profile_dir = args.profile_dir.resolve()
    if not audio_path.is_file():
        print(f"Không tìm thấy audio: {audio_path}", file=sys.stderr)
        return 2

    profile_dir.mkdir(parents=True, exist_ok=True)
    options = ChromeOptions()
    options.add_argument(f"--user-data-dir={profile_dir}")
    options.add_argument("--start-maximized")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)

    driver = webdriver.Chrome(options=options)
    try:
        driver.get(QWEN_URL)
        wait_for_manual_login(driver, args.login_timeout)
        select_model(driver)
        upload_audio(driver, audio_path)
        result = send_and_wait(driver, args.prompt, args.response_timeout)
        output_path.write_text(result.strip() + "\n", encoding="utf-8")
        print(f"\nHoàn tất. Kết quả đã lưu tại: {output_path}")
        return 0
    except Exception as exc:
        print(f"\nLỖI: {exc}", file=sys.stderr)
        save_debug(driver, output_path.parent)
        return 1
    finally:
        driver.quit()


if __name__ == "__main__":
    raise SystemExit(main())
