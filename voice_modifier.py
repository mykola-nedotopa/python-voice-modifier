import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import librosa


EFFECTS = {
    "1": "female",
    "2": "elderly",
    "3": "narrator",
    "4": "monster",
    "5": "deep",
    "6": "chipmunk",
    "7": "robot",
    "8": "demon",
    "9": "echo",
}


OUTPUT_DIR = Path("output")


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """
    Нормалізуємо звук, щоб не було перевантаження/хрипу.
    """
    if audio.size == 0:
        return audio

    max_value = np.max(np.abs(audio))

    if max_value == 0:
        return audio

    return audio / max_value * 0.95


def add_echo(audio: np.ndarray, sample_rate: int, delay_ms: int = 160, decay: float = 0.35) -> np.ndarray:
    """
    Додаємо просте ехо.
    delay_ms — затримка ехо в мілісекундах.
    decay — сила ехо.
    """
    delay_samples = int(sample_rate * delay_ms / 1000)

    echo_audio = np.zeros_like(audio)

    if delay_samples < len(audio):
        echo_audio[delay_samples:] = audio[:-delay_samples] * decay

    return audio + echo_audio


def tremolo(audio: np.ndarray, sample_rate: int, frequency: float = 8.0, depth: float = 0.45) -> np.ndarray:
    """
    Ефект легкого "тремтіння" голосу.
    """
    t = np.arange(len(audio)) / sample_rate
    modulation = 1.0 - depth * (0.5 * (1.0 + np.sin(2 * np.pi * frequency * t)))
    return audio * modulation


def simple_lowpass(audio: np.ndarray, strength: int = 7) -> np.ndarray:
    """
    Просте згладжування високих частот.
    Робить голос м'якшим / старішим / глухішим.
    """
    if len(audio) == 0 or strength <= 1:
        return audio

    kernel = np.ones(strength) / strength
    return np.convolve(audio, kernel, mode="same")


def simple_highpass(audio: np.ndarray, strength: int = 9, mix: float = 0.45) -> np.ndarray:
    """
    Дуже просте підсвічування високих частот.
    Робить голос трохи яскравішим.
    """
    if len(audio) == 0:
        return audio

    low = simple_lowpass(audio, strength=strength)
    high = audio - low
    return audio + high * mix


def add_breath_noise(audio: np.ndarray, amount: float = 0.012) -> np.ndarray:
    """
    Додає легкий шум/дихання.
    Для старшого або грубішого голосу.
    """
    rng = np.random.default_rng(42)
    noise = rng.normal(0, amount, size=len(audio))

    # Шум сильніше там, де є голос, а не повна тиша
    voice_mask = np.clip(np.abs(audio) * 5, 0, 1)

    return audio + noise * voice_mask


def slow_down(audio: np.ndarray, rate: float = 0.92) -> np.ndarray:
    """
    Трохи сповільнює голос.
    rate < 1.0 — повільніше.
    rate > 1.0 — швидше.
    """
    return librosa.effects.time_stretch(y=audio, rate=rate)


def pitch_shift_mono(audio: np.ndarray, sample_rate: int, steps: float) -> np.ndarray:
    """
    Міняємо висоту голосу.
    Додатне значення — вище.
    Від’ємне — нижче.
    """
    return librosa.effects.pitch_shift(
        y=audio,
        sr=sample_rate,
        n_steps=steps
    )


def process_channel(audio: np.ndarray, sample_rate: int, effect: str) -> np.ndarray:
    """
    Обробка одного аудіоканалу.
    """

    if effect == "chipmunk":
        # Вищий мультяшний голос
        audio = pitch_shift_mono(audio, sample_rate, steps=5)

    elif effect == "deep":
        # Нижчий голос
        audio = pitch_shift_mono(audio, sample_rate, steps=-5)

    elif effect == "demon":
        # Низький голос + ехо
        audio = pitch_shift_mono(audio, sample_rate, steps=-7)
        audio = add_echo(audio, sample_rate, delay_ms=180, decay=0.45)

    elif effect == "robot":
        # Тремтіння + трохи нижчий голос
        audio = pitch_shift_mono(audio, sample_rate, steps=-2)
        audio = tremolo(audio, sample_rate, frequency=18, depth=0.65)

    elif effect == "echo":
        # Просто ехо
        audio = add_echo(audio, sample_rate, delay_ms=220, decay=0.5)

    elif effect == "female":
        # Умовно жіночий профіль:
        # трохи вище, яскравіше, без сильного "мультяшного" ефекту
        audio = pitch_shift_mono(audio, sample_rate, steps=3.5)
        audio = simple_highpass(audio, strength=9, mix=0.35)

    elif effect == "elderly":
        # Умовно голос людини похилого віку:
        # нижче, повільніше, м'якше, трохи шуму і тремтіння
        audio = pitch_shift_mono(audio, sample_rate, steps=-2.5)
        audio = slow_down(audio, rate=0.90)
        audio = simple_lowpass(audio, strength=9)
        audio = tremolo(audio, sample_rate, frequency=5, depth=0.18)
        audio = add_breath_noise(audio, amount=0.01)

    elif effect == "narrator":
        # Умовний дикторський голос:
        # нижче, рівніше, легке ехо
        audio = pitch_shift_mono(audio, sample_rate, steps=-1.5)
        audio = simple_lowpass(audio, strength=3)
        audio = add_echo(audio, sample_rate, delay_ms=90, decay=0.18)

    elif effect == "monster":
        # Монстр / дуже низький профіль
        audio = pitch_shift_mono(audio, sample_rate, steps=-9)
        audio = add_echo(audio, sample_rate, delay_ms=230, decay=0.55)
        audio = tremolo(audio, sample_rate, frequency=9, depth=0.35)
        audio = simple_lowpass(audio, strength=11)

    else:
        raise ValueError(f"Невідомий ефект: {effect}")

    return normalize_audio(audio)


def process_audio(input_file: str, output_file: str, effect: str) -> None:
    """
    Основна функція: читаємо файл, застосовуємо ефект, записуємо результат.
    """
    audio, sample_rate = sf.read(input_file)

    if audio.size == 0:
        print(f"Вхідний WAV-файл порожній: {input_file}")
        print("Спочатку згенеруй тестовий голос через 't' або запиши звук через 'r'.")
        return

    # Якщо файл моно
    if audio.ndim == 1:
        processed = process_channel(audio, sample_rate, effect)

    # Якщо файл стерео — обробляємо кожен канал окремо
    else:
        channels = []
        for channel_index in range(audio.shape[1]):
            channel = audio[:, channel_index]
            processed_channel = process_channel(channel, sample_rate, effect)
            channels.append(processed_channel)

        # Вирівнюємо довжину каналів, бо pitch_shift може трохи змінити розмір
        min_length = min(len(ch) for ch in channels)
        channels = [ch[:min_length] for ch in channels]

        processed = np.stack(channels, axis=1)

    sf.write(output_file, processed, sample_rate)

    print(f"Готово! Ефект: {effect}")
    print(f"Вхідний файл: {input_file}")
    print(f"Результат: {output_file}")


def build_output_name(input_file: str, effect: str) -> str:
    """
    Створюємо назву вихідного файлу автоматично
    і складаємо результат у папку output/.

    Наприклад:
    input.wav + female = output/input_female.wav
    """
    OUTPUT_DIR.mkdir(exist_ok=True)

    path = Path(input_file)
    output_path = OUTPUT_DIR / f"{path.stem}_{effect}{path.suffix}"

    return str(output_path)


def show_menu() -> None:
    print("\n=== Voice Modifier ===")
    print("Обери ефект:")
    print("1 - female   | умовно жіночий голос")
    print("2 - elderly  | голос людини похилого віку")
    print("3 - narrator | дикторський голос")
    print("4 - monster  | монстр")
    print("5 - deep     | низький голос")
    print("6 - chipmunk | високий мультяшний голос")
    print("7 - robot    | робот")
    print("8 - demon    | демон")
    print("9 - echo     | ехо")
    print("0 - all      | зробити всі ефекти одразу")
    print("t - test     | згенерувати тестовий input.wav голосом Windows")
    print("r - record   | записати новий input.wav з мікрофона")
    print("d - devices  | показати аудіопристрої")
    print("o - open     | відкрити папку output")
    print("c - clear    | очистити папку output")
    print("q - exit     | вихід")


def open_audio_file(file_path: str) -> None:
    """
    Відкриває аудіофайл стандартним плеєром Windows.
    """
    path = Path(file_path)

    if not path.exists():
        print(f"Не можу відкрити файл, бо його не знайдено: {file_path}")
        return

    try:
        os.startfile(str(path.resolve()))
    except Exception as error:
        print(f"Не вдалося відкрити файл: {error}")


def open_output_folder() -> None:
    """
    Відкриває папку output.
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    os.startfile(str(OUTPUT_DIR.resolve()))


def clear_output_folder() -> None:
    """
    Видаляє всі WAV-файли з папки output.
    """
    OUTPUT_DIR.mkdir(exist_ok=True)

    wav_files = list(OUTPUT_DIR.glob("*.wav"))

    if not wav_files:
        print("Папка output вже порожня.")
        return

    print(f"Знайдено файлів для видалення: {len(wav_files)}")
    answer = input("Точно очистити output? y/n: ").strip().lower()

    if answer not in ["y", "yes", "т", "так", "д", "да", "+"]:
        print("Ок, нічого не видаляю.")
        return

    for file in wav_files:
        file.unlink()

    print("Папку output очищено.")


def list_audio_devices() -> None:
    """
    Показує доступні аудіопристрої.
    Окремо підсвічує пристрої, які можуть записувати звук.
    """
    print("\n=== Усі аудіопристрої ===")
    devices = sd.query_devices()
    print(devices)

    print("\n=== Пристрої запису / мікрофони ===")

    found_input_device = False

    for index, device in enumerate(devices):
        if device["max_input_channels"] > 0:
            found_input_device = True
            print(
                f"{index}: {device['name']} "
                f"| input channels: {device['max_input_channels']} "
                f"| default samplerate: {int(device['default_samplerate'])}"
            )

    if not found_input_device:
        print("Мікрофонів не знайдено. Підключи мікрофон або гарнітуру.")


def choose_input_device() -> int | None:
    """
    Дає користувачу вибрати мікрофон зі списку.
    """
    devices = sd.query_devices()

    input_devices = []

    for index, device in enumerate(devices):
        if device["max_input_channels"] > 0:
            input_devices.append((index, device))

    if not input_devices:
        print("Мікрофонів не знайдено.")
        return None

    print("\nДоступні мікрофони:")

    for index, device in input_devices:
        print(f"{index}: {device['name']}")

    device_text = input("Введи номер мікрофона або Enter для першого зі списку: ").strip()

    if not device_text:
        return input_devices[0][0]

    try:
        device_id = int(device_text)
    except ValueError:
        print("Номер пристрою має бути числом.")
        return None

    valid_ids = [index for index, _ in input_devices]

    if device_id not in valid_ids:
        print("Такого мікрофона немає у списку.")
        return None

    return device_id


def record_from_microphone(output_file: str = "input.wav", duration: int = 5, sample_rate: int = 44100) -> None:
    """
    Записує звук з мікрофона у WAV-файл.
    """
    device_id = choose_input_device()

    if device_id is None:
        print("Запис скасовано, бо мікрофон не вибрано.")
        return

    print(f"\nЗапис почнеться зараз.")
    print(f"Мікрофон device id: {device_id}")
    print(f"Тривалість: {duration} секунд")
    print("Говори в мікрофон...")

    try:
        recording = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=device_id,
        )

        sd.wait()

        sf.write(output_file, recording, sample_rate)

        print(f"Готово! Запис збережено у файл: {output_file}")

    except Exception as error:
        print(f"Не вдалося записати звук з мікрофона: {error}")


def audio_file_has_sound(file_path: str, min_duration_seconds: float = 0.2) -> bool:
    """
    Перевіряє, чи WAV-файл реально містить звук.
    Це потрібно, бо Windows TTS інколи створює порожній WAV для тексту мовою,
    для якої в системі немає голосу.
    """
    path = Path(file_path)

    if not path.exists() or path.stat().st_size == 0:
        return False

    try:
        info = sf.info(str(path))
        min_frames = int(info.samplerate * min_duration_seconds)
        return info.frames >= min_frames
    except Exception:
        return False


def generate_synthetic_test_voice(output_file: str = "input.wav", sample_rate: int = 44100) -> None:
    """
    Резервний тестовий голос без Windows TTS.
    Це не слова, а голосоподібний звук для перевірки ефектів.
    """
    def make_envelope(n: int, attack: float = 0.03, release: float = 0.08) -> np.ndarray:
        env = np.ones(n)
        attack_samples = min(int(attack * sample_rate), n)
        release_samples = min(int(release * sample_rate), n)

        if attack_samples > 0:
            env[:attack_samples] = np.linspace(0, 1, attack_samples)

        if release_samples > 0:
            env[-release_samples:] = np.linspace(1, 0, release_samples)

        return env

    def synth_vowel(duration: float, f0: float, formants: tuple[int, int, int]) -> np.ndarray:
        n = int(duration * sample_rate)
        t = np.arange(n) / sample_rate
        f0_t = f0 * (1 + 0.018 * np.sin(2 * np.pi * 4.5 * t))
        phase = 2 * np.pi * np.cumsum(f0_t) / sample_rate

        signal = np.zeros(n)
        max_harmonic = int(4000 / f0)

        for harmonic in range(1, max_harmonic + 1):
            frequency = harmonic * f0
            amplitude = 1.0 / harmonic
            formant_gain = 0.15

            for formant in formants:
                bandwidth = 120 + formant * 0.08
                formant_gain += np.exp(-0.5 * ((frequency - formant) / bandwidth) ** 2)

            signal += amplitude * formant_gain * np.sin(harmonic * phase)

        signal *= make_envelope(n)
        signal /= np.max(np.abs(signal)) + 1e-9
        return signal

    def silence(duration: float) -> np.ndarray:
        return np.zeros(int(duration * sample_rate))

    parts = [
        synth_vowel(0.55, 125, (730, 1090, 2440)),
        silence(0.12),
        synth_vowel(0.50, 145, (530, 1840, 2480)),
        silence(0.10),
        synth_vowel(0.60, 118, (270, 2290, 3010)),
        silence(0.14),
        synth_vowel(0.55, 135, (570, 840, 2410)),
        silence(0.12),
        synth_vowel(0.65, 122, (300, 870, 2240)),
    ]

    audio = np.concatenate(parts)
    audio = normalize_audio(audio)
    sf.write(output_file, audio, sample_rate)

    print(f"Готово! Резервний тестовий звук збережено у файл: {output_file}")


def run_windows_tts(text: str, output_file: str) -> bool:
    """
    Пробує згенерувати WAV через вбудований голос Windows.
    Повертає True тільки якщо файл справді містить звук.
    """
    output_path = Path(output_file).resolve()

    if output_path.exists():
        output_path.unlink()

    safe_text = text.replace("'", "''")
    safe_output = str(output_path).replace("'", "''")

    powershell_script = f"""
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.SetOutputToWaveFile('{safe_output}')
$synth.Speak('{safe_text}')
$synth.Dispose()
"""

    try:
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                powershell_script,
            ],
            check=True,
        )
    except Exception as error:
        print(f"Windows TTS не спрацював: {error}")
        return False

    return audio_file_has_sound(output_file)


def generate_test_voice(output_file: str = "input.wav") -> None:
    """
    Генерує тестовий голосовий input.wav через вбудований голос Windows.
    Якщо Windows створив порожній WAV, пробує англійський текст.
    Якщо і це не вдалося — створює резервний синтетичний звук.
    """
    text = input(
        "Введи текст для озвучки або натисни Enter для стандартного тексту: "
    ).strip()

    default_text = "Hello Mykola. This is a test voice for Python voice modifier."

    if not text:
        text = default_text

    if run_windows_tts(text, output_file):
        print(f"Готово! Тестовий голос збережено у файл: {output_file}")
        return

    print("Windows створив порожній або некоректний WAV.")
    print("Ймовірно, для цього тексту немає встановленого голосу в Windows.")

    if text != default_text:
        print("Пробую англійський тестовий текст...")

        if run_windows_tts(default_text, output_file):
            print(f"Готово! Англійський тестовий голос збережено у файл: {output_file}")
            return

    print("Переходжу на резервний синтетичний тестовий звук.")
    generate_synthetic_test_voice(output_file)

def ask_to_open_file(file_path: str) -> None:
    """
    Питає користувача, чи відкрити створений файл.
    """
    answer = input("Відкрити файл зараз? y/n: ").strip().lower()

    if answer in ["y", "yes", "т", "так", "д", "да", "+"]:
        open_audio_file(file_path)
    else:
        print("Ок, файл не відкриваю.")


def run_interactive() -> None:
    """
    Інтерактивний режим.
    Запускається, якщо користувач просто вводить:
    python voice_modifier.py
    """
    print("Запущено інтерактивний режим.")

    input_file = input(
        "Вкажи WAV-файл або натисни Enter для input.wav, або q для виходу: "
    ).strip()

    if input_file.lower() == "q":
        print("Вихід.")
        return

    if not input_file:
        input_file = "input.wav"

    if not Path(input_file).exists():
        print(f"Файл не знайдено: {input_file}")
        print("Меню все одно відкривається.")
        print("Можеш натиснути 't', щоб згенерувати тестовий input.wav.")
        print("Або 'r', щоб записати звук з мікрофона, коли він буде підключений.")
        input_file = None

    while True:
        show_menu()
        choice = input("\nТвій вибір: ").strip().lower()

        if choice == "q":
            print("Вихід.")
            break

        if choice == "t":
            generate_test_voice("input.wav")
            input_file = "input.wav"
            ask_to_open_file(input_file)
            continue

        if choice == "d":
            list_audio_devices()
            continue

        if choice == "r":
            duration_text = input("Скільки секунд записувати? Enter = 5: ").strip()

            if duration_text:
                try:
                    duration = int(duration_text)
                except ValueError:
                    print("Тривалість має бути числом. Наприклад: 5")
                    continue
            else:
                duration = 5

            record_from_microphone("input.wav", duration=duration)

            if Path("input.wav").exists():
                input_file = "input.wav"

            continue

        if choice == "o":
            open_output_folder()
            continue

        if choice == "c":
            clear_output_folder()
            continue

        if choice == "0":
            if not input_file or not Path(input_file).exists():
                print("Немає вхідного WAV-файлу.")
                print("Спочатку натисни 't' для тестового голосу або 'r' для запису.")
                continue

            print("\nСтворюю всі ефекти...")

            created_files = []

            for effect in EFFECTS.values():
                output_file = build_output_name(input_file, effect)
                process_audio(input_file, output_file, effect)
                created_files.append(output_file)

            print("\nГотово! Всі ефекти створені.")

            answer = input("Відкрити папку з результатами? y/n: ").strip().lower()

            if answer in ["y", "yes", "т", "так", "д", "да", "+"]:
                os.startfile(str(OUTPUT_DIR.resolve()))

            continue

        effect = EFFECTS.get(choice)

        if not effect:
            print("Невірний вибір. Спробуй ще раз.")
            continue

        if not input_file or not Path(input_file).exists():
            print("Немає вхідного WAV-файлу.")
            print("Спочатку натисни 't' для тестового голосу або 'r' для запису.")
            continue

        output_file = build_output_name(input_file, effect)
        process_audio(input_file, output_file, effect)

        print(f"\nМожеш прослухати файл: {output_file}")
        ask_to_open_file(output_file)


def main():
    """
    Є два режими роботи:

    1. Старий режим через команду:
       python voice_modifier.py input.wav output_deep.wav --effect deep

    2. Новий інтерактивний режим:
       python voice_modifier.py
    """

    if len(sys.argv) == 1:
        run_interactive()
        return

    parser = argparse.ArgumentParser(description="Простий модифікатор голосу на Python")

    parser.add_argument("input", help="Шлях до вхідного WAV-файлу")
    parser.add_argument("output", help="Шлях до вихідного WAV-файлу")
    parser.add_argument(
        "--effect",
        choices=[
            "chipmunk",
            "deep",
            "demon",
            "robot",
            "echo",
            "female",
            "elderly",
            "narrator",
            "monster",
        ],
        default="deep",
        help="Ефект голосу"
    )

    args = parser.parse_args()

    process_audio(args.input, args.output, args.effect)


if __name__ == "__main__":
    main()
