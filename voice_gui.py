import os
import subprocess
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from voice_modifier import EFFECTS, OUTPUT_DIR, build_output_name, process_audio


def open_file(file_path: str) -> None:
    path = Path(file_path)

    if path.exists():
        os.startfile(str(path.resolve()))
    else:
        messagebox.showerror("Помилка", f"Файл не знайдено:\n{file_path}")


def open_output_folder() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    os.startfile(str(OUTPUT_DIR.resolve()))


def generate_test_voice(text: str, output_file: str = "input.wav") -> bool:
    """
    Генерує тестовий input.wav через Windows TTS.
    Краще працює з англійським текстом.
    """
    if not text.strip():
        text = "Hello Mykola. This is a test voice for Python voice modifier."

    output_path = Path(output_file).resolve()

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

        return Path(output_file).exists() and Path(output_file).stat().st_size > 1000

    except Exception:
        return False


class VoiceModifierApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Voice Modifier")
        self.root.geometry("620x420")
        self.root.resizable(False, False)

        self.input_file = tk.StringVar(value="input.wav")
        self.selected_effect = tk.StringVar(value="female")
        self.test_text = tk.StringVar(
            value="Hello Mykola. This is a test voice for Python voice modifier."
        )

        self.build_ui()

    def build_ui(self) -> None:
        title = tk.Label(
            self.root,
            text="Python Voice Modifier",
            font=("Segoe UI", 18, "bold")
        )
        title.pack(pady=12)

        file_frame = tk.LabelFrame(self.root, text="Input WAV file", padx=10, pady=10)
        file_frame.pack(fill="x", padx=16, pady=8)

        file_entry = tk.Entry(file_frame, textvariable=self.input_file, width=55)
        file_entry.grid(row=0, column=0, padx=5, pady=5)

        browse_button = tk.Button(
            file_frame,
            text="Choose file",
            command=self.choose_file
        )
        browse_button.grid(row=0, column=1, padx=5, pady=5)

        test_frame = tk.LabelFrame(self.root, text="Generate test voice", padx=10, pady=10)
        test_frame.pack(fill="x", padx=16, pady=8)

        test_entry = tk.Entry(test_frame, textvariable=self.test_text, width=65)
        test_entry.grid(row=0, column=0, padx=5, pady=5)

        test_button = tk.Button(
            test_frame,
            text="Generate input.wav",
            command=self.generate_test_input
        )
        test_button.grid(row=1, column=0, sticky="w", padx=5, pady=5)

        effect_frame = tk.LabelFrame(self.root, text="Effects", padx=10, pady=10)
        effect_frame.pack(fill="x", padx=16, pady=8)

        effects = list(EFFECTS.values())

        effect_box = ttk.Combobox(
            effect_frame,
            textvariable=self.selected_effect,
            values=effects,
            state="readonly",
            width=30
        )
        effect_box.grid(row=0, column=0, padx=5, pady=5)

        apply_button = tk.Button(
            effect_frame,
            text="Apply selected effect",
            command=self.apply_selected_effect,
            width=24
        )
        apply_button.grid(row=0, column=1, padx=5, pady=5)

        all_button = tk.Button(
            effect_frame,
            text="Create all effects",
            command=self.create_all_effects,
            width=24
        )
        all_button.grid(row=0, column=2, padx=5, pady=5)

        bottom_frame = tk.Frame(self.root)
        bottom_frame.pack(fill="x", padx=16, pady=16)

        open_output_button = tk.Button(
            bottom_frame,
            text="Open output folder",
            command=open_output_folder,
            width=22
        )
        open_output_button.pack(side="left", padx=5)

        quit_button = tk.Button(
            bottom_frame,
            text="Exit",
            command=self.root.destroy,
            width=12
        )
        quit_button.pack(side="right", padx=5)

        self.status_label = tk.Label(
            self.root,
            text="Ready.",
            anchor="w",
            font=("Segoe UI", 10)
        )
        self.status_label.pack(fill="x", padx=18, pady=8)

    def choose_file(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Choose WAV file",
            filetypes=[("WAV files", "*.wav")]
        )

        if file_path:
            self.input_file.set(file_path)
            self.status_label.config(text=f"Selected file: {file_path}")

    def generate_test_input(self) -> None:
        text = self.test_text.get()

        self.status_label.config(text="Generating test voice...")
        self.root.update_idletasks()

        ok = generate_test_voice(text, "input.wav")

        if ok:
            self.input_file.set("input.wav")
            self.status_label.config(text="Generated input.wav")
            messagebox.showinfo("Готово", "Тестовий input.wav створено.")
        else:
            self.status_label.config(text="Failed to generate input.wav")
            messagebox.showerror(
                "Помилка",
                "Не вдалося створити input.wav. Спробуй англійський текст."
            )

    def apply_selected_effect(self) -> None:
        input_file = self.input_file.get().strip()
        effect = self.selected_effect.get().strip()

        if not input_file or not Path(input_file).exists():
            messagebox.showerror("Помилка", "Спочатку обери або створи input.wav.")
            return

        self.status_label.config(text=f"Processing effect: {effect}...")
        self.root.update_idletasks()

        try:
            output_file = build_output_name(input_file, effect)
            process_audio(input_file, output_file, effect)

            self.status_label.config(text=f"Created: {output_file}")

            answer = messagebox.askyesno(
                "Готово",
                f"Файл створено:\n{output_file}\n\nВідкрити його?"
            )

            if answer:
                open_file(output_file)

        except Exception as error:
            self.status_label.config(text="Error.")
            messagebox.showerror("Помилка", str(error))

    def create_all_effects(self) -> None:
        input_file = self.input_file.get().strip()

        if not input_file or not Path(input_file).exists():
            messagebox.showerror("Помилка", "Спочатку обери або створи input.wav.")
            return

        self.status_label.config(text="Creating all effects...")
        self.root.update_idletasks()

        try:
            for effect in EFFECTS.values():
                output_file = build_output_name(input_file, effect)
                process_audio(input_file, output_file, effect)

            self.status_label.config(text="All effects created.")

            answer = messagebox.askyesno(
                "Готово",
                "Усі ефекти створено.\n\nВідкрити папку output?"
            )

            if answer:
                open_output_folder()

        except Exception as error:
            self.status_label.config(text="Error.")
            messagebox.showerror("Помилка", str(error))


def main():
    root = tk.Tk()
    app = VoiceModifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
