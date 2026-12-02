import customtkinter as ctk


def launch_app() -> None:
    """Launch the Hindi Bharati Braille desktop application."""
    app = ctk.CTk()
    app.title("Hindi Bharati Braille OCR & Offline Speech")
    app.geometry("960x640")
    label = ctk.CTkLabel(app, text="Hindi Bharati Braille Reader — Ready")
    label.pack(pady=40)
    app.mainloop()


if __name__ == "__main__":
    launch_app()
