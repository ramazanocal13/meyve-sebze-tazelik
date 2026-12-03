"""Open a photo from the computer and show the trained model's prediction."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from image_annotations import annotate_photo, apply_photo_feedback
from predict_mobile import load_predictor, predict_image


class ProducePredictorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Meyve Sebze Tazelik Tahmini")
        self.root.geometry("900x610")
        self.root.minsize(760, 520)
        self.predictor: dict | None = None
        self.preview_image = None

        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")

        outer = ttk.Frame(root, padding=22)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Meyve ve sebze fotoğrafı", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text="Bilgisayarından bir fotoğraf seç. Model görüntüyü analiz edip tahminini gösterecek.",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(5, 16))

        content = ttk.Frame(outer)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        photo_panel = ttk.LabelFrame(content, text="Seçilen fotoğraf", padding=12)
        photo_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        photo_panel.rowconfigure(0, weight=1)
        photo_panel.columnconfigure(0, weight=1)
        self.photo_label = ttk.Label(photo_panel, text="Henüz fotoğraf seçilmedi", anchor="center")
        self.photo_label.grid(row=0, column=0, sticky="nsew")
        self.path_label = ttk.Label(photo_panel, text="", wraplength=360)
        self.path_label.grid(row=1, column=0, sticky="ew", pady=(10, 0))

        result_panel = ttk.LabelFrame(content, text="Model sonucu", padding=18)
        result_panel.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        result_panel.columnconfigure(0, weight=1)
        ttk.Label(result_panel, text="Ürün türü", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w")
        self.product_var = tk.StringVar(value="Fotoğraf bekleniyor")
        ttk.Label(result_panel, textvariable=self.product_var, font=("Segoe UI", 18, "bold"), wraplength=330).grid(
            row=1, column=0, sticky="w", pady=(2, 14)
        )
        ttk.Label(result_panel, text="Görünür tazelik", font=("Segoe UI", 10, "bold")).grid(row=2, column=0, sticky="w")
        self.freshness_var = tk.StringVar(value="—")
        ttk.Label(result_panel, textvariable=self.freshness_var, font=("Segoe UI", 13), wraplength=330).grid(
            row=3, column=0, sticky="w", pady=(2, 14)
        )
        ttk.Label(result_panel, text="Tahmini kalan süre", font=("Segoe UI", 10, "bold")).grid(row=4, column=0, sticky="w")
        self.days_var = tk.StringVar(value="—")
        ttk.Label(result_panel, textvariable=self.days_var, font=("Segoe UI", 13), wraplength=330).grid(
            row=5, column=0, sticky="w", pady=(2, 14)
        )
        self.confidence_var = tk.StringVar(value="")
        ttk.Label(result_panel, textvariable=self.confidence_var, wraplength=330).grid(row=6, column=0, sticky="w")
        ttk.Label(
            result_panel,
            text="Gün tahmini yaklaşık bir referanstır. Görsel tahmin tek başına yenebilirlik veya gıda güvenliğini doğrulamaz.",
            wraplength=330,
            foreground="#555555",
        ).grid(row=7, column=0, sticky="sw", pady=(18, 0))

        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=(16, 0))
        ttk.Button(controls, text="Fotoğraf seç ve tahmin et", command=self.choose_photo).pack(side="left")
        self.status_var = tk.StringVar(value="Hazır")
        ttk.Label(controls, textvariable=self.status_var).pack(side="left", padx=14)

    def choose_photo(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Meyve veya sebze fotoğrafı seç",
            filetypes=[
                ("Görsel dosyaları", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("Tüm dosyalar", "*.*"),
            ],
        )
        if not file_path:
            return

        path = Path(file_path)
        try:
            with Image.open(path) as image:
                preview = ImageOps.contain(image.convert("RGB"), (390, 390))
                self.preview_image = ImageTk.PhotoImage(preview)
            self.photo_label.configure(image=self.preview_image, text="")
            self.status_var.set("Model yükleniyor…" if self.predictor is None else "Fotoğraf analiz ediliyor…")
            self.root.update_idletasks()
            if self.predictor is None:
                model_dir = Path(__file__).resolve().parent / "models" / "mobile_baseline"
                self.predictor = load_predictor(model_dir)
            result = predict_image(path, self.predictor)
            result = apply_photo_feedback(path, result)
            annotated_path, rotten_count = annotate_photo(path, result)
            self.path_label.configure(
                text=f"Sonuç fotoğrafı: {annotated_path}\nRotten sınıfına giren meyve kutusu: {rotten_count}"
            )
            with Image.open(annotated_path) as image:
                preview = ImageOps.contain(image.convert("RGB"), (390, 390))
                self.preview_image = ImageTk.PhotoImage(preview)
            self.photo_label.configure(image=self.preview_image, text="")
            self.show_result(result)
            self.status_var.set("Sonuç fotoğrafın üzerine yazıldı")
        except Exception as exc:
            self.status_var.set("Tahmin yapılamadı")
            messagebox.showerror("Fotoğraf tahmin edilemedi", str(exc), parent=self.root)

    def show_result(self, result: dict) -> None:
        instances = result.get("fruit_instances", [])
        if instances:
            self.product_var.set(f"Elma · {len(instances)} adet algılandı")
            labels = {"Fresh": "Taze tahmini", "Semi_Fresh": "Tazeliği azalmış", "Rotten": "Bozulma belirtisi"}
            instance_rows = []
            for item in instances:
                status = "Belirsiz" if item.get("freshness_uncertain") else labels.get(
                    item["freshness_label"], item["freshness_label"]
                )
                instance_rows.append(
                    f"Elma {item['index']}: {status} (%{item['freshness_confidence'] * 100:.1f})"
                )
            self.freshness_var.set("\n".join(instance_rows))
            self.confidence_var.set("Kutular her elma için ayrı tazelik güvenini gösterir.")
        else:
            self.product_var.set(result["product"])
            self.freshness_var.set(result["freshness"])
            confidence = (
                f"Ürün güveni: %{result['product_confidence'] * 100:.1f}  ·  "
                f"Tazelik güveni: %{result['freshness_confidence'] * 100:.1f}"
            )
            self.confidence_var.set(confidence)

        manual_feedback = result.get("manual_feedback")
        remaining = result["remaining_days_estimate"]
        if manual_feedback:
            self.days_var.set(f"Kullanıcı düzeltmesi: en çok {manual_feedback['remaining_days_max']} gün")
        elif remaining is not None:
            if remaining == 0:
                self.days_var.set("0 gün — bozulma belirtisi algılandı")
            else:
                self.days_var.set(f"Yaklaşık {remaining:g} gün")
        elif result["product_confidence"] < 0.50 or result["freshness_confidence"] < 0.50:
            self.days_var.set("Güven düşük; süre tahmini gösterilmiyor")
        elif not result["shelf_life_supported"]:
            self.days_var.set("Bu ürün için gün etiketi yok; süre tahmini verilmedi")
        else:
            self.days_var.set("Süre tahmini oluşturulamadı")


def main() -> None:
    root = tk.Tk()
    ProducePredictorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
