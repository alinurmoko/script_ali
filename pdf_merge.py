import os
import re
from pypdf import PdfWriter

def natural_sort_key(filename):
    """
    Kunci sortir natural: angka diurutkan sebagai angka (bukan string),
    sehingga '2.pdf' muncul sebelum '10.pdf'.
    Huruf kapital/kecil disamakan agar urutan konsisten.
    """
    parts = re.split(r'(\d+)', filename.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def gabungkan_pdf(folder_path, output_name="hasil_gabungan.pdf"):
    # Validasi folder
    if not os.path.isdir(folder_path):
        print(f"Folder tidak ditemukan: {folder_path}")
        return

    # Ambil semua file .pdf di folder (case-insensitive)
    files = [f for f in os.listdir(folder_path)
             if f.lower().endswith(".pdf")]

    if not files:
        print("Tidak ada file PDF di folder ini.")
        return

    # Urutkan dengan natural sort
    files.sort(key=natural_sort_key)

    print("\nUrutan penggabungan:")
    for i, f in enumerate(files, 1):
        print(f"  {i}. {f}")

    # Gabungkan
    writer = PdfWriter()
    for f in files:
        full_path = os.path.join(folder_path, f)
        try:
            writer.append(full_path)
        except Exception as e:
            print(f"Gagal membaca {f}: {e}")

    output_path = os.path.join(folder_path, output_name)
    with open(output_path, "wb") as out:
        writer.write(out)
    writer.close()

    print(f"\nBerhasil! File tersimpan di: {output_path}")


if __name__ == "__main__":
    folder = input("Masukkan path folder berisi file PDF: ").strip().strip('"').strip("'")
    gabungkan_pdf(folder)