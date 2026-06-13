from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image

from ocr_core import extract_ids_from_pil, iter_image_entries_from_zip_bytes
from xlsx_export import rows_to_xlsx_bytes


def _uploaded_entries(files):
    for uploaded in files:
        data = uploaded.getvalue()
        name = uploaded.name
        if name.lower().endswith(".zip"):
            try:
                yield from iter_image_entries_from_zip_bytes(data)
            except Exception:
                continue
        else:
            try:
                yield name, Image.open(BytesIO(data)).convert("RGB")
            except Exception:
                continue


def _rows_to_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(
        [
            {
                "Filename": row.get("Filename", ""),
                "Best ID": row.get("Best ID", ""),
                "ID(s) Found": row.get("ID(s) Found", ""),
            }
            for row in rows
        ]
    )
    return df


def main():
    st.set_page_config(page_title="ID Extractor", layout="wide")
    st.title("ID Extractor")
    st.write("Upload images or a ZIP file. The app extracts OneDash IDs and downloads the results.")

    uploaded = st.file_uploader(
        "Upload images or ZIP",
        type=["png", "jpg", "jpeg", "webp", "bmp", "tiff", "zip"],
        accept_multiple_files=True,
    )

    if not uploaded:
        st.info("Upload some images or a ZIP archive to get started.")
        return

    if st.button("Process and extract IDs"):
        entries = list(_uploaded_entries(uploaded))
        if not entries:
            st.error("No readable images were found in the upload.")
            return

        progress = st.progress(0)
        rows = []
        for i, (name, img) in enumerate(entries, start=1):
            try:
                ids = extract_ids_from_pil(img)
                rows.append(
                    {
                        "Filename": name,
                        "Best ID": ids[0] if ids else "",
                        "ID(s) Found": ", ".join(ids),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "Filename": name,
                        "Best ID": "",
                        "ID(s) Found": "",
                    }
                )
            progress.progress(int(i / len(entries) * 100))

        df = _rows_to_df(rows)
        st.success(f"Processed {len(df)} image(s).")
        st.dataframe(df, use_container_width=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        xlsx_bytes = rows_to_xlsx_bytes(rows)

        st.download_button("Download CSV", data=csv_bytes, file_name="extracted_ids.csv", mime="text/csv")
        st.download_button(
            "Download XLSX",
            data=xlsx_bytes,
            file_name="extracted_ids.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


if __name__ == "__main__":
    main()
