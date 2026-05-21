import datetime
import json
from dataclasses import dataclass
import numpy as np
import pandas as pd
from google import genai
# client = genai.Client(api_key="AIzaSyCQf-JtRHaZ_xLlL4Hs1nTZabYoWy5Ssx4")

# ==========================================
# 1. MODEL DATA (DATACLASSES)
# ==========================================
@dataclass
class TicketBeforeModel:
    ticket_id: str
    subject: str
    message: str
    channel: str
    created_at: str
    text_for_model: str
    char_count: int = 0  # Perbaikan typo sintaks dari : 0 menjadi : int = 0


@dataclass
class TicketOutputModel:
    ticket_id: str
    category: str
    priority: str
    route_to: str  # Menambahkan field route_to sesuai rule bisnis sebelumnya
    reason: str
    suggested_reply: str
    created_at: str


# ==========================================
# 2. IO FUNCTIONS (READ DATA)
# ==========================================
def read_tickets() -> pd.DataFrame:
    with open("tickets.json", "r") as file:
        data = json.load(file)
    return pd.DataFrame(data)


def read_triage_config():
    with open("triage_config.json", "r") as file:
        data = json.load(file)

    df_categories = pd.DataFrame(data["allowed_categories"], columns=["category"])
    df_priorities = pd.DataFrame(data["allowed_priorities"], columns=["priority"])
    df_reply_style = pd.DataFrame([data["reply_style"]])
    df_routing_rules = pd.DataFrame(
        list(data["routing_rules"].items()), columns=["category", "queue"]
    )

    return df_categories, df_priorities, df_reply_style, df_routing_rules


# ==========================================
# 3. TRANSFORMATION & PROCESSING
# ==========================================
def ticket_normalized(df: pd.DataFrame) -> pd.DataFrame:
    # Salin dataframe agar tidak merubah data asli secara tidak sengaja (best practice)
    df = df.copy()

    # Langkah 1: Bersihkan & Normalisasi kolom string yang ada
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            print(f"Normalizing column: {col}")
            df[col] = df[col].astype(str).str.normalize("NFKD")
            df[col] = df[col].replace({"nan": np.nan, "None": np.nan})

    # Langkah 2: Isi data kosong di subject & message dengan string kosong agar tidak error saat digabung
    subjects = df["subject"].fillna("").astype(str).str.strip()
    messages = df["message"].fillna("").astype(str).str.strip()

    # Langkah 3: Gabungkan kolom secara DETERMINISTIK (Vectorized approach, jauh lebih cepat)
    df["text_for_model"] = "Subject: " + subjects + " Message: " + messages

    # Langkah 4: Hitung character count secara otomatis
    df["char_count"] = df["text_for_model"].str.len()

    return df


# ==========================================
# 4. EXECUTION
# ==========================================
if __name__ == "__main__":
    # Load dan Triage data
    tickets_df = read_tickets()
    tickets_cleaned = ticket_normalized(tickets_df)

    # Cetak hasil verifikasi beneran per baris
    print("\n--- Hasil Text For Model (3 Baris Terakhir) ---")
    for idx, text in enumerate(tickets_cleaned["text_for_model"].tail(3), 1):
        print(f"Ticket {idx}: {text}")

    # Menampilkan 5 data terakhir dalam bentuk DataFrame view
    print("\n--- DataFrame Tail ---")
    print(tickets_cleaned.tail())
    #Step 3
