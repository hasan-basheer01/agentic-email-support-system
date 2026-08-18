import os
import gspread
from config.settings import GOOGLE_CREDENTIALS_FILE, SHEETS_NAME

def get_sheets_client():
    if not os.path.exists(GOOGLE_CREDENTIALS_FILE):
        return None
    try:
        gc = gspread.service_account(filename=GOOGLE_CREDENTIALS_FILE)
        sh = gc.open(SHEETS_NAME)
        return sh.sheet1
    except Exception as e:
        print(f"[Sheets Warning] Could not connect to Google Sheets: {e}")
        return None

def log_and_fetch_latest_query(sender: str, subject: str, query_text: str):
    sheet = get_sheets_client()
    if sheet:
        try:
            sheet.append_row([sender, subject, query_text])
            records = sheet.get_all_records()
            latest_record = records[-1] if records else {"Query": query_text}
            return latest_record.get("Query", query_text)
        except Exception as e:
            print(f"[Sheets Error] Logging failed: {e}. Falling back to direct input.")
    else:
        print("[Sheets Info] credentials.json not found. Bypassing Google Sheets logging.")

    return query_text