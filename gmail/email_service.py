import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD")

def send_customer_email(to_email: str, subject: str, body: str):
    if not SENDER_EMAIL or not SENDER_PASSWORD:
        raise ValueError("SENDER_EMAIL or SENDER_PASSWORD missing from environment variables.")

    # Clean up redundant subject line if present at the top of generated draft
    cleaned_body = body
    if cleaned_body.startswith("Subject:"):
        lines = cleaned_body.split("\n", 1)
        if len(lines) > 1:
            cleaned_body = lines[1].lstrip()

    # Construct structured MIME Message
    msg = MIMEMultipart()
    msg["From"] = SENDER_EMAIL
    msg["To"] = to_email
    msg["Subject"] = subject

    msg.attach(MIMEText(cleaned_body, "plain", "utf-8"))

    try:
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.send_message(msg)
        server.quit()
        print(f"[Gmail Service Dispatch] Email successfully sent to {to_email}.")
    except Exception as e:
        print(f"[Gmail Service Error] Failed to send email: {e}")