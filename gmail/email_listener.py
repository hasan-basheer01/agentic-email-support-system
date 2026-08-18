import os
import sys
import time
import email
from email.header import decode_header
import imaplib
from dotenv import load_dotenv

# Resolve project root and .env location
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV_PATH = os.path.join(PROJECT_ROOT, ".env")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

load_dotenv(dotenv_path=ENV_PATH)

from main import run_email_agentic_system

IMAP_SERVER = os.getenv("IMAP_SERVER", "imap.gmail.com")
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD")
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "30"))

# Automated senders/keywords to ignore
IGNORED_SENDER_PATTERNS = [
    "no-reply",
    "noreply",
    "classroom.google.com",
    "notification",
    "mailer-daemon",
    "alison.com",
]

def is_automated_email(sender_address: str) -> bool:
    sender_lower = sender_address.lower()
    return any(pattern in sender_lower for pattern in IGNORED_SENDER_PATTERNS)

def decode_subject(raw_subject: str) -> str:
    """Decodes MIME encoded email subject headers."""
    if not raw_subject:
        return "No Subject"
    decoded_fragments = decode_header(raw_subject)
    subject_parts = []
    for fragment, encoding in decoded_fragments:
        if isinstance(fragment, bytes):
            subject_parts.append(fragment.decode(encoding or "utf-8", errors="ignore"))
        else:
            subject_parts.append(str(fragment))
    return "".join(subject_parts)

def listen_and_process():
    if not SENDER_EMAIL or not SENDER_PASSWORD:
        raise ValueError(f"SENDER_EMAIL or SENDER_PASSWORD missing from .env file at {ENV_PATH}.")

    print(f"[Listener Started] Polling inbox for {SENDER_EMAIL} every {POLL_INTERVAL} seconds...")

    while True:
        mail = None
        email_to_process = None

        try:
            # Re-establish IMAP connection per poll cycle
            mail = imaplib.IMAP4_SSL(IMAP_SERVER)
            mail.login(SENDER_EMAIL, SENDER_PASSWORD)
            mail.select("inbox")

            # Search for unread emails
            status, messages = mail.search(None, "UNSEEN")
            email_ids = messages[0].split()

            if email_ids:
                print(f"\n[Inbox Alert] Found {len(email_ids)} unread message(s) pending.")

                # Process strictly ONE message at a time per polling loop
                e_id = email_ids[0]

                _, msg_data = mail.fetch(e_id, "(RFC822)")
                for response_part in msg_data:
                    if isinstance(response_part, tuple):
                        msg = email.message_from_bytes(response_part[1])
                        sender = email.utils.parseaddr(msg["From"])[1]
                        raw_subject = msg.get("Subject", "")
                        subject = decode_subject(raw_subject)

                        # Immediately mark current email as read (\Seen)
                        mail.store(e_id, "+FLAGS", "\\Seen")

                        if is_automated_email(sender):
                            print(f"[Skipping] Automated email detected from: {sender}")
                            break

                        # Extract plain text body
                        body = ""
                        if msg.is_multipart():
                            for part in msg.walk():
                                if part.get_content_type() == "text/plain":
                                    body = part.get_payload(decode=True).decode(errors="ignore")
                                    break
                        else:
                            body = msg.get_payload(decode=True).decode(errors="ignore")

                        email_to_process = {
                            "sender": sender,
                            "subject": subject,
                            "body": body.strip()
                        }
                        break

        except Exception as e:
            print(f"[Listener Error] {e}")

        finally:
            if mail:
                try:
                    mail.close()
                    mail.logout()
                except Exception:
                    pass

        # Hand off to execution pipeline outside IMAP session to prevent socket timeouts
        if email_to_process:
            print(f"\n[Processing Inquiry] From: {email_to_process['sender']} | Subject: {email_to_process['subject']}")
            run_email_agentic_system(
                email_to_process["sender"],
                email_to_process["subject"],
                email_to_process["body"]
            )

        time.sleep(POLL_INTERVAL)

if __name__ == "__main__":
    listen_and_process()