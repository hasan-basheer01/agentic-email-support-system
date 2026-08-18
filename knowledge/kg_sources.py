import os
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai.knowledge.source.pdf_knowledge_source import PDFKnowledgeSource

# Dynamically resolve path to knowledge/credit-card-policy.pdf
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_FILE_NAME = "credit-card-policy.pdf"
PDF_PATH = os.path.join(BASE_DIR, PDF_FILE_NAME)

# Verify existence before initializing
if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"PDF source file missing at expected location: {PDF_PATH}")

# ------------------------------------------------------------------
# 1. KG-RAG Knowledge Source (Entity-Relation Rules)
# ------------------------------------------------------------------
kg_rule_source = StringKnowledgeSource(
    content="""
    HDFC BANK CREDIT CARD POLICY ENTITIES & KNOWLEDGE GRAPH TRIPLES:

    [Standard Credit Limits]
    - [Minimum Credit Limit] -> [Amount] -> [INR 10,000]
    - [Maximum Credit Limit] -> [Amount] -> [INR 50 Lakhs (Higher approved on case-to-case basis)]
    - [Interest Free Credit Period] -> [Duration] -> [Up to 55 days]

    [Interest Rates & Annual Charges by Variant]
    - [Classic Cards] -> [Products] -> [Freedom, MoneyBack+, Business MoneyBack, Small Business MoneyBack]
    - [Classic Cards] -> [Interest Rate] -> [Up to 3.75% per month (45% per annum)]
    - [Classic Cards] -> [Cash Limit] -> [Up to 40% of overall credit limit]
    
    - [Premium & Cobrand Cards] -> [Products] -> [Millennia, Times, IOCL]
    - [Premium & Cobrand Cards] -> [Interest Rate] -> [Starting at 3.75% per month (45% per annum)]
    
    - [Super Premium Cards] -> [Products] -> [Infinia, Regalia, Diners Privilege, Diners Black, Doctor's Regalia, BizBlack, BizPower]
    - [Super Premium Cards (Infinia, Diners Black, BizBlack Metal)] -> [Interest Rate] -> [1.99% per month (23.88% per annum)]
    - [All Other Retail Variants] -> [Interest Rate] -> [Up to 3.75% per month (45.00% per annum)]
    
    - [Retail Cards] -> [Annual Fees] -> [Nil to INR 12,500]
    - [Corporate / T&E Cards] -> [Annual Fees] -> [Nil to INR 999]
    - [Corporate / T&E Cards] -> [Interest Rate] -> [1.99% to 3.50% per month (23.88% to 42% per annum)]

    [Customer Support & Grievance Escalation Matrix]
    - [Level 1 Phone Support] -> [India] -> [1800 1600 / 1800 2600]
    - [Level 1 Phone Support] -> [Overseas] -> [+91 22 61606160]
    - [Imperia / Infinia / Diners Black Priority Care] -> [Phone] -> [+91 22 61717606]
    - [Email Support] -> [General Cards] -> [customerservices.cards@hdfc.bank.in]
    - [Email Support] -> [Corporate Cards] -> [corporateassist@hdfc.bank.in]
    - [Email Support] -> [Mis-selling / Harassment] -> [cardsales.complaint@hdfc.bank.in / 044-61084900]
    - [Level 2 Grievance Redressal Officer] -> [Name] -> [Mr. Shanmugasundar R]
    - [Level 2 Grievance Redressal Officer] -> [Phone] -> [044-61084900 (Mon-Fri 9:30 AM to 5:30 PM)]
    - [Postal Address] -> [Grievance Redressal Cell] -> [HDFC Bank Cards Division, Door No. 94 SP, Estate Bus Stand, Wavin Main Road, Mogappair West, Chennai 600058]

    [Operational Rules & Penalties]
    - [Card Closure Timeline] -> [Turnaround Time] -> [7 working days post receipt of request]
    - [Card Closure Delay Compensation] -> [Penalty] -> [INR 500 per day of delay payable to customer]
    - [Inactivated Card Closure] -> [Timeline] -> [Closed automatically post 30 days of issuance if unactivated]
    - [Unused Card Closure] -> [Timeline] -> [Closed after 1 year of non-usage with 30 days advance notice]
    - [Lost Card Liability] -> [Reporting Window] -> [Zero liability if loss reported within 48 hours]
    - [Unauthorized Card Issuance Compensation] -> [Penalty] -> [Reversal of charges + twice the value of charges reversed]
    """
)

# ------------------------------------------------------------------
# 2. PDF Knowledge Source
# ------------------------------------------------------------------
pdf_policy_source = PDFKnowledgeSource(
    file_paths=[PDF_FILE_NAME]
)