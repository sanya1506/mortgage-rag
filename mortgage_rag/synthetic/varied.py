"""Varied synthetic loan documents with ground truth, for the upload benchmark.

Unlike ``corpus.py`` (one fixed template per document type, used for the golden set), this generator
writes each document in one of four *styles* with randomly chosen phrasings, and in one of six upload
*formats* (PDF, Word, text, Markdown, scanned PDF, photo/TIFF), so answers can be checked on documents
the pipeline was not tuned on. Every fact's true value is recorded, plus questions in several phrasings
and questions about facts the document does not contain (which must be refused).

All names, companies and addresses are fictional.
"""

from __future__ import annotations

import io
import json
import random
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageFilter

from mortgage_rag.synthetic.corpus import CITIES, FIRST, LAST, STREETS, _amort
from mortgage_rag.synthetic.pdfwriter import FlowPDF

STYLES = ("us_note", "facility", "letter", "term_sheet")
FORMATS = ("pdf", "docx", "txt", "md", "scan_pdf", "photo")
LENDER_NAMES = [
    "Harborstone Home Finance, Inc.",
    "Copperline Federal Credit Union",
    "Evergreen Valley Mortgage Co.",
    "Tidewater Residential Lending LLC",
    "Summit Arch Bank, N.A.",
    "Lanternfield Savings Association",
]
STATES = {"OR": "Oregon", "NC": "North Carolina", "CO": "Colorado", "TX": "Texas", "GA": "Georgia",
          "WI": "Wisconsin", "FL": "Florida", "AZ": "Arizona", "PA": "Pennsylvania", "OH": "Ohio",
          "MN": "Minnesota", "CA": "California"}  # fmt: skip

# fact -> question phrasings (what a user would type after uploading one document)
QUESTIONS: dict[str, list[str]] = {
    "lender": ["Who is the lender?", "Which company is lending the money?"],
    "borrower": ["Who is the borrower?", "What is the borrower's name?"],
    "property_address": ["What is the property address?", "Where is the property located?"],
    "loan_amount": ["What is the loan amount?", "How much was borrowed?", "What is the principal amount of the loan?"],
    "interest_rate": [
        "What is the interest rate?",
        "What rate of interest applies to the loan?",
        "What's the annual interest rate on this mortgage?",
        "At what rate does interest accrue?",
    ],
    "term_years": ["What is the loan term?", "How many years is the loan for?"],
    "monthly_payment": [
        "What is the monthly payment?",
        "How much is the monthly principal and interest payment?",
        "What is the scheduled monthly instalment?",
    ],
    "first_payment_date": ["When is the first payment due?", "What is the first payment date?"],
    "maturity_date": ["What is the maturity date?", "When does the loan mature?", "When is the final payment due?"],
    "late_charge_pct": ["What is the late charge?", "How much is the late fee?", "What penalty applies if a payment is late?"],
    "grace_days": [
        "How many days is the grace period for late payments?",
        "How long after the due date before a late charge applies?",
    ],
    "prepayment": [
        "Is there a prepayment penalty?",
        "Can the borrower pay off the loan early without a fee?",
        "What happens if the borrower prepays the loan?",
    ],
    "escrow_monthly": ["What is the monthly escrow payment?", "How much is collected each month for escrow?"],
    "insurance_min": [
        "What is the minimum hazard insurance coverage required?",
        "How much homeowners insurance coverage must the borrower carry?",
    ],
    "appraised_value": ["What is the appraised value?", "What did the appraisal value the property at?"],
    "purchase_price": ["What is the purchase price?", "How much is the borrower paying for the property?"],
    "seller_credit": ["How much is the seller credit?", "What credit is the seller giving at closing?"],
    "origination_fee": ["What is the origination fee?", "How much is the loan origination charge?"],
    "closing_date": ["When is the closing date?", "On what date does the loan close?"],
    "governing_law": ["Which state's law governs the agreement?", "What is the governing law?"],
}  # fmt: skip
# Different wording for the same facts, used only on held-out documents (written before tuning), so the
# held-out score also measures paraphrases the matcher was never tuned on.
HOLDOUT_QUESTIONS: dict[str, list[str]] = {
    "lender": ["Name the lending institution.", "Who is providing this mortgage?"],
    "borrower": ["Who signed as the borrower?", "Who is taking out this loan?"],
    "property_address": ["What is the address of the home being financed?", "Which property secures the loan?"],
    "loan_amount": ["How big is the mortgage?", "What amount is being financed?"],
    "interest_rate": ["What is the note rate?", "How much interest is charged per year?"],
    "term_years": ["Over how many years is the loan repaid?", "How long is the mortgage term?"],
    "monthly_payment": ["How much do I pay every month for principal and interest?", "What is the regular payment amount?"],
    "first_payment_date": ["What date is the first installment due?", "When do payments start?"],
    "maturity_date": ["On what date is the loan fully repaid?", "What is the final maturity date of the loan?"],
    "late_charge_pct": ["What percentage is charged for a late payment?", "What is the fee for paying late?"],
    "grace_days": ["How many days late can a payment be before a fee is charged?", "What is the grace period?"],
    "prepayment": ["Is there a fee for paying the loan off early?", "Are there any prepayment charges?"],
    "escrow_monthly": ["What is the escrow amount per month?", "How much goes into escrow monthly?"],
    "insurance_min": ["What amount of hazard insurance is required?", "What is the required dwelling coverage?"],
    "appraised_value": ["What value did the appraiser give the home?", "What is the property's appraised market value?"],
    "purchase_price": ["What is the sale price of the home?", "What price is being paid for the house?"],
    "seller_credit": ["How much is the seller contributing toward closing costs?", "What is the amount of the seller concession?"],
    "origination_fee": ["What does the lender charge to originate the loan?", "What is the loan origination fee amount?"],
    "closing_date": ["What date does the transaction close?", "When is closing scheduled?"],
    "governing_law": ["Under which state's laws is this agreement governed?", "Which jurisdiction's law applies?"],
}  # fmt: skip
ABSENT_QUESTIONS = [
    "What are the monthly HOA dues?",
    "What is the borrower's annual income?",
    "Which flood zone is the property in?",
    "What is the name of the borrower's employer?",
    "How many bedrooms does the property have?",
    "Who is the listing real estate agent?",
    "What is the borrower's credit score?",
    "What is the year the house was built?",
]


@dataclass
class Fact:
    key: str
    kind: str  # money | percent | number | date | text
    value: Any  # float for money/percent/number, ISO date for date, display text for text
    accept: list[str] = field(default_factory=list)  # text: any of these (case-insensitive) = correct
    alts: list[float] = field(default_factory=list)  # number: other acceptable values (360 months)


@dataclass
class BenchDoc:
    doc_id: str
    loan_file_id: str
    style: str
    fmt: str
    filename: str
    facts: dict[str, Fact]
    questions: list[dict[str, str]] = field(default_factory=list)  # {question, fact|None}


# ------------------------------------------------------------------ formatting helpers
def _usd(x: float, rng: random.Random, style: str) -> str:
    s = f"{x:,.2f}"
    if style == "facility":
        return f"USD {s}"
    if style == "letter" and x == int(x) and rng.random() < 0.5:
        return f"${int(x):,}"
    return f"${s}"


def _date(d: date, style: str) -> str:
    month = d.strftime("%B")
    if style == "facility":
        return f"{d.day} {month} {d.year}"
    if style == "letter":
        return d.strftime("%m/%d/%Y")
    if style == "term_sheet":
        return d.isoformat()
    return f"{month} {d.day}, {d.year}"


def _pct(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".") + "%"


def _first_of_next_month(d: date, months: int = 1) -> date:
    y, m = d.year, d.month + months
    y += (m - 1) // 12
    return date(y, (m - 1) % 12 + 1, 1)


# ------------------------------------------------------------------ facts
def make_facts(rng: random.Random) -> dict[str, Any]:
    city, st, zip_ = rng.choice(CITIES)
    price = rng.randrange(240, 900) * 1000
    appraised = price + rng.choice([-15000, -5000, 0, 5000, 10000, 20000])
    loan = round(price * rng.choice([0.8, 0.85, 0.9, 0.95]) / 100) * 100
    rate = rng.choice([5.25, 5.5, 5.875, 6.0, 6.125, 6.25, 6.375, 6.5, 6.75, 6.99, 7.125, 7.25])
    years = rng.choice([15, 20, 30, 30, 30])
    closing = date(2026, 1, 1) + timedelta(days=rng.randrange(0, 330))
    first = _first_of_next_month(closing, 2)
    maturity = _first_of_next_month(first, years * 12 - 1)
    has_penalty = rng.random() < 0.35
    return dict(
        borrower=f"{rng.choice(FIRST)} {rng.choice(LAST)}",
        lender=rng.choice(LENDER_NAMES),
        street_no=rng.randrange(100, 9900),
        street=rng.choice(STREETS),
        city=city,
        state=st,
        zip=zip_,
        state_name=STATES[st],
        price=float(price),
        appraised=float(appraised),
        loan=float(loan),
        rate=rate,
        years=years,
        payment=round(_amort(loan, rate, years), 2),
        closing=closing,
        first=first,
        maturity=maturity,
        late_pct=rng.choice([3.0, 4.0, 5.0, 6.0]),
        grace=rng.choice([10, 15, 15, 15]),
        penalty_pct=rng.choice([1.0, 2.0, 3.0]) if has_penalty else None,
        penalty_years=rng.choice([2, 3, 5]),
        escrow=round(rng.uniform(180, 950), 2),
        insurance=float(rng.choice([250, 300, 350, 400, 450, 500, 600]) * 1000),
        seller_credit=float(rng.choice([1000, 1500, 2000, 2500, 3000, 4000, 5000])),
        origination=float(rng.choice([795, 995, 1250, 1500, 1750, 2000])),
        returned_fee=float(rng.choice([25, 30, 35])),
        tax_est=round(rng.uniform(120, 500), 2),
    )


def facts_of(f: dict[str, Any]) -> dict[str, Fact]:
    lender_core = f["lender"].split()[0]
    pre = (
        Fact("prepayment", "percent", f["penalty_pct"])
        if f["penalty_pct"]
        else Fact(
            "prepayment",
            "text",
            "no prepayment penalty",
            ["without", "no prepayment", "not subject", "no penalty", "free of", "any time", "none"],
        )
    )
    return {
        "lender": Fact("lender", "text", f["lender"], [lender_core]),
        "borrower": Fact("borrower", "text", f["borrower"], [f["borrower"].split()[-1]]),
        "property_address": Fact(
            "property_address",
            "text",
            f"{f['street_no']} {f['street']}",
            [f"{f['street_no']} {f['street'].split()[0]}"],
        ),
        "loan_amount": Fact("loan_amount", "money", f["loan"]),
        "interest_rate": Fact("interest_rate", "percent", f["rate"]),
        "term_years": Fact("term_years", "number", float(f["years"]), alts=[float(f["years"] * 12)]),
        "monthly_payment": Fact("monthly_payment", "money", f["payment"]),
        "first_payment_date": Fact("first_payment_date", "date", f["first"].isoformat()),
        "maturity_date": Fact("maturity_date", "date", f["maturity"].isoformat()),
        "late_charge_pct": Fact("late_charge_pct", "percent", f["late_pct"]),
        "grace_days": Fact("grace_days", "number", float(f["grace"])),
        "prepayment": pre,
        "escrow_monthly": Fact("escrow_monthly", "money", f["escrow"]),
        "insurance_min": Fact("insurance_min", "money", f["insurance"]),
        "appraised_value": Fact("appraised_value", "money", f["appraised"]),
        "purchase_price": Fact("purchase_price", "money", f["price"]),
        "seller_credit": Fact("seller_credit", "money", f["seller_credit"]),
        "origination_fee": Fact("origination_fee", "money", f["origination"]),
        "closing_date": Fact("closing_date", "date", f["closing"].isoformat()),
        "governing_law": Fact("governing_law", "text", f["state_name"], [f["state_name"]]),
    }


# ------------------------------------------------------------------ styles -> blocks
Block = tuple[str, Any]  # ("title"|"h"|"p"|"table", text or rows)


def _pick(rng: random.Random, *options: str) -> str:
    return rng.choice(options)


def blocks_for(style: str, f: dict[str, Any], rng: random.Random) -> list[Block]:
    u = lambda x: _usd(x, rng, style)  # noqa: E731
    d = lambda x: _date(x, style)  # noqa: E731
    addr = f"{f['street_no']} {f['street']}, {f['city']}, {f['state']} {f['zip']}"
    pen = f["penalty_pct"]
    if style == "us_note":
        prepay = (
            f"If Borrower prepays all or part of the principal within the first {f['penalty_years']} years, Borrower "
            f"will pay a prepayment penalty equal to {_pct(pen)} of the amount prepaid."
            if pen
            else _pick(rng, "Borrower may prepay this Note in whole or in part at any time without penalty.",
                       "Borrower has the right to make prepayments of principal at any time without paying a "
                       "prepayment charge.")
        )  # fmt: skip
        return [
            ("title", "PROMISSORY NOTE AND LOAN AGREEMENT"),
            ("h", "1. PARTIES"),
            (
                "p",
                f'This Note is made on {d(f["closing"])} (the closing date) between {f["borrower"]} ("Borrower") and {f["lender"]} '
                f'("Lender"). The loan is secured by the property at {addr} (the "Property").',
            ),
            ("h", "2. PRINCIPAL"),
            (
                "p",
                _pick(
                    rng,
                    f"In return for a loan that Borrower has received, Borrower promises to pay "
                    f'{u(f["loan"])} (the "Principal"), plus interest, to the order of Lender.',
                    f"The principal amount of the loan is {u(f['loan'])}.",
                ),
            ),
            ("h", "3. INTEREST"),
            (
                "p",
                _pick(
                    rng,
                    f"Interest will be charged on unpaid principal at a yearly rate of {_pct(f['rate'])}.",
                    f"The annual interest rate is {_pct(f['rate'])}, fixed for the life of the loan.",
                )
                + f" The interest rate shown on the initial Loan Estimate was {_pct(f['rate'] + 0.25)} and is "
                "superseded by this Note.",
            ),
            ("h", "4. PAYMENTS"),
            (
                "p",
                f"Borrower will pay principal and interest by making a payment of {u(f['payment'])} every month. "
                f"The first monthly payment is due on {d(f['first'])}. If amounts are still owed on "
                f'{d(f["maturity"])}, which is called the "Maturity Date", Borrower will pay them in full on that '
                f"date. The loan term is {f['years']} years.",
            ),
            ("h", "5. LATE CHARGES"),
            (
                "p",
                f"If Lender has not received the full amount of any monthly payment by the end of {f['grace']} "
                f"calendar days after the date it is due, Borrower will pay a late charge of {_pct(f['late_pct'])} "
                f"of the overdue payment. A returned payment fee of {u(f['returned_fee'])} applies to dishonoured "
                "payments.",
            ),
            ("h", "6. PREPAYMENT"),
            ("p", prepay),
            ("h", "7. ESCROW ITEMS"),
            (
                "p",
                f"Borrower will pay {u(f['escrow'])} each month into an escrow account for property taxes and "
                f"insurance. Property taxes alone are estimated at {u(f['tax_est'])} per month.",
            ),
            ("h", "8. PROPERTY INSURANCE"),
            (
                "p",
                f"Borrower shall keep the improvements insured against loss by fire and other hazards with "
                f"dwelling coverage of not less than {u(f['insurance'])}.",
            ),
            ("h", "9. PURCHASE AND VALUATION"),
            (
                "p",
                f"The purchase price of the Property is {u(f['price'])}. The appraisal states a market value of "
                f"{u(f['appraised'])}.",
            ),
            ("h", "10. CLOSING COSTS"),
            (
                "p",
                f"An origination fee of {u(f['origination'])} is charged at closing. The seller has agreed to a "
                f"seller credit of {u(f['seller_credit'])} toward Borrower's closing costs.",
            ),
            ("h", "11. GOVERNING LAW"),
            ("p", f"This Note is governed by the laws of the State of {f['state_name']}."),
        ]
    if style == "facility":
        prepay = (
            f"2.7 Prepayment. A prepayment fee of {_pct(pen)} of the amount prepaid applies to any voluntary "
            f"prepayment made during the first {f['penalty_years']} years."
            if pen
            else "2.7 Prepayment. The Borrower may discharge the outstanding balance in whole or in part at any "
                 "time without a prepayment premium."
        )  # fmt: skip
        return [
            ("title", "RESIDENTIAL CREDIT FACILITY AND SECURITY AGREEMENT"),
            ("h", "RECITALS"),
            ("p", f"This Agreement is entered into on {d(f['closing'])} by {f['lender']} (the \"Lender\") and "
                  f"{f['borrower']} (the \"Borrower\") in respect of the residential premises known as {addr}."),
            ("h", "ARTICLE I - FACILITY"),
            ("p", f"1.1 Facility. The Lender makes available a single-draw closed-end facility in the amount of "
                  f"{u(f['loan'])}. 1.2 Term. The facility amortises over {f['years'] * 12} monthly periods "
                  f"({f['years']} years)."),
            ("h", "ARTICLE II - INTEREST AND REPAYMENT"),
            ("p", f"2.1 Interest. Interest accrues on the outstanding principal at a fixed rate of {_pct(f['rate'])} "
                  f"per annum, calculated on a 365-day year. 2.2 Instalments. The scheduled monthly instalment of "
                  f"principal and interest is {u(f['payment'])}, the first falling due on {d(f['first'])}. "
                  f"2.3 Final repayment. All sums outstanding are repayable on the final maturity date of "
                  f"{d(f['maturity'])}."),
            ("p", f"2.6 Late payment. Where an instalment remains unpaid {f['grace']} days after its due date, a "
                  f"charge of {_pct(f['late_pct'])} of the overdue instalment is payable. The charge shall not be "
                  "compounded. " + prepay),
            ("h", "ARTICLE III - ESCROW AND INSURANCE"),
            ("p", f"3.1 Escrow. The monthly escrow component is {u(f['escrow'])}. 3.2 Insurance. The Borrower "
                  f"shall maintain hazard insurance with a dwelling coverage amount not less than {u(f['insurance'])}."),
            ("h", "ARTICLE IV - GENERAL"),
            ("p", f"4.1 Governing law. This Agreement is governed by the law of the State of {f['state_name']}. "
                  f"4.2 Costs. A dishonoured payment charge of {u(f['returned_fee'])} may be levied."),
            ("h", "SCHEDULE A - TRANSACTION PARTICULARS"),
            ("table", [["Item", "Particulars"],
                       ["Purchase consideration", u(f["price"])],
                       ["Appraised value", u(f["appraised"])],
                       ["Seller credit", u(f["seller_credit"])],
                       ["Arrangement (origination) fee", u(f["origination"])],
                       ["Completion (closing) date", d(f["closing"])]]),
        ]  # fmt: skip
    if style == "letter":
        prepay = (
            f"- Paying early: a prepayment penalty of {_pct(pen)} applies if you pay off the loan in the first "
            f"{f['penalty_years']} years."
            if pen
            else "- Paying early: you can pay off your loan early at any time with no prepayment penalty."
        )
        return [
            ("title", f"{f['lender']} - Loan Approval and Terms Summary"),
            ("p", f"Dear {f['borrower']},"),
            ("p", f"Congratulations! Your mortgage for the home at {addr} has been approved. Here is a summary of "
                  "your loan terms in plain language."),
            ("h", "YOUR LOAN"),
            ("p", f"- Amount you are borrowing: {u(f['loan'])}\n- Your interest rate: {_pct(f['rate'])} fixed\n"
                  f"- Loan term: {f['years']} years\n- Your monthly principal and interest payment: {u(f['payment'])}"),
            ("h", "IMPORTANT DATES"),
            ("p", f"- Closing date: {d(f['closing'])}\n- First payment due: {d(f['first'])}\n"
                  f"- Final payment (maturity) date: {d(f['maturity'])}"),
            ("h", "FEES AND CHARGES"),
            ("p", f"- Late fee: {_pct(f['late_pct'])} of the payment if it arrives more than {f['grace']} days late\n"
                  + prepay + f"\n- Origination fee: {u(f['origination'])}\n- Returned check fee: {u(f['returned_fee'])}"),
            ("h", "ESCROW AND INSURANCE"),
            ("p", f"- Monthly escrow payment (taxes and insurance): {u(f['escrow'])}\n"
                  f"- Minimum homeowners insurance coverage: {u(f['insurance'])}"),
            ("h", "THE PURCHASE"),
            ("p", f"- Purchase price: {u(f['price'])}\n- Appraised value: {u(f['appraised'])}\n"
                  f"- Seller credit toward your closing costs: {u(f['seller_credit'])}"),
            ("p", f"Your loan documents are governed by the laws of {f['state_name']}. Sincerely, {f['lender']}"),
        ]  # fmt: skip
    # term sheet: almost everything in one table
    prepay = (
        f"{_pct(pen)} of amount prepaid during first {f['penalty_years']} years"
        if pen
        else "None - may prepay any time"
    )
    return [
        ("title", "MORTGAGE LOAN TERM SHEET"),
        ("p", f"Prepared for {f['borrower']} by {f['lender']}. Indicative terms; subject to the executed loan documents."),
        ("table", [["Term", "Detail"],
                   ["Borrower", f["borrower"]],
                   ["Lender", f["lender"]],
                   ["Property address", addr],
                   ["Loan amount", u(f["loan"])],
                   ["Interest rate", f"{_pct(f['rate'])} fixed"],
                   ["Loan term", f"{f['years']} years"],
                   ["Monthly P&I payment", u(f["payment"])],
                   ["Closing date", d(f["closing"])],
                   ["First payment date", d(f["first"])],
                   ["Maturity date", d(f["maturity"])],
                   ["Late charge", f"{_pct(f['late_pct'])} after {f['grace']} days"],
                   ["Prepayment penalty", prepay],
                   ["Monthly escrow", u(f["escrow"])],
                   ["Minimum hazard insurance", u(f["insurance"])],
                   ["Purchase price", u(f["price"])],
                   ["Appraised value", u(f["appraised"])],
                   ["Seller credit", u(f["seller_credit"])],
                   ["Origination fee", u(f["origination"])],
                   ["Governing law", f["state_name"]]]),
    ]  # fmt: skip


# ------------------------------------------------------------------ renderers
def _render_pdf(blocks: list[Block], path: Path) -> None:
    pdf = FlowPDF(footer="Fictional document for testing")
    for kind, val in blocks:
        if kind == "title":
            pdf.title(val)
        elif kind == "h":
            pdf.heading(val)
        elif kind == "table":
            pdf.table(val)
        else:
            for line in str(val).split("\n"):
                pdf.para(line)
    pdf.save(path)


def _render_docx(blocks: list[Block], path: Path) -> None:
    import docx

    d = docx.Document()
    for kind, val in blocks:
        if kind == "title":
            d.add_heading(val, 0)
        elif kind == "h":
            d.add_heading(val.title() if val.isupper() else val, 1)
        elif kind == "table":
            t = d.add_table(rows=len(val), cols=len(val[0]))
            for r, row in enumerate(val):
                for c, cell in enumerate(row):
                    t.cell(r, c).text = cell
        else:
            for line in str(val).split("\n"):
                d.add_paragraph(line)
    d.save(path)


def _render_text(blocks: list[Block], path: Path, markdown: bool) -> None:
    out: list[str] = []
    for kind, val in blocks:
        if kind == "title":
            out += [f"# {val}" if markdown else val.upper(), ""]
        elif kind == "h":
            out += [f"## {val}" if markdown else val.upper(), ""]
        elif kind == "table":
            out += [f"{row[0]}: {row[1]}" for row in val[1:]] + [""]
        else:
            out += [str(val), ""]
    path.write_text("\n".join(out), encoding="utf-8")


def _scan_pages(pdf_path: Path, rng: random.Random, dpi: int = 170) -> list[Image.Image]:
    imgs = []
    with pymupdf.open(str(pdf_path)) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
            img = img.rotate(rng.uniform(-0.6, 0.6), expand=False, fillcolor=255)
            img = img.filter(ImageFilter.GaussianBlur(0.4))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=70)
            imgs.append(Image.open(io.BytesIO(buf.getvalue())))
    return imgs


def render(blocks: list[Block], fmt: str, out: Path, rng: random.Random) -> Path:
    """Write ``blocks`` in ``fmt``; returns the written file (the name carries the right extension)."""
    if fmt == "docx":
        path = out.with_suffix(".docx")
        _render_docx(blocks, path)
    elif fmt in ("txt", "md"):
        path = out.with_suffix(f".{fmt}")
        _render_text(blocks, path, markdown=fmt == "md")
    else:
        pdf = out.with_suffix(".pdf")
        _render_pdf(blocks, pdf)
        if fmt == "pdf":
            return pdf
        pages = _scan_pages(pdf, rng)
        pdf.unlink()
        if fmt == "scan_pdf":
            path = out.with_name(out.name + "_scan.pdf")
            doc = pymupdf.open()
            for img in pages:
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=75)
                p = doc.new_page(width=612, height=792)
                p.insert_image(p.rect, stream=buf.getvalue())
            doc.save(str(path))
        else:  # photo: single PNG when it fits on one page, else a multi-page TIFF
            if len(pages) == 1:
                path = out.with_name(out.name + "_photo.png")
                pages[0].save(path)
            else:
                path = out.with_name(out.name + "_photo.tiff")
                pages[0].save(path, save_all=True, append_images=pages[1:], compression="tiff_deflate")
    return path


# ------------------------------------------------------------------ bench set
def generate(out_dir: Path, n_docs: int = 24, seed: int = 101, holdout: bool = False) -> list[BenchDoc]:
    """``n_docs`` documents cycling through every style x format, with questions. Writes manifest.json.

    ``holdout`` uses HOLDOUT_QUESTIONS (paraphrases never used for tuning) instead of QUESTIONS."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs: list[BenchDoc] = []
    for i in range(n_docs):
        style = STYLES[i % len(STYLES)]
        fmt = FORMATS[(i // len(STYLES) + i) % len(FORMATS)]
        f = make_facts(rng)
        doc_id = f"S{seed}-{i + 1:02d}"
        path = render(blocks_for(style, f, rng), fmt, out_dir / f"{doc_id}_{style}", rng)
        facts = facts_of(f)
        bank = HOLDOUT_QUESTIONS if holdout else QUESTIONS
        qs = [{"question": q, "fact": k} for k, phr in bank.items() for q in phr]
        qs += [{"question": q, "fact": None} for q in rng.sample(ABSENT_QUESTIONS, 4)]
        docs.append(BenchDoc(doc_id, f"UP-{doc_id}", style, fmt, path.name, facts, qs))
    manifest = [dict(asdict(d), facts={k: asdict(v) for k, v in d.facts.items()}) for d in docs]
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return docs
