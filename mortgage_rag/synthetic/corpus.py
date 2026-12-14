"""Synthetic (fictional) mortgage corpus generator.

All names, addresses, SSNs (900-series, never issued) and numbers are invented. Produces
``<out>/<loan_file_id>/*.pdf`` plus ``<out>/manifest.json`` holding ground-truth facts and the
page on which each fact appears (found by searching the generated PDF), used by tests and the
golden evaluation set.
"""

from __future__ import annotations

import io
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageFilter

from mortgage_rag.synthetic.pdfwriter import FlowPDF

FIRST = [
    "Avery",
    "Jordan",
    "Morgan",
    "Riley",
    "Casey",
    "Quinn",
    "Taylor",
    "Rowan",
    "Emerson",
    "Harper",
    "Sawyer",
    "Logan",
]
LAST = [
    "Whitfield",
    "Okonkwo",
    "Lindqvist",
    "Marchetti",
    "Delacroix",
    "Brennan",
    "Castellanos",
    "Hargrove",
    "Nakamura",
    "Abernathy",
    "Vasquez-Hale",
    "Prescott",
]
STREETS = [
    "Juniper Ridge Rd",
    "Old Mill Ln",
    "Harbor View Dr",
    "Cedar Hollow Ct",
    "Maple Crest Ave",
    "Stonebridge Way",
    "Willow Bend Blvd",
    "Larkspur St",
    "Granite Falls Dr",
    "Sycamore Pl",
    "Bluebell Ter",
    "Foxglove Cir",
]
CITIES = [
    ("Fairhaven", "OR", "97401"),
    ("Millbrook", "NC", "27511"),
    ("Lakewood Springs", "CO", "80226"),
    ("Riverton", "TX", "75034"),
    ("Ashford", "GA", "30092"),
    ("Brookfield", "WI", "53005"),
    ("Clearwater Bay", "FL", "33765"),
    ("Pinecrest", "AZ", "85254"),
    ("Summit Hill", "PA", "19380"),
    ("Westbury", "OH", "43017"),
    ("Elm Grove", "MN", "55347"),
    ("Bayside", "CA", "94402"),
]
LENDERS = ["Northwind Home Lending, N.A.", "Bluestone Mortgage Company", "Prairie Federal Savings Bank"]
SERVICERS = ["Keystone Loan Servicing LLC", "Northwind Home Lending, N.A.", "Meridian Servicing Corp."]
TITLE_COS = ["Granite Shield Title Insurance Company", "Harborline Title Guaranty Co."]
APPRAISERS = ["Elena Voss, SRA (Cert. #RA-55821)", "Marcus Bell, Certified Residential (Cert. #CR-30917)"]

PROGRAMS = [
    # (mortgage_type label, program text, term_years, arm)
    ("conventional_fixed", "Conventional Conforming 30-Year Fixed Rate", 30, False),
    ("arm", "5/1 Adjustable Rate Mortgage (SOFR-indexed)", 30, True),
    ("fha", "FHA-Insured 30-Year Fixed Rate", 30, False),
    ("va", "VA-Guaranteed 30-Year Fixed Rate", 30, False),
    ("jumbo", "Jumbo Non-Conforming 30-Year Fixed Rate", 30, False),
    ("balloon", "7-Year Balloon Mortgage (30-Year Amortization)", 7, False),
]


@dataclass
class LoanFacts:
    loan_file_id: str
    borrower: str
    co_borrower: str | None
    ssn: str
    loan_number: str
    lender: str
    servicer: str
    title_company: str
    appraiser: str
    address: str
    mortgage_type: str
    program: str
    term_years: int
    is_arm: bool
    loan_amount: int
    interest_rate: float
    monthly_payment: float
    sale_price: int
    appraised_value: int
    credit_score: int
    dti: float
    ltv: float
    has_prepayment_penalty: bool
    prepayment_text: str
    has_balloon: bool
    balloon_amount: int | None
    balloon_due: str | None
    loan_status: str
    escrow_monthly: float
    title_policy_amount: int
    note_date: str
    maturity_date: str
    first_payment_date: str
    expected_risk_tier: str
    pages: dict[str, dict[str, int]] = field(default_factory=dict)  # fact -> {filename, page}
    files: list[str] = field(default_factory=list)


def _money(x: float) -> str:
    return f"${x:,.2f}"


def _amort(principal: float, rate: float, years: int) -> float:
    r, n = rate / 100 / 12, years * 12
    return principal * r / (1 - (1 + r) ** -n)


def risk_tier(credit: int, ltv: float, dti: float, balloon: bool, status: str) -> str:
    """Rule-based risk tier shared by the generator (ground truth) and the classifier."""
    points = 0
    points += 2 if credit < 640 else 1 if credit < 700 else 0
    points += 2 if ltv > 95 else 1 if ltv > 80 else 0
    points += 2 if dti > 45 else 1 if dti > 36 else 0
    points += 1 if balloon else 0
    points += 3 if status in {"delinquent", "default"} else 0
    return "high" if points >= 4 else "medium" if points >= 2 else "low"


def make_facts(n_files: int = 12, seed: int = 7) -> list[LoanFacts]:
    rng = random.Random(seed)
    facts: list[LoanFacts] = []
    statuses = [
        "current",
        "current",
        "current",
        "delinquent",
        "paid_off",
        "current",
        "default",
        "current",
        "current",
        "delinquent",
        "current",
        "current",
    ]
    for i in range(n_files):
        mtype, program, term, is_arm = PROGRAMS[i % len(PROGRAMS)]
        city, state, zipc = CITIES[i % len(CITIES)]
        borrower = f"{FIRST[i % 12]} {LAST[(i * 5) % 12]}"
        co = f"{FIRST[(i + 6) % 12]} {LAST[(i * 5) % 12]}" if i % 3 == 0 else None
        sale = rng.randrange(260, 980) * 1000
        if mtype == "jumbo":
            sale = rng.randrange(1150, 1600) * 1000
        # Some appraisals come in under contract price (comparison use case).
        appraised = sale + rng.choice([-25000, -12000, 0, 5000, 15000, 30000]) if i % 4 else sale - 18000
        down_pct = {"fha": 3.5, "va": 0.0}.get(mtype, rng.choice([5, 10, 20, 25]))
        loan_amount = round(sale * (1 - down_pct / 100) / 100) * 100
        rate = round(rng.uniform(5.25, 7.75), 3)
        amort_years = 30
        payment = _amort(loan_amount, rate, amort_years)
        credit = rng.randrange(600, 815)
        dti = round(rng.uniform(22, 49), 1)
        ltv = round(loan_amount / min(sale, appraised) * 100, 1)
        has_balloon = mtype == "balloon" or i == 9  # one non-"balloon program" file also has a balloon rider
        has_prepay = i in {1, 4, 5, 8, 10}
        year = 2019 + (i % 6)
        note_date = f"{year}-0{1 + i % 9}-15"
        first_pay = f"{year}-{(1 + i % 9) + 1:02d}-01"
        balloon_due = f"{year + (7 if mtype == 'balloon' else 10)}-0{1 + i % 9}-01" if has_balloon else None
        balloon_amount = None
        if has_balloon:
            # remaining balance after 84 or 120 payments
            k = 84 if mtype == "balloon" else 120
            r = rate / 100 / 12
            bal = loan_amount * (1 + r) ** k - payment * ((1 + r) ** k - 1) / r
            balloon_amount = round(bal)
        maturity = balloon_due or f"{year + term}-0{1 + i % 9}-01"
        prepay_text = (
            "If Borrower makes a full or partial prepayment of principal within the first thirty-six (36) "
            "months after the Note Date, Borrower shall pay a prepayment penalty equal to three percent (3%) "
            "of the amount prepaid during the first year, two percent (2%) during the second year, and one "
            "percent (1%) during the third year. No prepayment penalty applies after the third anniversary."
            if has_prepay
            else "Borrower has the right to make payments of principal at any time before they are due. "
            "Borrower may make a full prepayment or partial prepayments without paying any prepayment charge."
        )
        status = statuses[i % len(statuses)]
        facts.append(
            LoanFacts(
                loan_file_id=f"LF-{1001 + i}",
                borrower=borrower,
                co_borrower=co,
                ssn=f"9{rng.randrange(10, 99)}-{rng.randrange(10, 99)}-{rng.randrange(1000, 9999)}",
                loan_number=f"77{rng.randrange(10**7, 10**8)}",
                lender=LENDERS[i % 3],
                servicer=SERVICERS[(i + 1) % 3],
                title_company=TITLE_COS[i % 2],
                appraiser=APPRAISERS[i % 2],
                address=f"{100 + i * 37} {STREETS[i]}, {city}, {state} {zipc}",
                mortgage_type=mtype,
                program=program,
                term_years=term,
                is_arm=is_arm,
                loan_amount=loan_amount,
                interest_rate=rate,
                monthly_payment=round(payment, 2),
                sale_price=sale,
                appraised_value=appraised,
                credit_score=credit,
                dti=dti,
                ltv=ltv,
                has_prepayment_penalty=has_prepay,
                prepayment_text=prepay_text,
                has_balloon=has_balloon,
                balloon_amount=balloon_amount,
                balloon_due=balloon_due,
                loan_status=status,
                escrow_monthly=round(rng.uniform(280, 940), 2),
                title_policy_amount=loan_amount,
                note_date=note_date,
                maturity_date=maturity,
                first_payment_date=first_pay,
                expected_risk_tier=risk_tier(credit, ltv, dti, has_balloon, status),
            )
        )
    return facts


BOILERPLATE = [
    (
        "GOVERNING LAW",
        "This Agreement shall be governed by federal law and the law of the jurisdiction in which "
        "the Property is located. All rights and obligations contained in this Agreement are subject to any "
        "requirements and limitations of Applicable Law.",
    ),
    (
        "NOTICES",
        "All notices given by Borrower or Lender in connection with this Agreement must be in writing. "
        "Any notice to Borrower shall be deemed to have been given when mailed by first class mail or when "
        "actually delivered to Borrower's notice address.",
    ),
    (
        "SEVERABILITY",
        "In the event that any provision or clause of this Agreement conflicts with Applicable Law, "
        "such conflict shall not affect other provisions of this Agreement which can be given effect without "
        "the conflicting provision.",
    ),
    (
        "HAZARD OR PROPERTY INSURANCE",
        "Borrower shall keep the improvements now existing or hereafter erected on "
        "the Property insured against loss by fire, hazards included within the term extended coverage, and any "
        "other hazards including earthquakes and floods, for which Lender requires insurance.",
    ),
    (
        "OCCUPANCY",
        "Borrower shall occupy, establish, and use the Property as Borrower's principal residence within "
        "sixty days after the execution of the Security Instrument and shall continue to occupy the Property as "
        "Borrower's principal residence for at least one year after the date of occupancy.",
    ),
    (
        "PRESERVATION AND MAINTENANCE OF PROPERTY",
        "Borrower shall not destroy, damage or impair the Property, allow "
        "the Property to deteriorate or commit waste on the Property. Lender or its agent may make reasonable "
        "entries upon and inspections of the Property.",
    ),
    (
        "TRANSFER OF THE PROPERTY",
        "If all or any part of the Property or any Interest in the Property is sold or "
        "transferred without Lender's prior written consent, Lender may require immediate payment in full of all "
        "sums secured by the Security Instrument.",
    ),
    (
        "WAIVERS",
        "Borrower and any other person who has obligations under this Agreement waive the rights of "
        "Presentment and Notice of Dishonor. Presentment means the right to require the Lender to demand payment "
        "of amounts due.",
    ),
]


def _loan_agreement(f: LoanFacts, path: Path) -> int:
    pdf = FlowPDF(footer=f"Loan Agreement - Loan No. {f.loan_number}")
    pdf.title("RESIDENTIAL MORTGAGE LOAN AGREEMENT AND PROMISSORY NOTE")
    pdf.para(f"Loan Number: {f.loan_number}    Note Date: {f.note_date}    Loan File: {f.loan_file_id}")
    pdf.heading("1. PARTIES AND DEFINITIONS")
    borrowers = f.borrower + (f" and {f.co_borrower}" if f.co_borrower else "")
    pdf.para(
        f'This Agreement is made between {borrowers} ("Borrower"), Social Security Number {f.ssn}, and '
        f'{f.lender} ("Lender"). Capitalized terms have the meanings given in this Section.'
    )
    pdf.heading("2. PROPERTY")
    pdf.para(
        f"The loan is secured by a first-lien Security Instrument on the real property located at "
        f'{f.address} (the "Property").'
    )
    pdf.heading("3. BORROWER'S PROMISE TO PAY; LOAN AMOUNT")
    pdf.para(
        f"In return for a loan that Borrower has received, Borrower promises to pay U.S. "
        f'{_money(f.loan_amount)} (this amount is called the "Principal"), plus interest, to the order '
        f"of Lender. The loan program is: {f.program}."
    )
    pdf.heading("4. INTEREST")
    if f.is_arm:
        pdf.para(
            f"Interest will be charged on unpaid principal at an initial yearly rate of "
            f"{f.interest_rate:.3f}%. The interest rate may change on the first day of the 61st month and "
            "every 12th month thereafter. Each new rate equals the 30-day average SOFR index plus a margin "
            "of 2.750%, subject to a 2% periodic cap and a 5% lifetime cap."
        )
    else:
        pdf.para(
            f"Interest will be charged on unpaid principal until the full amount of Principal has been "
            f"paid. Borrower will pay interest at a fixed yearly rate of {f.interest_rate:.3f}%."
        )
    pdf.heading("5. PAYMENTS")
    pdf.para(
        f"Borrower will make monthly payments of principal and interest of {_money(f.monthly_payment)} "
        f'beginning on {f.first_payment_date}. If on {f.maturity_date} (the "Maturity Date") Borrower '
        "still owes amounts under this Agreement, Borrower will pay those amounts in full on that date."
    )
    pdf.heading("6. LATE CHARGES")
    pdf.para(
        "If Lender has not received the full amount of any monthly payment by the end of fifteen (15) "
        "calendar days after the date it is due, Borrower will pay a late charge of 5.000% of the overdue "
        "payment of principal and interest."
    )
    for title, text in BOILERPLATE[:4]:
        pdf.heading(f"{BOILERPLATE.index((title, text)) + 7}. {title}")
        pdf.para(text + " " + text)
    pdf.heading("11. BORROWER'S RIGHT TO PREPAY; PREPAYMENT PENALTY")
    pdf.para(f.prepayment_text)
    pdf.heading("12. BALLOON PAYMENT")
    if f.has_balloon:
        pdf.para(
            f"THIS LOAN IS PAYABLE IN FULL ON {f.balloon_due}. Because the monthly payments are calculated "
            f"on a thirty-year amortization schedule, Borrower will owe a balloon payment of approximately "
            f"{_money(f.balloon_amount or 0)} on {f.balloon_due}. Lender is under no obligation to "
            "refinance the loan at that time."
        )
    else:
        pdf.para(
            "Not applicable. The monthly payments described in Section 5 fully amortize the Principal "
            "over the term of the loan, and no lump-sum final installment is required."
        )
    pdf.heading("13. ESCROW ITEMS")
    pdf.para(
        f"Borrower shall pay to Lender on the day monthly payments are due a sum for Escrow Items, "
        f"initially {_money(f.escrow_monthly)} per month, covering property taxes and hazard insurance."
    )
    pdf.heading("14. DEFAULT AND ACCELERATION")
    pdf.para(
        "If Borrower does not pay the full amount of each monthly payment on the date it is due, Borrower "
        "will be in default. If Borrower is in default, Lender may send a written notice stating that if "
        "Borrower does not pay the overdue amount by a certain date, Lender may require Borrower to pay "
        "immediately the full amount of Principal which has not been paid and all interest owed."
    )
    pdf.heading("15. UNDERWRITING SUMMARY")
    pdf.para(
        f"Representative credit score: {f.credit_score}. Debt-to-income ratio (DTI): {f.dti:.1f}%. "
        f"Loan-to-value ratio (LTV): {f.ltv:.1f}%. Purchase price per sales contract: "
        f"{_money(f.sale_price)}."
    )
    for j, (title, text) in enumerate(BOILERPLATE[4:]):
        pdf.heading(f"{16 + j}. {title}")
        pdf.para(text + " " + text + " " + text)
    pdf.heading(f"{16 + len(BOILERPLATE[4:])}. SIGNATURES")
    pdf.para(
        f"WITNESS THE HAND(S) AND SEAL(S) OF THE UNDERSIGNED. Borrower: {f.borrower}"
        + (f"; Co-Borrower: {f.co_borrower}" if f.co_borrower else "")
        + f". Lender: {f.lender}."
    )
    pdf.page_break()
    pdf.heading("EXHIBIT A - AMORTIZATION SCHEDULE (FIRST 120 PAYMENTS)")
    r, bal = f.interest_rate / 100 / 12, float(f.loan_amount)
    rows = [["No.", "Payment", "Principal", "Interest", "Balance"]]
    for k in range(1, 121):
        interest = bal * r
        principal = f.monthly_payment - interest
        bal -= principal
        rows.append([str(k), _money(f.monthly_payment), _money(principal), _money(interest), _money(bal)])
    pdf.table(rows)
    return pdf.save(path)


STATUS_TEXT = {
    "current": "Current - all payments received as scheduled",
    "delinquent": "Delinquent - 60 days past due",
    "default": "In Default - notice of default issued; referred to loss mitigation",
    "paid_off": "Paid in Full - loan satisfied and lien release recorded",
}


def _respa(f: LoanFacts, path: Path) -> int:
    pdf = FlowPDF(footer=f"RESPA Disclosures - Loan No. {f.loan_number}")
    pdf.title("RESPA DISCLOSURE PACKAGE")
    pdf.para(f"Applicant(s): {f.borrower}    Loan No.: {f.loan_number}    Property: {f.address}")
    pdf.heading("SERVICING DISCLOSURE STATEMENT")
    pdf.para(
        f"Under the Real Estate Settlement Procedures Act (RESPA), 12 U.S.C. 2605, you are notified that "
        f"the servicing of your loan may be assigned, sold, or transferred. {f.lender} presently intends "
        f"to transfer servicing of your mortgage loan to {f.servicer}. You will be notified in writing at "
        "least 15 days before the effective date of any transfer."
    )
    pdf.heading("INITIAL ESCROW ACCOUNT DISCLOSURE STATEMENT")
    taxes = round(f.escrow_monthly * 0.62, 2)
    ins = round(f.escrow_monthly - taxes, 2)
    pdf.para(
        f"Your monthly mortgage payment for the coming year will be {_money(f.monthly_payment + f.escrow_monthly)}"
        f", of which {_money(f.monthly_payment)} will be for principal and interest and "
        f"{_money(f.escrow_monthly)} will go into your escrow account."
    )
    pdf.table(
        [
            ["Escrow Item", "Monthly", "Annual"],
            ["County property taxes", _money(taxes), _money(taxes * 12)],
            ["Hazard insurance", _money(ins), _money(ins * 12)],
            ["Total escrow", _money(f.escrow_monthly), _money(f.escrow_monthly * 12)],
        ]
    )
    pdf.heading("AFFILIATED BUSINESS ARRANGEMENT DISCLOSURE")
    pdf.para(
        f"{f.lender} has a business relationship with {f.title_company}. Because of this relationship, "
        "this referral may provide the lender a financial or other benefit. You are NOT required to use "
        "the listed provider as a condition of your loan."
    )
    pdf.heading("HOME LOAN TOOLKIT AND SETTLEMENT COST ACKNOWLEDGMENT")
    pdf.para(
        "Borrower acknowledges receipt of the Your Home Loan Toolkit booklet within three business days "
        "of application, and receipt of the Loan Estimate and Closing Disclosure as required by the "
        "TILA-RESPA Integrated Disclosure rule."
    )
    pdf.heading("LOAN SERVICING STATUS")
    pdf.para(f"Account status as of 2026-10-01: {STATUS_TEXT[f.loan_status]}.")
    return pdf.save(path)


def _appraisal(f: LoanFacts, path: Path, rng: random.Random) -> int:
    pdf = FlowPDF(footer=f"Appraisal Report - File {f.loan_file_id}")
    pdf.title("UNIFORM RESIDENTIAL APPRAISAL REPORT")
    pdf.heading("SUBJECT")
    pdf.para(
        f"Property Address: {f.address}. Borrower: {f.borrower}. Lender/Client: {f.lender}. "
        "Occupancy: Owner. Property Rights Appraised: Fee Simple."
    )
    pdf.heading("CONTRACT")
    pdf.para(
        f"The appraiser analyzed the contract for sale for the subject purchase transaction. "
        f"Contract Price: {_money(f.sale_price)}. Date of Contract: {f.note_date}. "
        "Seller concessions: none reported."
    )
    pdf.heading("NEIGHBORHOOD")
    pdf.para(
        "The subject is located in an established suburban neighborhood with stable property values, "
        "balanced supply and demand, and typical marketing times of three to six months. Predominant land "
        "use is single-family residential."
    )
    pdf.heading("SALES COMPARISON APPROACH")
    rows = [["Comparable", "Address", "Sale Price", "Adjusted Price"]]
    for k in range(3):
        sp = f.appraised_value + rng.randrange(-40, 40) * 1000
        rows.append(
            [
                f"Comp {k + 1}",
                f"{200 + k * 11} Nearby St",
                _money(sp),
                _money(f.appraised_value + rng.randrange(-8, 8) * 1000),
            ]
        )
    pdf.table(rows, [80, 200, 112, 112])
    pdf.para(f"Indicated Value by Sales Comparison Approach: {_money(f.appraised_value)}.")
    pdf.heading("RECONCILIATION")
    pdf.para(
        f"Based on the scope of work, assumptions, limiting conditions and appraiser's certification, my "
        f"opinion of the market value of the subject property is {_money(f.appraised_value)} as of "
        f"{f.note_date}. APPRAISED VALUE OF SUBJECT PROPERTY: {_money(f.appraised_value)}."
    )
    pdf.heading("APPRAISER CERTIFICATION")
    pdf.para(
        f"Appraiser: {f.appraiser}. I certify that, to the best of my knowledge and belief, the statements "
        "of fact contained in this appraisal report are true and correct."
    )
    return pdf.save(path)


def _title(f: LoanFacts, path: Path) -> int:
    pdf = FlowPDF(footer=f"Title Commitment - File {f.loan_file_id}")
    pdf.title("COMMITMENT FOR TITLE INSURANCE")
    pdf.para(f"Issued by {f.title_company}. Commitment No. TC-{f.loan_number[-6:]}.")
    pdf.heading("SCHEDULE A")
    pdf.para(
        f"1. Effective Date: {f.note_date}. 2. Policy to be issued: ALTA Loan Policy. Proposed Insured: "
        f"{f.lender}, its successors and/or assigns. Proposed Policy Amount: {_money(f.title_policy_amount)}. "
        f"3. Title to the fee simple estate is at the Effective Date vested in: {f.borrower}. "
        f"4. The Land is described as: {f.address}."
    )
    pdf.heading("SCHEDULE B, PART I - REQUIREMENTS")
    pdf.para(
        "Payment of the full consideration to, or for the account of, the grantors or mortgagors. "
        "Record the Security Instrument to be insured. Pay all taxes and assessments now due."
    )
    pdf.heading("SCHEDULE B, PART II - EXCEPTIONS")
    pdf.para(
        "1. Easements for public utilities as shown on the recorded plat. 2. Covenants, conditions and "
        "restrictions of record. 3. Rights of parties in possession not shown by the public records. "
        "4. Taxes for the current year, a lien not yet due and payable."
    )
    return pdf.save(path)


def _poor_scan(src: Path, dst: Path, seed: int) -> int:
    """Render the first page at low resolution, degrade it, and save as an image-only PDF."""
    rng = random.Random(seed)
    with fitz.open(str(src)) as doc:
        pix = doc[0].get_pixmap(dpi=55, colorspace=fitz.csGRAY)
        img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    img = img.rotate(2.3, expand=True, fillcolor=235).filter(ImageFilter.GaussianBlur(1.3))
    px = img.load()
    assert px is not None
    w, h = img.size
    for _ in range(w * h // 9):  # salt-and-pepper noise
        x, y = rng.randrange(w), rng.randrange(h)
        px[x, y] = rng.choice((0, 90, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=18)
    out = fitz.open()
    page = out.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=buf.getvalue())
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(dst))
    out.close()
    return 1


def _find_page(path: Path, needle: str) -> int | None:
    with fitz.open(str(path)) as doc:
        for i, page in enumerate(doc):
            if page.search_for(needle):
                return i + 1
    return None


ANCHORS: dict[str, tuple[str, str]] = {
    # fact -> (document kind, phrase to search)
    "prepayment": ("loan_agreement", "PREPAYMENT PENALTY"),
    "balloon": ("loan_agreement", "12. BALLOON PAYMENT"),
    "loan_amount": ("loan_agreement", "this amount is called"),
    "interest": ("loan_agreement", "4. INTEREST"),
    "payments": ("loan_agreement", "5. PAYMENTS"),
    "escrow_agreement": ("loan_agreement", "13. ESCROW ITEMS"),
    "underwriting": ("loan_agreement", "15. UNDERWRITING SUMMARY"),
    "late_charge": ("loan_agreement", "6. LATE CHARGES"),
    "servicing": ("respa", "SERVICING DISCLOSURE STATEMENT"),
    "escrow_respa": ("respa", "INITIAL ESCROW ACCOUNT DISCLOSURE"),
    "affiliated": ("respa", "AFFILIATED BUSINESS ARRANGEMENT"),
    "status": ("respa", "Account status as of"),
    "contract_price": ("appraisal", "Contract Price:"),
    "appraised_value": ("appraisal", "APPRAISED VALUE OF SUBJECT PROPERTY"),
    "title_amount": ("title_insurance", "Proposed Policy Amount"),
    "title_exceptions": ("title_insurance", "PART II - EXCEPTIONS"),
}


def generate_corpus(out_dir: Path, n_files: int = 12, seed: int = 7) -> list[LoanFacts]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 1)
    facts = make_facts(n_files, seed)
    for f in facts:
        d = out_dir / f.loan_file_id
        files = {
            "loan_agreement": d / f"{f.loan_file_id}_loan_agreement.pdf",
            "respa": d / f"{f.loan_file_id}_respa_disclosures.pdf",
            "appraisal": d / f"{f.loan_file_id}_appraisal_report.pdf",
            "title_insurance": d / f"{f.loan_file_id}_title_commitment.pdf",
        }
        _loan_agreement(f, files["loan_agreement"])
        _respa(f, files["respa"])
        _appraisal(f, files["appraisal"], rng)
        _title(f, files["title_insurance"])
        f.files = [p.name for p in files.values()]
        for fact, (kind, needle) in ANCHORS.items():
            page = _find_page(files[kind], needle)
            if page is not None:
                f.pages[fact] = {"filename": files[kind].name, "page": page}
    # One deliberately poor scan (image-only, noisy) for the OCR quality gate.
    scan_owner = facts[2]
    scan = out_dir / scan_owner.loan_file_id / f"{scan_owner.loan_file_id}_appraisal_addendum_scan.pdf"
    _poor_scan(
        out_dir / scan_owner.loan_file_id / f"{scan_owner.loan_file_id}_appraisal_report.pdf", scan, seed
    )
    scan_owner.files.append(scan.name)
    manifest = {
        "seed": seed,
        "poor_scan": f"{scan_owner.loan_file_id}/{scan.name}",
        "loan_files": [asdict(f) for f in facts],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return facts


def load_manifest(corpus_dir: Path) -> dict:
    return json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="Generate the synthetic mortgage corpus")
    ap.add_argument("--out", type=Path, default=Path("data/corpus"))
    ap.add_argument("--files", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    fs = generate_corpus(a.out, a.files, a.seed)
    print(f"generated {len(fs)} loan files into {a.out}")
