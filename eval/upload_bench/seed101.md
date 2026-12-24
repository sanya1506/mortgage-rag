# Upload benchmark (seed 101)

24 generated documents, 1224 questions, model `extractive:extractive-v1`, generated 2026-12-24T14:07:58. Each document is ingested as its own loan file and every question is asked scoped to it, as the app does after an upload.

| Metric | Value |
|---|---|
| Answer accuracy (answerable) | **69.1%** |
| Wrong answers (answerable) | 8.2% |
| Refused although answerable | 22.7% |
| Correct refusals (fact not in document) | 100.0% |
| Facts readable in extracted text (conversion/OCR) | 98.9% |
| Answer accuracy where the fact was readable | 69.8% |
| Questions (answerable / not in document) | 1128 / 96 |
| Mean time per question | 19.3 ms |

## By format

| | accuracy | wrong | refused | n |
|---|---|---|---|---|
| docx | 79.3% | 6.4% | 14.4% | 188 |
| md | 79.3% | 6.4% | 14.4% | 188 |
| pdf | 79.8% | 5.3% | 14.9% | 188 |
| photo | 46.3% | 14.4% | 39.4% | 188 |
| scan_pdf | 53.2% | 8.5% | 38.3% | 188 |
| txt | 76.6% | 8.5% | 14.9% | 188 |

## By writing style

| | accuracy | wrong | refused | n |
|---|---|---|---|---|
| facility | 79.8% | 8.2% | 12.1% | 282 |
| letter | 65.2% | 13.5% | 21.3% | 282 |
| term_sheet | 56.7% | 0.7% | 42.5% | 282 |
| us_note | 74.5% | 10.6% | 14.9% | 282 |

## By fact

| | accuracy | wrong | refused | n |
|---|---|---|---|---|
| appraised_value | 75.0% | 8.3% | 16.7% | 48 |
| borrower | 60.4% | 31.2% | 8.3% | 48 |
| closing_date | 75.0% | 16.7% | 8.3% | 48 |
| escrow_monthly | 91.7% | 0.0% | 8.3% | 48 |
| first_payment_date | 91.7% | 0.0% | 8.3% | 48 |
| governing_law | 87.5% | 0.0% | 12.5% | 48 |
| grace_days | 45.8% | 0.0% | 54.2% | 48 |
| insurance_min | 79.2% | 0.0% | 20.8% | 48 |
| interest_rate | 75.0% | 0.0% | 25.0% | 96 |
| late_charge_pct | 77.8% | 13.9% | 8.3% | 72 |
| lender | 50.0% | 16.7% | 33.3% | 48 |
| loan_amount | 68.1% | 11.1% | 20.8% | 72 |
| maturity_date | 61.1% | 16.7% | 22.2% | 72 |
| monthly_payment | 52.8% | 16.7% | 30.6% | 72 |
| origination_fee | 83.3% | 8.3% | 8.3% | 48 |
| prepayment | 59.7% | 0.0% | 40.3% | 72 |
| property_address | 37.5% | 4.2% | 58.3% | 48 |
| purchase_price | 41.7% | 16.7% | 41.7% | 48 |
| seller_credit | 83.3% | 0.0% | 16.7% | 48 |
| term_years | 91.7% | 4.2% | 4.2% | 48 |

## Failures (first 40 of 349)

- `S101-01` us_note/pdf **refused** - What is the property address? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-01` us_note/pdf **refused** - Where is the property located? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-01` us_note/pdf **refused** - At what rate does interest accrue? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-01` us_note/pdf **refused** - What is the scheduled monthly instalment? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-01` us_note/pdf **wrong** - How much is the late fee? -> 'Interest will be charged on unpaid principal at a yearly rate of 6.5%.'
- `S101-01` us_note/pdf **wrong** - What penalty applies if a payment is late? -> 'A returned payment fee of $30.00 applies to dishonoured payments.'
- `S101-01` us_note/pdf **refused** - How long after the due date before a late charge applies? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-01` us_note/pdf **refused** - What happens if the borrower prepays the loan? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-01` us_note/pdf **refused** - How much is the borrower paying for the property? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-02` facility/docx **refused** - How much was borrowed? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-02` facility/docx **wrong** - When is the final payment due? -> 'The scheduled monthly instalment of principal and interest is USD 3,465.22, the first falling due on 1 August 2026. 2.3 Final repayment.'
- `S101-02` facility/docx **refused** - How long after the due date before a late charge applies? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-02` facility/docx **refused** - What happens if the borrower prepays the loan? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-02` facility/docx **refused** - How much is the borrower paying for the property? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-03` letter/txt **refused** - Who is the lender? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-03` letter/txt **refused** - Which company is lending the money? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-03` letter/txt **wrong** - Who is the borrower? -> '- Amount you are borrowing: $547,200.00'
- `S101-03` letter/txt **wrong** - What is the borrower's name? -> '- Amount you are borrowing: $547,200.00'
- `S101-03` letter/txt **refused** - What is the property address? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-03` letter/txt **refused** - Where is the property located? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-03` letter/txt **refused** - At what rate does interest accrue? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-03` letter/txt **wrong** - What is the monthly payment? -> '- Monthly escrow payment (taxes and insurance): $563.81'
- `S101-03` letter/txt **wrong** - How much is the monthly principal and interest payment? -> '- Monthly escrow payment (taxes and insurance): $563.81 - Your interest rate: 6.99% fixed'
- `S101-03` letter/txt **refused** - What is the scheduled monthly instalment? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-03` letter/txt **wrong** - What is the maturity date? -> '- Closing date: 01/18/2026'
- `S101-03` letter/txt **refused** - When does the loan mature? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-03` letter/txt **refused** - How long after the due date before a late charge applies? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-03` letter/txt **refused** - What happens if the borrower prepays the loan? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-03` letter/txt **refused** - What is the minimum hazard insurance coverage required? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-03` letter/txt **wrong** - How much is the borrower paying for the property? -> '- Amount you are borrowing: $547,200.00 - Paying early: you can pay off your loan early at any time with no prepayment penalty. Your mortgage for the home at 67'
- `S101-04` term_sheet/md **refused** - How much was borrowed? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-04` term_sheet/md **refused** - At what rate does interest accrue? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-04` term_sheet/md **refused** - What is the scheduled monthly instalment? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-04` term_sheet/md **refused** - When is the final payment due? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-04` term_sheet/md **refused** - How long after the due date before a late charge applies? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-04` term_sheet/md **refused** - What happens if the borrower prepays the loan? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-04` term_sheet/md **refused** - How much is the borrower paying for the property? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S101-05` us_note/photo **wrong** - Who is the lender? -> '("Lender").'
- `S101-05` us_note/photo **wrong** - Which company is lending the money? -> '("Lender").'
- `S101-05` us_note/photo **refused** - What is the property address? -> "I couldn't find sufficient evidence in the uploaded documents."
