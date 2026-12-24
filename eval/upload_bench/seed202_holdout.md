# Upload benchmark (seed 202)

24 generated documents, 1056 questions, model `extractive:extractive-v1`, generated 2026-12-24T14:11:01. Each document is ingested as its own loan file and every question is asked scoped to it, as the app does after an upload.

| Metric | Value |
|---|---|
| Answer accuracy (answerable) | **44.0%** |
| Wrong answers (answerable) | 4.3% |
| Refused although answerable | 51.8% |
| Correct refusals (fact not in document) | 100.0% |
| Facts readable in extracted text (conversion/OCR) | 99.0% |
| Answer accuracy where the fact was readable | 44.4% |
| Questions (answerable / not in document) | 960 / 96 |
| Mean time per question | 17.6 ms |

## By format

| | accuracy | wrong | refused | n |
|---|---|---|---|---|
| docx | 50.0% | 3.8% | 46.2% | 160 |
| md | 48.1% | 3.8% | 48.1% | 160 |
| pdf | 51.9% | 1.9% | 46.2% | 160 |
| photo | 28.1% | 9.4% | 62.5% | 160 |
| scan_pdf | 34.4% | 3.1% | 62.5% | 160 |
| txt | 51.2% | 3.8% | 45.0% | 160 |

## By writing style

| | accuracy | wrong | refused | n |
|---|---|---|---|---|
| facility | 44.6% | 7.1% | 48.3% | 240 |
| letter | 38.3% | 2.5% | 59.2% | 240 |
| term_sheet | 35.4% | 0.0% | 64.6% | 240 |
| us_note | 57.5% | 7.5% | 35.0% | 240 |

## By fact

| | accuracy | wrong | refused | n |
|---|---|---|---|---|
| appraised_value | 75.0% | 0.0% | 25.0% | 48 |
| borrower | 0.0% | 0.0% | 100.0% | 48 |
| closing_date | 75.0% | 16.7% | 8.3% | 48 |
| escrow_monthly | 20.8% | 12.5% | 66.7% | 48 |
| first_payment_date | 45.8% | 0.0% | 54.2% | 48 |
| governing_law | 79.2% | 0.0% | 20.8% | 48 |
| grace_days | 45.8% | 0.0% | 54.2% | 48 |
| insurance_min | 66.7% | 0.0% | 33.3% | 48 |
| interest_rate | 66.7% | 2.1% | 31.2% | 48 |
| late_charge_pct | 33.3% | 12.5% | 54.2% | 48 |
| lender | 27.1% | 8.3% | 64.6% | 48 |
| loan_amount | 6.2% | 2.1% | 91.7% | 48 |
| maturity_date | 45.8% | 6.2% | 47.9% | 48 |
| monthly_payment | 12.5% | 0.0% | 87.5% | 48 |
| origination_fee | 79.2% | 12.5% | 8.3% | 48 |
| prepayment | 83.3% | 8.3% | 8.3% | 48 |
| property_address | 16.7% | 0.0% | 83.3% | 48 |
| purchase_price | 16.7% | 0.0% | 83.3% | 48 |
| seller_credit | 50.0% | 4.2% | 45.8% | 48 |
| term_years | 33.3% | 0.0% | 66.7% | 48 |

## Failures (first 40 of 538)

- `S202-01` us_note/pdf **refused** - Who is providing this mortgage? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **refused** - Who signed as the borrower? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **refused** - Who is taking out this loan? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **refused** - What is the address of the home being financed? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **refused** - How big is the mortgage? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **refused** - What amount is being financed? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **refused** - How long is the mortgage term? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **refused** - What is the regular payment amount? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **refused** - When do payments start? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **refused** - What percentage is charged for a late payment? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **wrong** - What is the fee for paying late? -> 'Interest will be charged on unpaid principal at a yearly rate of 6%. Borrower has the right to make prepayments of principal at any time without paying a prepay'
- `S202-01` us_note/pdf **refused** - What is the grace period? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **wrong** - What is the escrow amount per month? -> 'Property taxes alone are estimated at $450.16 per month.'
- `S202-01` us_note/pdf **refused** - How much goes into escrow monthly? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **refused** - What price is being paid for the house? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-01` us_note/pdf **refused** - How much is the seller contributing toward closing costs? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **wrong** - Name the lending institution. -> '(the "Lender") and Morgan Vasquez-Hale (the "Borrower") in respect of the residential premises known as 733 Willow Bend Blvd, Summit Hill, PA 19380.'
- `S202-02` facility/docx **refused** - Who is providing this mortgage? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - Who signed as the borrower? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - Who is taking out this loan? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - Which property secures the loan? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - How big is the mortgage? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **wrong** - What amount is being financed? -> 'The Borrower shall maintain hazard insurance with a dwelling coverage amount not less than USD 300,000.00. This Agreement is entered into on 19 May 2026 by Harb'
- `S202-02` facility/docx **refused** - How long is the mortgage term? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - How much do I pay every month for principal and interest? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - What is the regular payment amount? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - When do payments start? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - On what date is the loan fully repaid? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - What percentage is charged for a late payment? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - What is the grace period? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - How much goes into escrow monthly? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - What is the property's appraised market value? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - What is the sale price of the home? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - What price is being paid for the house? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-02` facility/docx **refused** - How much is the seller contributing toward closing costs? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-03` letter/txt **refused** - Name the lending institution. -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-03` letter/txt **refused** - Who is providing this mortgage? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-03` letter/txt **refused** - Who signed as the borrower? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-03` letter/txt **refused** - Who is taking out this loan? -> "I couldn't find sufficient evidence in the uploaded documents."
- `S202-03` letter/txt **refused** - Which property secures the loan? -> "I couldn't find sufficient evidence in the uploaded documents."
