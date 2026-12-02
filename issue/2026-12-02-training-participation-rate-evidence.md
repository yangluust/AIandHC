# Memo (2026-12-02): Evidence for the 0.29 training participation target

## Question
The calibration in `d:/AIandHC/Main.tex` targets a training participation rate of 0.29 ("around 30 percent of the population participates in training in the U.S.") and cites `oecd2025adultlearning`. That report gives 55% for the U.S. Is there other evidence backing the number?

## Answer
Yes: U.S. household survey data from 2001–2005 support "around 30 percent", but neither OECD book the drafts have cited does, and no source was found that gives 0.29 itself.

The best match is the National Household Education Survey (NHES), which covers all civilian adults aged 16 and over who are out of school, and so is close to the model's "share of households". It asks about work-related courses or training taken in the previous 12 months.

| Source | Year | Population | Share in work-related training |
| --- | --- | --- | --- |
| NHES (NCES 2004-050) | 2000–01 | Adults 16+ | 30% |
| NHES (NCES 2006-040) | 2002–03 | Adults 16+ | 33% |
| NHES (NCES 2006-077) | 2004–05 | Adults 16+ | 27% |
| Survey of Income and Program Participation (SIPP), from a 2015 White House report | 1996, 2008 | Respondents 16+ | about 26%, then 16% |
| International Adult Literacy Survey (IALS), in OECD (1998) and an OECD working paper | 1994–95 | Adults 25–64 | 37.8% (45.6% of the employed) |
| OECD (2025), the current citation | 2023 | Adults 25–65 | 55% |

The three NHES waves average 30%, and the 2002–03 wave is the closest to the 2003 calibration year (2004 SCF, income measured for 2003).

## Points to weigh before relying on NHES
- **The exact number:** 0.29 lies inside the NHES range (27–33%) but is not a figure from any single wave. The "Data" column of the moments table reports 0.29, so it should match whatever source is cited.
- **The definition:** "work-related courses" means instructor-led training, workshops and seminars. Adding work-related degree, vocational and apprenticeship programs raises the 2002–03 figure to 40%. The model's full-time training by non-employed households resembles those programs, so the broader measure also has a claim.
- **The spread across surveys:** estimates for the mid-2000s run from about 16% (SIPP) to over 50%. Lerman's review of employed 25- to 64-year-olds for 2003–2005 puts SIPP at 21%, NHES at 42% and the National Assessment of Adult Literacy at 56%.
- **The earlier citation:** `slides/Dec2025Slides.tex` cites `OECD1998` for the same 0.29. That book gives 34% (NHES 1995) and 45.6% (IALS) for employed U.S. adults aged 25–64; 0.29 does not appear there either.

## What the current citation says
OECD (2025), Figure 1.1: 55% of U.S. adults aged 25–65 participated in formal or non-formal job-related learning in the 12 months before the 2023 survey (OECD average about 40%). U.S. formal learning is 12% or above and non-formal job-related learning is 50% or above. The report text contains no U.S. figure near 29–30%; the appendix tables were not checked.

## Where the number appears in `Main.tex`
- Line 792: "around 30 percent of the population participates in training in the U.S. \citep{oecd2025adultlearning}".
- Line 811: footnote "The training participation rate is taken from \citet{oecd2025adultlearning}" and the matched moments "0.80, 0.29, and 0.62".
- Line 824: table row "Training participation rate", data 0.29, model 0.29.
- Line 831: table note "The training participation rate is from \citet{oecd2025adultlearning}".

## Status
No edits made. Open decisions:
- Whether to replace the citation at lines 792, 811 and 831 with the NHES reports (new `AI.bib` entries needed).
- Whether the "Data" entry stays 0.29 or becomes the NHES figure for the chosen wave and definition.

## Sources
- Kim, Hagedorn, Williamson and Chapman (2004), *Participation in Adult Education and Lifelong Learning: 2000–01*, NCES 2004-050. <https://nces.ed.gov/pubs2004/2004050.pdf>
- Kleiner, Carver, Hagedorn and Chapman (2005), *Participation in Adult Education for Work-Related Reasons: 2002–03*, NCES 2006-040.
- O'Donnell (2006), *Adult Education Participation in 2004–05*, NCES 2006-077.
- White House (April 2015), *President Obama's Upskill Initiative* (SIPP Education and Training History module).
- Lerman, "Are Employers Providing Enough Training? Theory, Evidence and Policy Implications", prepared for the National Academy of Sciences Symposium on the Supply Chain for Middle-Skill Jobs.
- OECD (1998), *Human Capital Investment: An International Comparison*, Tables A3.3 and A3.5. <https://www.oecd.org/content/dam/oecd/en/publications/reports/1998/04/human-capital-investment_g1gh2633/9789264162891-en.pdf>
- O'Connell (1999), *Adults in Training: An International Comparison of Continuing Education and Training*, OECD CERI/WD(99)1, Table 1. <https://files.eric.ed.gov/fulltext/ED449346.pdf>
- OECD (2025), *Trends in Adult Learning: New Data from the 2023 Survey of Adult Skills*, doi 10.1787/ec0624a6-en.
