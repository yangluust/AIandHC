# Memo (2026-12-02): CPS shares by occupation group, ages 20–64, 2003 and 2014

## Question
What are the shares of non-routine cognitive, non-routine manual, and not working for individuals aged 20–64 in the monthly Current Population Survey (CPS) around 2003, the calibration year?

## Answer
Cortes, Jaimovich and Siu (2017), cited at line 804 of `d:/AIandHC/Main.tex`, reports these shares for 2014 but not for 2003. The 2003 figures are rebuilt from the BLS's published annual averages of the monthly CPS, and the same method is run for 2014 as a check against the paper.

| Year | Source | Non-routine cognitive | Non-routine manual | Not working | Routine cognitive | Routine manual |
| --- | --- | --- | --- | --- | --- | --- |
| 2003 | BLS, own calculation | 27.0 | 11.2 | 25.7 | 18.9 | 17.1 |
| 2014 | BLS, own calculation | 28.4 | 12.2 | 28.3 | 16.2 | 14.9 |
| 2014 | Paper, Table 2 | 28.2 | 12.3 | 28.3 | 16.1 | 15.1 |

Percent of the population aged 20–64. Farming, fishing, and forestry workers are excluded from numerator and denominator, as in the paper. In 2003, not working is 4.3% unemployed plus 21.3% out of the labor force.

Among workers only:

| Year | Non-routine cognitive | Non-routine manual | Routine cognitive | Routine manual |
| --- | --- | --- | --- | --- |
| 2003 | 36.4 | 15.1 | 25.5 | 23.1 |
| 2014 | 39.6 | 17.0 | 22.6 | 20.8 |

## Implication for line 804 of `Main.tex`
Line 804 maps low = routine manual, middle = routine cognitive plus non-routine manual, high = non-routine cognitive, and uses 20/40/40 from 2014. **The worker split is about about 23/41/36 in 2003.**

## Method
1. **Occupation mix:** each group is a sum of major-occupation rows in BLS Table 9, for workers aged 20 and over, men and women added together.
2. **Employment rate:** employed and population for ages 20–64 from BLS Table 3.
3. **Farming exclusion:** farming, fishing, and forestry workers are removed from employment and population, scaled from ages 20 and over to ages 20–64.
4. **Population share:** each group's share of workers times the employment rate (74.3% in 2003, 71.7% in 2014).

| Group | Table 9 rows |
| --- | --- |
| Non-routine cognitive | Management, professional, and related |
| Non-routine manual | Service |
| Routine cognitive | Sales and office |
| Routine manual | Construction and extraction; installation, maintenance, and repair; production, transportation, and material moving |
| Dropped | Farming, fishing, and forestry |

Inputs, thousands. Group totals are for workers aged 20 and over.

| Year | Population 20–64 | Employed 20–64 | Employed 20+ | Non-routine cognitive | Non-routine manual | Routine cognitive | Routine manual | Farming (dropped) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2003 | 170,818 | 127,209 | 131,817 | 47,575 | 19,801 | 33,321 | 30,175 | 945 |
| 2014 | 186,354 | 133,786 | 141,758 | 55,727 | 23,973 | 31,845 | 29,269 | 944 |

## Accuracy
- **Approximation:** Table 9 only splits occupations at age 20 and over, so that mix is applied to workers aged 20–64. Workers 65 and over are about 3.5% of that group in 2003. Exact figures need the CPS microdata; not computed.
- **Check:** the method lands within 0.2 points of the paper in 2014.
- **Caveat:** it does not reproduce the paper's 1999 routine cognitive share, which uses the older occupation coding, so the 2003 figures should not be spliced onto the paper's pre-2003 numbers.

## Status
No edits made to `Main.tex`.

## Sources
- Cortes, Jaimovich and Siu (2017), "Disappearing Routine Jobs: Who, How, and Why?", *Journal of Monetary Economics* 91, 69–87; NBER Working Paper 22918. <https://www.nber.org/system/files/working_papers/w22918/w22918.pdf>
- BLS, CPS annual averages, Table 3 (employment status by age) and Table 9 (employed persons by occupation, sex, and age):
  - 2003: <https://www.bls.gov/cps/aa2003/cpsaat3.pdf>, <https://www.bls.gov/cps/aa2003/cpsaat9.pdf>
  - 2014: <https://www.bls.gov/cps/aa2014/cpsaat03.pdf>, <https://www.bls.gov/cps/aa2014/cpsaat09.pdf>
- Occupation-code mapping: Cortes, Jaimovich, Nekarda and Siu, "The Micro and Macro of Disappearing Routine Jobs: A Flows Approach", NBER Working Paper 20307, Table A.1. <https://www.nber.org/system/files/working_papers/w20307/w20307.pdf>
