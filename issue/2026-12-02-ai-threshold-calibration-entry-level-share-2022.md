# Memo (2026-12-02): Calibrating the higher high-sector threshold in the AI experiment

## Calibration
The AI shock is approximated as wiping out the entry-level jobs in the high-sector occupations that are exposed to AI. The higher threshold \(h_H'\) should therefore reclassify about **10% of the high sector** (9.8%), which is 4.4% of all workers.

## Where the 10% comes from
- **High sector:** the ten non-routine cognitive occupation groups, 44.4% of workers aged 20–64 in 2022.
- **Entry-level jobs:** jobs that require no prior work experience.
- **Exposure:** six groups are exposed to AI and lose all their entry-level jobs. Four groups are treated as not exposed and lose none.

| Occupation group | Workers, 2022 (thousands) | No prior experience required (%) | Exposed to AI | Jobs lost (thousands) |
| --- | --- | --- | --- | --- |
| Management | 18,385 | 4.4* | Yes | 809 |
| Business and financial operations | 8,523 | 17.3* | Yes | 1,474 |
| Computer and mathematical | 5,924 | 17.2 | Yes | 1,019 |
| Architecture and engineering | 3,224 | 33.8 | Yes | 1,090 |
| Legal | 1,649 | 43.7 | Yes | 721 |
| Arts, design, entertainment, sports, and media | 3,028 | 34.9 | Yes | 1,057 |
| Education, training, and library | 8,491 | 73.3* | No | 0 |
| Healthcare practitioners and technical | 9,164 | 60.0 | No | 0 |
| Life, physical, and social science | 1,711 | 27.9 | No | 0 |
| Community and social service | 2,664 | 36.9* | No | 0 |
| **High sector total** | **62,764** | | | **6,170** |

Jobs lost = workers × share requiring no prior experience, for exposed groups only.

- **Share of the high sector:** 6,170 / 62,764 = 9.8%, rounded to 10%.
- **The same number in two steps:** the six exposed groups are 64.9% of the high sector, and 15.1% of their jobs require no prior experience, so \(0.649 \times 0.151 \approx 9.8\%\).
- **Share of all workers:** 6,170 / 141,296 = 4.4%.

## Assumptions
- Education, healthcare, community and social service are treated as not exposed because they are human-contact-intensive. Life, physical, and social science are treated as not exposed as AI for science still faces major limits in autonomous discovery, verification, and physical validation.
- All entry-level jobs in the exposed groups disappear.
- "No prior work experience required" is a job requirement reported by employers. It counts jobs open to inexperienced workers, not the number of junior workers.

## Data
- **Workers:** employed persons aged 20–64, 2022 annual averages of the monthly CPS. The 141,296 total excludes farming, fishing, and forestry. The group rows sum to 62,763 because of rounding in the published table.
- **Occupation shares of workers, 2022:** non-routine cognitive 44.4%, routine cognitive 18.8%, routine manual 21.5%, non-routine manual 15.3%.
- **No prior experience:** Occupational Requirements Survey, 2022 release. Values marked * are from the final second wave (reference year 2023), because the 2022 release does not publish those groups.

## Status
`Main.tex` is not edited. Lines 900 and 1124 still say the higher threshold lowers the high-sector population share by about 7% relative to its initial level. Matching 10% requires a new \(h_H'\) and re-solving the AI experiment.

## Sources
- BLS, CPS annual averages 2022, Table 11b (employed persons by detailed occupation and age): <https://www.bls.gov/cps/aa2022/cpsaat11b.htm>
- BLS, "Occupational Requirements in the United States – 2022", USDL-22-2178, Table 4: <https://www.bls.gov/news.release/archives/ors_11172022.htm>
- BLS, Occupational Requirements Survey, final second wave (reference year 2023), series `OAUV10000<occupation>00000114` from the public data API; series ID guide: <https://www.bls.gov/ors/factsheet/ors-series-id-guide.htm>
