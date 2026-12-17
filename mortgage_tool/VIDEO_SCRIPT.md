# Script vidéo (3 min, ~430 mots, à lire à 3). Langue: anglais (à traduire si besoin). À déposer avant le 11 décembre, 23:59 (nom du fichier à vérifier dans le guide: Group10.mp4 ?).

**[0:00 - Darsi, 25 s] Problem**
A Swiss household renews a CHF 800,000 mortgage. Floating SARON is cheaper today, but a rate rise hurts. A fixed rate is safe but costs more, and there are ten maturities. How much of the loan in each? We minimise expected interest, subject to a limit on the annual payment in the worst scenarios.

**[0:25 - Membre 2, 35 s] Data and scenarios**
Data: Swiss National Bank portal, cubes zikrepro and zimoma, monthly, December 2007 to October 2026: SARON and published fixed rates from 1 to 10 years. Last values: 5 years 1.91 percent, 10 years 2.09, SARON minus 0.06. We take monthly changes of the whole curve, remove the average trend, and resample whole months, 2,000 paths over 10 years, so correlations are kept. Fixed tranches are refinanced at maturity at the simulated rate. SARON plus a 1 percent margin is our assumption, from PostFinance's minimum margin.

**[1:00 - Membre 3, 65 s] Model and one full numeric example**
Notation: w_j is the share of tranche j, c_j its expected annual rate, b the budget. Risk is the CVaR: the average of the worst 5 percent of scenarios for the highest yearly payment of the whole mix. Problem: minimise the sum of c_j w_j subject to CVaR at most b, the sum of w_j equal to one, w_j at least zero. It is a linear program, with a Lagrange multiplier lambda on the budget.
Example by hand, four equally likely scenarios, one year. SARON pays 0.8, 1.2, 2.0 or 4.0 percent: average 2.0, worst 4.0. The fixed rate pays 2.4 for sure. Budget 3.0. The constraint binds: 4.0 w plus 2.4 times 1 minus w equals 3.0, so w equals 0.375. Expected rate 2.4 minus 0.375 times 0.4, that is 2.25 percent. Lambda equals 0.4 over 1.6, 0.25: by the envelope theorem, one more point of budget lowers the optimal cost by 0.25 points, locally.

**[2:05 - Darsi, 40 s] Real result, simpler approach, validation**
On real data, with a 20,000 risk budget the tool picks, in its robust mode, 77 percent fixed 10 years, 15 percent SARON, 6 percent fixed 1 year and 2 percent fixed 2 years. Robust means the budget must hold under two different rate models: a bootstrap and a mean-reverting factor model. The factor model alone says 100 percent SARON, which breaks the budget at 33,750 under the bootstrap: that is model risk. Expected interest is CHF 15,618, and one more franc of budget saves about 0.33 francs locally. The simple 50/50 split costs less, 14,011, but its stress payment is 25,232: it breaks the budget. Validation: the hand example matches the tool, a grid search without any solver never beats the linear program, and all Kuhn-Tucker residuals are below 10 to the minus 14. Replaying 18 past starts with only past information, the robust mix never broke the budget; SARON alone broke it 6 times out of 18, and so did the factor model alone. Overlapping periods: this is evidence, not proof.

**[2:45 - Membre 2, 15 s] Limits and live demo**
Not a forecast: without removing the trend, the mix changes from 77 to 51 percent fixed 10 years. No fees, no taxes, no amortisation. Now the tool: we change the budget and the allocation updates.
