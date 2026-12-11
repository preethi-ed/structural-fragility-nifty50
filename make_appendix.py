# make_appendix.py — fill event sources and build Appendix A (sorted by date, with sources)
import os
import pandas as pd

PATH = os.path.join("data", "reference", "events.csv")
BUDGET = "https://www.indiabudget.gov.in"
SOURCES = {
    "E01": "https://www.business-standard.com/article/reuters/china-c-bank-devalues-the-yuan-after-poor-economic-data-115081100076_1.html",
    "E02": "https://www.business-standard.com/article/pti-stories/black-monday-sensex-crashes-1-624-pts-rs-7-lakh-cr-wiped-out-115082400885_1.html",
    "E03": "https://www.bofit.fi/en/monitoring/weekly/2016/vw201601_4/",
    "E04": "https://money.cnn.com/2016/02/11/investing/oil-price-crash/",
    "E05": "https://www.business-standard.com/article/reuters/britain-votes-to-leave-eu-cameron-quits-markets-plummet-116062400560_1.html",
    "E06": "https://rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=38224",
    "E07": "https://www.rbi.org.in/SCRIPTS/BS_PressReleaseDisplay.aspx?prid=38520",
    "E08": "https://www.business-standard.com/article/markets/stocks-pare-losses-from-trump-win-note-pullout-116111000055_1.html",
    "E09": "https://pib.gov.in/PressReleasePage.aspx?PRID=1494580",
    "E10": "https://www.businesstoday.in/business/decoding-the-budget/story/union-budget-2018-ltcg-tax-reintroduced-sensex-nifty-fall-102430-2018-02-01",
    "E11": "https://money.cnn.com/2018/02/05/investing/vix-volatility-index-dow/index.html",
    "E12": "https://www.business-standard.com/article/pti-stories/housing-finance-firms-crash-dhfl-sinks-42-118092100736_1.html",
    "E13": "https://rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=46235",
    "E14": "https://www.theweek.in/news/biz-tech/2019/05/23/Sensex-scales-40000-but-ends-almost-300-points-lower-as-profit-booking-sets-in.html",
    "E15": "https://www.business-standard.com/article/markets/markets-clock-best-day-in-10-yrs-after-sharp-slash-in-corporate-tax-rates-119092000901_1.html",
    "E16": "https://pib.gov.in/PressReleasePage.aspx?PRID=1601169",
    "E17": "https://www.who.int/director-general/speeches/detail/who-director-general-s-opening-remarks-at-the-media-briefing-on-covid-19---11-march-2020",
    "E18": "https://www.businesstoday.in/markets/stocks/story/sbe-nse-sensex-worst-day-in-history-crashes-252759-2020-03-23",
    "E19": "https://www.pmindia.gov.in/en/news_updates/pm-calls-for-complete-lockdown-of-entire-nation-for-21-days/",
    "E20": "https://rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=49581",
    "E21": "https://www.eia.gov/todayinenergy/detail.php?id=43495",
    "E22": "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=49843",
    "E23": BUDGET,
    "E24": "https://www.aljazeera.com/news/2021/4/15/india-records-over-200000-new-covid-cases-for-the-first-time",
    "E25": "https://www.business-standard.com/article/markets/investors-lose-rs-7-35-trn-as-markets-plummet-over-new-variant-concerns-121112601022_1.html",
    "E26": "https://www.businesstoday.in/markets/stocks/story/sensex-tanks-2700-points-nifty-ends-below-16250-russia-invades-ukraine-323792-2022-02-24",
    "E27": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20220316a.htm",
    "E28": "https://rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=53651",
    "E29": "https://www.aljazeera.com/news/2023/1/27/indias-adani-group-loses-45-bn-in-stocks-over-fraud-claims",
    "E30": "https://www.fdic.gov/news/press-releases/2023/pr23016.html",
    "E31": "https://moneylife.in/article/nifty-sensex-crash-on-election-surprise-tuesday-closing-report/74316.html",
    "E32": "https://www.business-standard.com/markets/stock-market-news/fear-gripped-equity-investors-lose-rs-15-trillion-sensex-nifty-fall-2-7-124080501212_1.html",
    "E33": "https://www.business-standard.com/markets/news/fpis-withdraw-record-rs-94-000-cr-from-indian-equities-in-october-124110300138_1.html",
    "E34": "https://www.whitehouse.gov/fact-sheets/2025/04/fact-sheet-president-donald-j-trump-declares-national-emergency-to-increase-our-competitive-edge-protect-our-sovereignty-and-strengthen-our-national-and-economic-security/",
    "E35": "https://www.business-standard.com/markets/news/sensex-posts-worst-fall-in-10-months-tanks-2-226-pts-on-trump-tariff-woes-125040700713_1.html",
    "E36": "https://pib.gov.in/PressReleasePage.aspx?PRID=2127370",
    "E37": "https://insights.dsij.in/dsijarticledetail/ripple-effect-of-chinas-stimulus-push-and-its-impact-on-india-42711",
    **{f"D{i:02d}": BUDGET for i in range(1, 11)},
}


def esc(s):
    s = "" if pd.isna(s) else str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(a, b)
    return s


e = pd.read_csv(PATH)
e["source"] = e["event_id"].map(SOURCES)
missing = e.loc[e["source"].isna(), "event_id"].tolist()
e.to_csv(PATH, index=False)
print("sources filled; missing:", missing or "none")

e = e.sort_values(["date", "event_id"]).reset_index(drop=True)
rows = "\n".join(
    f"{r.event_id} & {r.date} & {esc(r.title)} & {esc(r.category).replace(chr(92) + '_', ' ')} \\\\"
    for r in e.itertuples())
src = "\n".join(f"{r.event_id} & \\url{{{r.source}}} \\\\" for r in e.itertuples())

tex = r"""\chapter{Event Catalogue}
\label{app:events}
Table~\ref{tab:events} lists the dated events used by the explanation layer, in chronological order. Entries D01--D10 are Union Budget dates included as distractors. Table~\ref{tab:event_sources} gives a source for each event.

{\small\singlespacing
\begin{longtable}{p{1.1cm}p{2.1cm}p{7.4cm}p{2.4cm}}
\caption{Event catalogue (chronological).}\label{tab:events}\\
\toprule
ID & Date & Event & Category \\
\midrule
\endfirsthead
\toprule
ID & Date & Event & Category \\
\midrule
\endhead
""" + rows + r"""
\bottomrule
\end{longtable}}

{\footnotesize\singlespacing
\begin{longtable}{p{1.1cm}p{12.2cm}}
\caption{Sources for catalogued events. Budget entries refer to the Union Budget archive of the Ministry of Finance.}\label{tab:event_sources}\\
\toprule
ID & Source \\
\midrule
\endfirsthead
\toprule
ID & Source \\
\midrule
\endhead
""" + src + r"""
\bottomrule
\end{longtable}}
"""
with open("appendixA_events.tex", "w", encoding="utf-8") as f:
    f.write(tex)
print("wrote appendixA_events.tex with", len(e), "events")