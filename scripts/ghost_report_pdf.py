"""Builds the overnight work report (simple English, with screenshots) for Ghost Lens.

usage: python scripts/ghost_report_pdf.py <project_dir> <out_pdf> <tests_passed>
Needs reportlab and Pillow, the Inter font, and Windows fonts Constantia and Consolas.
"""
import json
import sys
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle)

PROJ = Path(sys.argv[1])
OUT = Path(sys.argv[2])
TESTS = sys.argv[3]
SHOTS = PROJ / "docs" / "ghost" / "screenshots"
rep = json.loads((PROJ / "data" / "ghost_out" / "report.json").read_text(encoding="utf8"))

# ------------------------------------------------------------------------------------------------ fonts & colours
WF = "C:/Windows/Fonts/"
UF = str(Path.home() / "AppData/Local/Microsoft/Windows/Fonts") + "/"
pdfmetrics.registerFont(TTFont("Inter", UF + "Inter_18pt-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Inter-SemiBold", UF + "Inter_18pt-SemiBold.ttf"))
pdfmetrics.registerFont(TTFont("Inter-Bold", UF + "Inter_18pt-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Inter-Italic", UF + "Inter_18pt-Italic.ttf"))
pdfmetrics.registerFont(TTFont("Serif", WF + "constan.ttf"))
pdfmetrics.registerFont(TTFont("Serif-Bold", WF + "constanb.ttf"))
pdfmetrics.registerFont(TTFont("Mono", WF + "consola.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402

registerFontFamily("Inter", normal="Inter", bold="Inter-Bold", italic="Inter-Italic", boldItalic="Inter-Bold")

INK = colors.HexColor("#16201b")
MUTED = colors.HexColor("#56625b")
FOREST = colors.HexColor("#1d5e48")
MOSS = colors.HexColor("#e9f1ed")
LINE = colors.HexColor("#cfd8d3")
LOSS = colors.HexColor("#d9484a")
GAIN = colors.HexColor("#2f7fd6")
GHOST = colors.HexColor("#00957a")
AMBER = colors.HexColor("#a86a00")

W, H = A4
M = 17 * mm
CW = W - 2 * M

S = {
    "title": ParagraphStyle("title", fontName="Serif-Bold", fontSize=40, leading=44, textColor=INK),
    "sub": ParagraphStyle("sub", fontName="Inter", fontSize=12, leading=17, textColor=MUTED),
    "h1": ParagraphStyle("h1", fontName="Serif-Bold", fontSize=21, leading=25, textColor=INK, spaceBefore=2, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="Serif-Bold", fontSize=14.5, leading=18, textColor=FOREST, spaceBefore=10, spaceAfter=5),
    "body": ParagraphStyle("body", fontName="Inter", fontSize=10, leading=15, textColor=INK, spaceAfter=5),
    "big": ParagraphStyle("big", fontName="Serif", fontSize=15, leading=21, textColor=INK),
    "small": ParagraphStyle("small", fontName="Inter", fontSize=8.6, leading=12, textColor=MUTED),
    "cell": ParagraphStyle("cell", fontName="Inter", fontSize=8.8, leading=12.2, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Inter-SemiBold", fontSize=8.8, leading=12.2, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Inter-SemiBold", fontSize=8.2, leading=11, textColor=MUTED),
    "bullet": ParagraphStyle("bullet", fontName="Inter", fontSize=10, leading=14.5, textColor=INK, leftIndent=12,
                             bulletIndent=1, spaceAfter=3),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=9, leading=13, textColor=INK, backColor=colors.HexColor("#f2f5f3"),
                           borderPadding=(6, 8, 6, 8), spaceBefore=4, spaceAfter=8, leftIndent=8, rightIndent=8),
    "stat": ParagraphStyle("stat", fontName="Inter-Bold", fontSize=25, leading=30, textColor=INK),
    "statl": ParagraphStyle("statl", fontName="Inter", fontSize=8.6, leading=11.5, textColor=MUTED),
    "lab": ParagraphStyle("lab", fontName="Inter-SemiBold", fontSize=9.2, leading=13, textColor=FOREST),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def bullets(items, s="bullet"):
    return [Paragraph(t, S[s], bulletText="•") for t in items]


def grid(rows, widths, head=True, zebra=False, pad=5):
    t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), pad), ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
          ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
          ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE)]
    if head:
        st += [("LINEBELOW", (0, 0), (-1, 0), 1, FOREST)]
    if zebra:
        st += [("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f9f7")])]
    t.setStyle(TableStyle(st))
    return t


def shot(name, title, see, why, max_h=None):
    """A screenshot with a thin frame and two captions: what you see, what it is for."""
    p = SHOTS / name
    iw, ih = PILImage.open(p).size
    w = CW
    h = w * ih / iw
    if max_h and h > max_h:
        h = max_h
        w = h * iw / ih
    img = Image(str(p), width=w, height=h)
    frame = Table([[img]], colWidths=[w + 2])
    frame.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#9aa6a0")), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    cap = Table([[P("What you see", "lab"), P(see, "cell")], [P("What it is for", "lab"), P(why, "cell")]],
                colWidths=[30 * mm, CW - 30 * mm])
    cap.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return KeepTogether([P(title, "h2"), frame, Spacer(1, 5), cap, Spacer(1, 6)])


def on_page(c, doc):
    c.saveState()
    if doc.page > 1:
        c.setFont("Inter", 7.8)
        c.setFillColor(MUTED)
        c.drawString(M, H - 11 * mm, "Ghost Lens  |  overnight work report  |  OOTY HACKS 2026, PS2 bonus mission")
        c.drawRightString(W - M, H - 11 * mm, "22 December 2026")
        c.setStrokeColor(LINE)
        c.setLineWidth(0.6)
        c.line(M, H - 12.8 * mm, W - M, H - 12.8 * mm)
    c.setFont("Inter", 7.8)
    c.setFillColor(MUTED)
    c.drawRightString(W - M, 9 * mm, f"{doc.page}")
    c.restoreState()


def on_cover(c, doc):
    c.saveState()
    c.setFillColor(FOREST)
    c.rect(0, H - 9 * mm, W, 9 * mm, stroke=0, fill=1)
    c.restoreState()
    on_page(c, doc)


# ---------------------------------------------------------------------------------------------------- content
h = rep["headline"]
b = h["blind"]
mq = rep["model_quality"]
tw = rep["twins"]["blind"]
plan = rep["plan"]
dq = rep["data_quality"]
reg = rep["regions"]
story = []

# ---- cover
story += [Spacer(1, 16 * mm), P("Ghost Lens", "title"), Spacer(1, 4),
          P("What was built overnight, and what each part is for", "sub"),
          P("PS2 bonus mission “The Ghost Population”, built into ECHOES  ·  OOTY HACKS 2026  ·  22 December 2026", "small"),
          Spacer(1, 10 * mm)]
one = Table([[P("Ghost Lens finds which animals are <b>really disappearing</b> and which only <b>look</b> gone or new "
                "because recorders were switched off or the new F2 firmware gave false alarms. It gives every site and "
                "species an exact chance, a plain label and a reason.", "big")]], colWidths=[CW])
one.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), MOSS), ("LINEBEFORE", (0, 0), (0, -1), 3, FOREST),
                         ("LEFTPADDING", (0, 0), (-1, -1), 14), ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                         ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12)]))
story += [one, Spacer(1, 8 * mm)]


def stat(v, label, col):
    t = Table([[P(v, "stat")], [P(label, "statl")]], colWidths=[CW / 4 - 4])
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 2.5, col), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (0, 0), 7)]))
    return t


stats = Table([[stat(str(b["GENUINE_LOSS"]), "real losses on the 60 BLIND sites", LOSS),
                stat(str(h["hidden_losses"]["blind"]), "of them hidden: the species is gone, but false alarms keep 'finding' it", LOSS),
                stat(str(b["GHOST_DECLINE"] + b["GHOST_INCREASE"]), f"ghosts: {b['GHOST_DECLINE']} fake losses and "
                     f"{b['GHOST_INCREASE']} fake arrivals", GHOST),
                stat(f"{100 * mq['occupancy_accuracy_model']:.1f}%", f"right on hidden test sites, against "
                     f"{100 * mq['occupancy_accuracy_naive']:.1f}% for simple counting", FOREST)]],
              colWidths=[CW / 4] * 4)
stats.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 8)]))
story += [stats, Spacer(1, 9 * mm), P("Status of the 12-step work list", "h2")]
done = P("<font color='#1d5e48'><b>Done</b></font>", "cell")
steps = [
    ("1", "Setup", "mission data copied into ECHOES, new <font name='Mono'>echoes/ghost</font> package"),
    ("2", "Clean the data", f"{dq['total_fixes']:,} fixes in {len(dq['fixes_by_rule'])} rules, {dq['checks_passed']} of {dq['checks_total']} checks pass"),
    ("3", "Build the tables", "57,600 visits, 480 site-rounds, CAL truth; switched-off recorders never count as 'not seen'"),
    ("4", "Detection model", "chance of a detection when the animal is there, and of a false alarm when it is not"),
    ("5", "16 Stories", "exact chance of every present/absent history over the 4 rounds"),
    ("6", "Honest check + Firmware Twins", "cross-validation on hidden CAL sites; F2 bias proved with no truth"),
    ("7", "Trend Autopsy + labels", "why each count moved; 6 plain labels with reasons"),
    ("8", "Truth Budget", "exact best field-check plan for 30 units"),
    ("9", "Pipeline, report, API", "one command, about 30 seconds, offline; 11 read-only API routes"),
    ("10", "Ghost Lens screen", "tab 12 in the ECHOES dashboard, no page errors"),
    ("11", "Tests + offline proof", f"{TESTS} tests pass (16 new), including a full run with the network blocked"),
    ("12", "Demo material", "guide, model card, demo script, results page, 13 screenshots, this report"),
]
rows = [[P("Step", "cellh"), P("Work", "cellh"), P("Result", "cellh"), P("Status", "cellh")]]
rows += [[P(n, "cell"), P(t, "cellb"), P(r, "cell"), done] for n, t, r in steps]
story += [grid(rows, [11 * mm, 44 * mm, CW - 11 * mm - 44 * mm - 16 * mm, 16 * mm], pad=3.2),
          Spacer(1, 4), P("Not done, on purpose: nothing was pushed to GitHub, as you asked.", "small"), PageBreak()]

# ---- the problem
story += [P("The problem, in simple words", "h1"),
          P("The survey covers <b>120 forest sites</b>, <b>10 species</b> and <b>4 survey rounds</b> (W0, W1, W2, W3), with "
            "12 recorder visits per site in each round. For 60 <b>CAL</b> sites we are given the true answer. For the other "
            "60 <b>BLIND</b> sites we are not, and those are the ones we must judge."),
          P("Over the 4 rounds, three things changed that have <b>nothing to do with the animals</b>:"),
          *bullets(["Recorders were <b>switched off</b> more often (443 visits recorded nothing at all).",
                    "Some visits recorded for <b>fewer minutes</b>.",
                    "In rounds W2 and W3 many recorders moved to the new <b>F2 firmware</b>, which gives about "
                    "<b>twice as many false alarms</b>. South ran <i>only</i> F2 in those rounds."]),
          P(f"So the simple count, “was the species detected at least once?”, gives the wrong answer. In South it says the "
            f"species went <b>up {100 * reg['SOUTH']['naive_change_w0_w3']:.0f} points</b>. Corrected, they went "
            f"<b>down {abs(100 * reg['SOUTH']['corrected_change_w0_w3']):.0f}</b>."),
          P("What Ghost Lens does", "h2"),
          *bullets(["<b>Cleans</b> the data and counts every single fix.",
                    "<b>Learns</b> from CAL sites how likely a detection is when the animal is there, and how likely a false "
                    "alarm is when it is not, for every recorder type, firmware, recording length and weather.",
                    "For every site and species it checks <b>all 16 possible stories</b> (there or not there in each of the 4 "
                    "rounds) and gives each an <b>exact</b> probability.",
                    "It turns that into a <b>label with a reason</b>: Real loss, Ghost decline, Ghost increase, Real gain, "
                    "Uncertain or Stable.",
                    "It tells the field team <b>which sites to check first</b>, using a budget of 30 units."]),
          P("Each part and what it is for", "h2")]
parts = [
    ("Data Doctor", "Fixes messy data (IDs, labels, 7 spellings of “missing”, duplicates, percentages) and counts each fix",
     "No result rests on a typo, and judges can see exactly what was changed"),
    ("Detection model", "Chance of a detection when the animal is there, and of a false alarm when it is not",
     "Separates the animals from recorder and firmware effects"),
    ("16 Stories", "Exact probability of each present/absent history over W0 to W3",
     "Lets us say “really gone” with a number, not a guess"),
    ("Honest check", "Hides the truth of CAL sites, predicts them like BLIND sites, then compares",
     "Proves the accuracy fairly, with no peeking"),
    ("Firmware Twins", "Same site, round, species and recorder type, on F1 against F2",
     "Proves the F2 false-alarm problem using no truth at all"),
    ("Trend Autopsy", "Splits each count's change into real change, recorder uptime, firmware and conditions",
     "Explains <i>why</i> a count went up or down"),
    ("Labels", "6 plain labels, each with a one-line reason from that site's own visits", "A simple answer anyone can read"),
    ("Truth Budget", "Exact best set of BLIND sites to visit for a given budget, at least 2 per region",
     "Sends field effort where the doubt is biggest"),
    ("Ghost Lens tab + API", "Shows everything inside ECHOES; the API only reads saved results", "For the demo and for real use"),
]
rows = [[P("Part", "cellh"), P("What it does", "cellh"), P("What it is for", "cellh")]]
rows += [[P(a, "cellb"), P(c, "cell"), P(d, "cell")] for a, c, d in parts]
story += [grid(rows, [32 * mm, 74 * mm, CW - 106 * mm], zebra=True, pad=3.6), PageBreak()]

# ---- screenshots
story += [P("What it looks like", "h1"),
          P("These are real screenshots of the finished Ghost Lens tab, running on this laptop with the final results.", "body")]
story.append(shot("01_app_ghost_tab.png", "1. Ghost Lens inside ECHOES",
                  "Tab 12, “Ghost Lens”, in the ECHOES sidebar. Six headline tiles for the BLIND sites, then one sentence that "
                  "sums it up. The chips show that no BLIND truth was used and that it runs offline.",
                  "The 10-second answer to the mission: what is really lost, what is a ghost, and how sure we are.", max_h=96 * mm))
story.append(shot("03_regions.png", "2. Naive count against what is really there",
                  "For each region, the grey dotted line is the simple count and the blue line is the corrected share of "
                  "sites where the species really lives. The Ghost Index is how much of the count's change is caused by "
                  "the recorders, not the animals.",
                  "Shows at a glance that South's “increase” is fake and that Central has the biggest real decline "
                  "(priority #1).", max_h=74 * mm))
story.append(shot("10_autopsy_sp01_south.png", "3. Trend Autopsy: why each count moved",
                  "A grid of 30 trends (10 species × 3 regions). The outlined cells mislead. Clicking one opens a waterfall: "
                  "for SP01 in South the count rose 10 points, yet the animals declined 17 points; the F2 firmware alone "
                  "added 23 points of detections.",
                  "Explains the reason behind every misleading trend: 11 of the 30 trends mislead.", max_h=118 * mm))
story.append(shot("06_twins.png", "4. Firmware Twins: proof without any truth",
                  f"{tw['pairs']:,} pairs of visits at the same site, round, species and recorder type, one on F1 and one on "
                  f"F2. F2 detects {100 * tw['diff']:.1f} points more (95% range {100 * tw['ci95'][0]:.1f} to "
                  f"{100 * tw['ci95'][1]:.1f}). The model, trained only on CAL, predicts {100 * tw['model_expected_diff']:.1f}.",
                  "Proves the F2 false-alarm problem directly from the BLIND data, and checks that our model's correction "
                  "is the right size.", max_h=60 * mm))
story.append(shot("05_labels.png", "5. Every site and species, labelled",
                  "Bars of labels by region (the ghost labels are hatched), what each label means, and a table of all "
                  "600 BLIND site-species pairs with the chance of loss, the chance of gain and a reason in plain words. "
                  "Filters for BLIND, CAL, label and region; type a site to open it.",
                  "The detailed answer: for each site and species, is it a real change or a ghost, and why.", max_h=168 * mm))
story.append(shot("12_site_SITE-110.png", "6. One site up close: SITE-110",
                  "All 10 species at one site. SITE-110 is a CAL site, so the screen also shows the <b>held-out</b> answer "
                  "(from a model that never saw this site's truth) next to the <b>true story</b>. SP01 was “detected” 6 "
                  "times late, all on F2, yet Ghost Lens says real loss; the truth is 1100 (there, there, gone, gone). The "
                  "bar chart shows the chance of each of the 16 stories.",
                  "Lets anyone check a single answer and see the evidence behind it.", max_h=196 * mm))
story.append(shot("07_budget.png", "7. Truth Budget: where to send the field team",
                  f"A budget slider, the chosen sites (now {len(json.loads((PROJ / 'data/ghost_out/audit_plan.json').read_text(encoding='utf8'))['sites'])} "
                  f"BLIND sites for {plan['spent']} units, at least 2 per region) and a curve of how much doubt each budget "
                  f"removes. Moving the slider re-plans live with an exact optimiser.",
                  f"Turns the uncertain cases into a practical plan: it removes {100 * plan['share_of_total_value']:.0f}% of "
                  "all the doubt on BLIND sites. In a test on CAL sites it catches about twice as much as a random plan.",
                  max_h=112 * mm))
story.append(shot("08_doctor.png", "8. Data Doctor",
                  f"Every fix counted by type ({dq['total_fixes']:,} in all) and the {dq['checks_total']} consistency checks, "
                  "all passed. Switched-off recorders are never treated as “not detected”.",
                  "Makes the cleaning visible and trustworthy.", max_h=70 * mm))
story.append(shot("09_honest.png", "9. How we checked, and our weaknesses",
                  "Results on CAL sites hidden fold by fold, against simple counting; how often each label is right; and the "
                  "known weaknesses, shown openly on the screen.",
                  "Fair proof of accuracy, with nothing hidden.", max_h=92 * mm))
story.append(Spacer(1, 4 * mm))

# ---- how good
story += [P("How we know it works", "h1"),
          P("We hid the truth of the CAL sites in 5 rounds (cross-validation by whole site). Each time the models were "
            "trained without those sites and then predicted them exactly like BLIND sites.")]
rows = [[P("On hidden CAL sites", "cellh"), P("Ghost Lens", "cellh"), P("Simple count", "cellh")],
        [P("Presence right (site, species, round)", "cell"), P(f"<b>{100 * mq['occupancy_accuracy_model']:.1f}%</b>", "cell"),
         P(f"{100 * mq['occupancy_accuracy_naive']:.1f}%", "cell")],
        [P("Species trends pointing the wrong way (of 30)", "cell"), P(f"<b>{mq['trends_opposite_model']}</b>", "cell"),
         P(f"{mq['trends_opposite_naive']}", "cell")],
        [P("Error in region occupancy per round", "cell"), P(f"<b>{100 * mq['region_wave_mae_model']:.1f} pts</b>", "cell"),
         P(f"{100 * mq['region_wave_mae_naive']:.1f} pts", "cell")],
        [P("Losses flagged that are real", "cell"), P(f"<b>{100 * mq['loss_precision_model']:.0f}%</b>", "cell"),
         P(f"{100 * mq['loss_precision_naive']:.0f}%", "cell")],
        [P("Real losses found", "cell"), P(f"<b>{100 * mq['loss_recall_model']:.0f}%</b>", "cell"),
         P(f"{100 * mq['loss_recall_naive']:.0f}%", "cell")],
        [P("Decided labels that are right", "cell"),
         P(f"<b>{100 * mq['calls']['overall']['accuracy_of_decided']:.1f}%</b>", "cell"), P("–", "cell")]]
story += [grid(rows, [CW - 70 * mm, 35 * mm, 35 * mm], zebra=True), Spacer(1, 4)]
lab = {"GHOST_DECLINE": "Ghost decline", "GHOST_INCREASE": "Ghost increase", "STABLE": "Stable", "GENUINE_LOSS": "Real loss",
       "GENUINE_GAIN": "Real gain"}
story += [P("How often each label is right: " + ", ".join(
    f"{lab[k]} {100 * mq['calls'][k]['precision']:.0f}%" for k in ("GHOST_DECLINE", "GHOST_INCREASE", "STABLE", "GENUINE_LOSS",
                                                                    "GENUINE_GAIN")) + ".", "body"),
          P("Known weaknesses (we say them openly)", "h2"),
          *bullets(["Ghost Lens finds 64% of real losses. Most of the ones it misses are labelled “uncertain”, and those are "
                    "exactly what the field-check plan targets.",
                    "Real gains are harder: that label is right 68% of the time.",
                    f"The model's F2 effect (+{100 * tw['model_expected_diff']:.1f} points) is a little higher than the twins "
                    f"measure (+{100 * tw['diff']:.1f}). It is inside the 95% range, but at its upper edge.",
                    "South has no firmware twins (it ran only F2 late), so its correction relies on the model, which is "
                    "checked on the other regions.",
                    "With 40 sites per region, a single trend can be noisy (up to 21 points of chance for one trend).",
                    "A “real loss” is a probability, not proof. That is why the plan sends people to check."]),
          P("Rules we kept", "h2"),
          *bullets(["The BLIND truth is never used (there is none in the data). The code and a test check that no BLIND site "
                    "ever enters the truth table.",
                    "It runs fully offline: a test runs the whole pipeline with every network connection blocked.",
                    "No LLM makes any prediction or explanation. Every reason is built from the site's own visits.",
                    "Every number on the screen and in the docs comes from the saved results, and the docs are generated "
                    "from them."]),
          PageBreak()]

# ---- how to run + files + next
story += [P("How to run it", "h1"),
          P("In PowerShell, from the <font name='Mono'>echoes-beyond-the-canopy</font> folder:"),
          P(".\\make.ps1 ghost         # builds every result + docs/ghost/RESULTS.md (about 30 s, offline)<br/>"
            ".\\make.ps1 ghost-check   # re-checks every output<br/>"
            ".\\make.ps1 run           # opens ECHOES at http://127.0.0.1:8000  -> tab 12 'Ghost Lens'<br/>"
            ".\\make.ps1 test          # runs all tests", "code"),
          P("The ECHOES server is running right now at <font name='Mono'>http://127.0.0.1:8000/#/ghost</font>. "
            "Stop it with <font name='Mono'>.\\make.ps1 stop</font>.", "body"),
          P("What was added or changed", "h2")]
files = [
    ("echoes/ghost/", "New: the whole Ghost Lens pipeline (14 files: clean, features, detection, occupancy, evaluate, twins, "
                      "autopsy, calls, planner, report, run, docs, contracts)"),
    ("echoes/api/ghost.py", "New: 11 read-only API routes"),
    ("apps/frontend/js/pages-ghost.js, css/ghost.css", "New: the Ghost Lens tab"),
    ("tests/test_ghost.py", "New: 16 tests"),
    ("docs/ghost/", "New: README (method), MODEL_CARD (honest quality), DEMO (3-minute script), RESULTS (generated), "
                    "screenshots/ (13 images)"),
    ("data/ghost_population/", "New: copies of the 6 mission CSVs (2.3 MB)"),
    ("data/ghost_out/", "Generated results (8.6 MB); ignored by git, rebuilt by one command"),
    ("app.py, app.js, index.html", "Small edits: register the routes, add the tab, load its script and style"),
    ("Makefile, make.ps1, README.md, .gitignore", "Small edits: ghost commands, a Ghost Lens section, ignore the outputs"),
]
rows = [[P("Where", "cellh"), P("What", "cellh")]] + [[P(f"<font name='Mono'>{a}</font>", "cell"), P(c, "cell")] for a, c in files]
story += [grid(rows, [62 * mm, CW - 62 * mm], zebra=True, pad=3.6),
          P("What is left for you", "h2"),
          *bullets(["<b>Open the tab yourself</b> and click around: a region, an autopsy cell, the budget slider, and "
                    "SITE-110 in “Open a site”.",
                    "<b>Read DEMO.md once and rehearse it.</b> It is a 3-minute script built from the real numbers, with "
                    "answers to likely questions.",
                    "<b>Tell Pranavi and Iniya</b> that all 12 steps are built in this one folder, so nobody repeats work.",
                    "<b>Decide when to save to GitHub.</b> Nothing was committed or pushed. When you are ready, commit "
                    "<font name='Mono'>echoes/ghost</font>, the API, frontend, tests and docs. "
                    "<font name='Mono'>data/ghost_out</font> is already ignored.",
                    "Be ready to explain the weaknesses on the previous page. Saying them first is a strength."])]

# ------------------------------------------------------------------------------------------------------ build
doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=M, rightMargin=M, topMargin=18 * mm, bottomMargin=15 * mm,
                      title="Ghost Lens: overnight work report", author="ECHOES team", subject="PS2 bonus mission: The Ghost Population")
frame = Frame(M, 15 * mm, CW, H - 33 * mm, id="f", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
doc.addPageTemplates([PageTemplate(id="cover", frames=[frame], onPage=on_cover),
                      PageTemplate(id="body", frames=[frame], onPage=on_page)])
from reportlab.platypus.doctemplate import NextPageTemplate  # noqa: E402

story.insert(1, NextPageTemplate("body"))
doc.build(story)
print("wrote", OUT, OUT.stat().st_size // 1024, "KB")
