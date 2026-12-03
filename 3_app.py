# 3_app.py · Taxi: Webseite für den Demo Day
# Links ein Menü mit vier Kapiteln: Einstieg, Daten, Erkenntnisse, Vorhersage. Jede Seite passt auf einen Bildschirm,
# wie eine Folie: Oben steht der Satz, den man dazu sagt, darunter die Grafik, die Tabelle oder die Eingabe.
# Start im Projektordner:  streamlit run 3_app.py

import sqlite3

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

FRAGE = "Welchen Fahrpreis zeigen wir vor der Fahrt an?"       # die Frage des Projekts, wie in der README
TABELLE = "fahrten"                                            # der Name der Tabelle in projekt.db
MERKMALE = ["stunde", "wochentag", "abholzone", "zielzone"]    # wie in 2_modell.py
GEWAEHLT = "Random Forest"                                     # das Modell in modell.joblib, Name wie in testwerte.csv
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]   # 0 = Montag
BEREINIGT = 6           # die ersten sechs Zeilen der Vorher-nachher-Tabelle gehören zum Bereinigen (1_daten.py, 2)

GRAU = "#b4b4b4"        # alles, was nur zum Vergleich da ist
ROT = "#b03a2e"         # das, worauf es ankommt
SCHRIFT = 16            # Schriftgröße in den Grafiken, gut lesbar am Beamer
HOEHE = 330             # Höhe der Grafiken: Überschrift, Filter und Grafik passen zusammen auf einen Bildschirm

st.set_page_config(page_title="Taxi · Fahrpreis", layout="wide", initial_sidebar_state="expanded")


@st.cache_data              # nur einmal lesen, nicht bei jedem Klick
def lade_daten():
    verbindung = sqlite3.connect("app_daten/projekt.db")
    daten = pd.read_sql(f"SELECT * FROM {TABELLE}", verbindung)
    verbindung.close()
    return daten


@st.cache_resource          # das Modell nur einmal laden
def lade_modell():
    return joblib.load("app_daten/modell.joblib")


def zahl(x, stellen=0):
    """Zahl im deutschen Format: 100000 → '100 000', 15.73 → '15,73'"""
    return f"{x:,.{stellen}f}".replace(",", " ").replace(".", ",")


# ====================================================================== Kapitel Einstieg (Zusatz für den Demo Day)
# Statt Folien: zwei Seiten für den Einstieg, die Frage und die Daten
def seite_frage():
    st.title(FRAGE)
    st.markdown("**Für wen:** den Betreiber einer Taxi-App in New York · "
                "**Vorhersage:** der Fahrpreis laut Taxameter in Dollar")
    links, rechts = st.columns(2, gap="large")
    with links.container(border=True):
        st.subheader("Vor der Fahrt bekannt")
        st.markdown("- Wochentag und Stunde\n- Abholzone\n- Zielzone")
    with rechts.container(border=True):
        st.subheader("Erst danach bekannt")
        st.markdown("- Strecke\n- Ankunftszeit\n\nDarum bleiben sie im Modell draußen.")
    st.info("**Zum Beispiel:** Freitag, 17 Uhr, von Midtown Center zum Flughafen JFK. Was zeigt die App an?")


def seite_datensatz():
    ganz = pd.read_csv("app_daten/vorher_nachher.csv").iloc[-1]["vorher"]    # letzte Zeile: die ganze Tabelle vorher,
    zeilen, fehlend = ganz.split(", ")                                       # „3 837 248 Zeilen, 7 891 568 fehlend“
    st.title("Eine Zeile ist eine Fahrt")
    links, mitte, rechts = st.columns(3)
    links.metric("Fahrten gelber Taxis im Juni 2026", zeilen.replace(" Zeilen", ""))
    mitte.metric("fehlende Werte", fehlend.replace(" fehlend", ""))
    rechts.metric("Taxizonen mit Name und Bezirk", "263")        # so viele hat die zweite Quelle, ohne 264 und 265
    st.markdown("- **Quelle:** die Taxibehörde von New York (TLC)\n"
                "- **Spalten:** Abhol- und Ankunftszeit, Preise, Strecke, die Zonen als Nummer\n"
                "- **Zweite Quelle:** die Liste der Taxizonen; über die Nummer hängen wir Name und Bezirk an\n"
                "- **Lücken:** vor allem bei Flex Fare, dort legt eine App den Preis vor der Fahrt fest")


# ====================================================================== Kapitel Daten (im Leitfaden Seite 1)
# Seite 1 zeigt laut Leitfaden die Frage, das Ablaufbild und die Vorher-nachher-Tabelle. Die Frage steht hier noch
# einmal, damit das Kapitel auch ohne den Einstieg vollständig ist. Die Tabelle steht auf zwei Seiten, damit jede auf
# einen Bildschirm passt
def seite_ablauf():
    st.title("Von den Rohdaten zur Webseite")
    st.markdown(f"**Unsere Frage:** {FRAGE}")
    st.image("bilder/ablauf.png")


def seite_bereinigen():
    st.title("Was wir bereinigt haben")
    st.table(pd.read_csv("app_daten/vorher_nachher.csv").iloc[:BEREINIGT], hide_index=True)


def seite_verknuepfen():
    st.title("Was wir verknüpft und gespeichert haben")
    st.table(pd.read_csv("app_daten/vorher_nachher.csv").iloc[BEREINIGT:], hide_index=True)


# ====================================================================== Kapitel Erkenntnisse (im Leitfaden Seite 2)
# Je Grafik eine Seite. Der Satz mit dem Ergebnis ist die Überschrift der Seite (Schritt 6: Titel = Ergebnis).
# Die Überschrift hängt vom Filter ab; deshalb hält st.empty() oben ihren Platz frei, bis sie feststeht
def gefilterte_fahrten():
    """Filter unter der Überschrift: der Bezirk, in dem die Fahrt beginnt. Eine andere Spalte als im Vergleich
    (Zielbezirk), sonst bliebe dort nur ein Balken. Nur die drei häufigsten: In den übrigen beginnen nur wenige
    Fahrten."""
    alle = lade_daten()
    bezirke = alle["abholbezirk"].value_counts().index[:3].tolist()
    filter_spalte, anzahl_spalte = st.columns([1, 2], vertical_alignment="bottom")
    with filter_spalte:
        wahl = st.selectbox("Abholbezirk", ["alle Bezirke"] + bezirke)
    daten = alle if wahl == "alle Bezirke" else alle[alle["abholbezirk"] == wahl]
    with anzahl_spalte:
        st.markdown(f"**{zahl(len(daten))} Fahrten** in der Grafik")
    return daten


def seite_vergleich():
    ueberschrift = st.empty()
    daten = gefilterte_fahrten()
    # Vergleich: mittlerer Fahrpreis je Zielbezirk, nur Bezirke mit mindestens 20 Fahrten
    insgesamt = daten["fare_amount"].mean()
    je_bezirk = daten.groupby("zielbezirk").agg(fahrten=("fare_amount", "count"),
                                                preis=("fare_amount", "mean")).reset_index()
    je_bezirk = je_bezirk[je_bezirk["fahrten"] >= 20].sort_values("preis")   # Plotly zeichnet von unten nach oben
    oben = je_bezirk.iloc[-1]
    ueberschrift.title(f"Fahrten mit Ziel {oben['zielbezirk']} kosten im Mittel {zahl(oben['preis'], 2)} $")
    fig = px.bar(je_bezirk, x="preis", y="zielbezirk", orientation="h",
                 labels={"preis": "mittlerer Fahrpreis in $", "zielbezirk": "Zielbezirk"})
    farben = [ROT if b == oben["zielbezirk"] else GRAU for b in je_bezirk["zielbezirk"]]
    fig.update_traces(marker_color=farben, texttemplate="%{x:.2f} $",      # Wert im Balken, nicht auf der Linie
                      textposition="inside", insidetextanchor="end",
                      textfont_color=["white" if f == ROT else "#2b2b2b" for f in farben])
    # Mittelwert aller Fahrten als Linie, hinter den Balken (layer="below"): So streicht sie keine Werte durch
    fig.add_vline(x=insgesamt, line_dash="dash", line_color="#555555", line_width=2, layer="below",
                  annotation_text=f"alle Fahrten {zahl(insgesamt, 2)} $", annotation_position="bottom right")
    fig.update_layout(font_size=SCHRIFT, separators=", ", height=HOEHE, margin_t=10)
    st.plotly_chart(fig)


def seite_verteilung():
    ueberschrift = st.empty()
    daten = gefilterte_fahrten()
    # Verteilung: Fahrpreis. Über 100 $ kosten nur wenige Fahrten, sie kommen mit in den letzten Balken
    haelfte = daten["fare_amount"].median()
    neun_von_zehn = daten["fare_amount"].quantile(0.9)
    ueberschrift.title(f"Die Hälfte der Fahrten kostet höchstens {zahl(haelfte, 2)} $")
    fig = px.histogram(x=daten["fare_amount"].clip(upper=100))
    fig.update_traces(xbins=dict(start=0, end=102, size=2), marker_color=GRAU)       # ein Balken je 2 $
    fig.update_xaxes(title_text="Fahrpreis in $ (alles ab 100 $ im letzten Balken)")
    fig.update_yaxes(title_text="Fahrten", tickformat=",")
    fig.add_vline(x=haelfte, line_color=ROT, line_width=3, annotation_text=f"Hälfte: {zahl(haelfte, 2)} $",
                  annotation_font_color=ROT)
    fig.add_vline(x=neun_von_zehn, line_color=ROT, line_width=3, line_dash="dash",
                  annotation_text=f"9 von 10: höchstens {zahl(neun_von_zehn, 2)} $", annotation_font_color=ROT)
    fig.update_layout(font_size=SCHRIFT, separators=", ", height=HOEHE, margin_t=40)
    st.plotly_chart(fig)


def seite_zusammenhang():
    ueberschrift = st.empty()
    daten = gefilterte_fahrten()
    # Zusammenhang: Strecke und Fahrpreis. Gezeichnet werden 3 000 zufällige Fahrten, sonst wird es ein Klecks.
    # Die Mittelwerte in der Überschrift kommen aus allen Fahrten, nicht nur aus den gezeichneten; geteilt wird am
    # Median der Strecke
    probe = daten.sample(min(3000, len(daten)), random_state=0)
    grenze = daten["trip_distance"].median()
    lang = daten[daten["trip_distance"] > grenze]["fare_amount"].mean()
    kurz = daten[daten["trip_distance"] <= grenze]["fare_amount"].mean()
    ueberschrift.title(f"Längere Fahrten kosten im Mittel {zahl(lang, 2)} $, kürzere {zahl(kurz, 2)} $")
    fig = px.scatter(probe, x="trip_distance", y="fare_amount", opacity=0.4,
                     labels={"trip_distance": f"Strecke in Meilen ({zahl(len(probe))} zufällige Fahrten)",
                             "fare_amount": "Fahrpreis in $"})
    fig.update_traces(marker_color=ROT)
    fig.add_vline(x=grenze, line_dash="dash", line_color="#555555", line_width=2,
                  annotation_text=f"Hälfte: {zahl(grenze, 2)} Meilen", annotation_position="top right")
    fig.update_layout(font_size=SCHRIFT, separators=", ", height=HOEHE, margin_t=40)
    st.plotly_chart(fig)


# ====================================================================== Kapitel Vorhersage (im Leitfaden Seite 3)
def seite_modellwahl():
    testwerte = pd.read_csv("app_daten/testwerte.csv")
    gewaehlt = testwerte[testwerte["Modell"] == GEWAEHLT].iloc[0]
    baseline = testwerte[testwerte["Modell"].str.startswith("Baseline")].iloc[0]
    st.title(f"Wir nehmen den {GEWAEHLT}")
    links, rechts = st.columns([2, 3], gap="large")
    with links:
        st.subheader("Testwerte")
        anzeige = testwerte.rename(columns={"MAE": "MAE in $"})
        anzeige["MAE in $"] = anzeige["MAE in $"].map(lambda x: zahl(x, 2))
        st.table(anzeige, hide_index=True)
        st.markdown("MAE: So viele Dollar liegt eine Vorhersage im Mittel daneben. Getestet mit den letzten 20 % der "
                    "Fahrten, ab 24. Juni, 16 Uhr; gelernt mit allen Fahrten davor.")
    with rechts:
        st.subheader("Warum?")
        st.markdown(f"- Der Random Forest liegt im Mittel {zahl(gewaehlt['MAE'], 2)} $ daneben, die Baseline "
                    f"{zahl(baseline['MAE'], 2)} $.\n"
                    "- Die lineare Regression liegt etwas weniger daneben. Den Festpreis von 70 $ zwischen Manhattan "
                    "und dem Flughafen JFK trifft sie aber nicht; in der Grafik zum Zusammenhang ist er die "
                    "waagrechte Linie bei 70 $.\n"
                    "- Für manche Fahrten sagt sie sogar negative Preise vorher.")


def seite_fahrpreis():
    daten = lade_daten()
    modell = lade_modell()
    testwerte = pd.read_csv("app_daten/testwerte.csv")
    st.title("Was kostet die Fahrt?")
    # Die Auswahlfelder stehen oben in einer Reihe: So haben ihre langen Listen darunter Platz
    abholzonen = sorted(daten["abholzone"].dropna().unique())       # alle Zonen aus den Daten, alphabetisch
    zielzonen = sorted(daten["zielzone"].dropna().unique())
    links, mitte, rechts = st.columns(3)
    abholzone = links.selectbox("Abholzone", abholzonen, index=abholzonen.index("Midtown Center"))
    zielzone = mitte.selectbox("Zielzone", zielzonen, index=zielzonen.index("JFK Airport"))
    name = rechts.selectbox("Wochentag", WOCHENTAGE, index=4)
    tag = WOCHENTAGE.index(name)                              # 0 = Montag, wie in projekt.db
    stunde = st.slider("Stunde (17 = 17 bis 18 Uhr)", 0, 23, 17)

    eingabe = pd.DataFrame([{"stunde": stunde, "wochentag": tag, "abholzone": abholzone, "zielzone": zielzone}])
    # Die Eingabe braucht dieselben 0/1-Spalten wie beim Lernen: an die Daten anhängen, get_dummies, letzte Zeile.
    # Das passt, weil 2_modell.py die 0/1-Spalten aus denselben Zeilen gebildet hat (projekt.db hat keine Lücken)
    X_eingabe = pd.get_dummies(pd.concat([daten[MERKMALE], eingabe])).tail(1)
    preis = modell.predict(X_eingabe)[0]

    mae = testwerte[testwerte["Modell"] == GEWAEHLT].iloc[0]["MAE"]
    with st.container(border=True):                          # darunter das Ergebnis
        st.metric(f"Fahrpreis laut {GEWAEHLT}", f"etwa {zahl(preis)} $")
        st.markdown(f"Ohne Zuschläge, Maut und Trinkgeld. Das Modell liegt im Mittel {zahl(mae, 2)} $ daneben, "
                    f"deshalb zeigt die App den Preis nur auf ganze Dollar gerundet.")


# ====================================================================== Menü links: vier Kapitel mit ihren Seiten
seite = st.navigation({"Einstieg": [st.Page(seite_frage, title="Frage", default=True),
                                    st.Page(seite_datensatz, title="Datensatz", url_path="datensatz")],
                       "Daten": [st.Page(seite_ablauf, title="Ablauf", url_path="ablauf"),
                                 st.Page(seite_bereinigen, title="Bereinigen", url_path="bereinigen"),
                                 st.Page(seite_verknuepfen, title="Verknüpfen", url_path="verknuepfen")],
                       "Erkenntnisse": [st.Page(seite_vergleich, title="Vergleich", url_path="vergleich"),
                                        st.Page(seite_verteilung, title="Verteilung", url_path="verteilung"),
                                        st.Page(seite_zusammenhang, title="Zusammenhang", url_path="zusammenhang")],
                       "Vorhersage": [st.Page(seite_modellwahl, title="Modellwahl", url_path="modellwahl"),
                                      st.Page(seite_fahrpreis, title="Fahrpreis", url_path="fahrpreis")]},
                      expanded=True)
seite.run()
